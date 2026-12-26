"""Object removal: click or box -> mask -> filled image.

    from ml.common.pipeline import ObjectRemovalPipeline

    pipeline = ObjectRemovalPipeline()
    result = pipeline.process(image, click_coords=(320, 180))
    result = pipeline.process(image, options={"box": [x1, y1, x2, y2]})

Keep one pipeline and call it many times: the models are loaded only once.
Settings come from `ml/configs/pipeline.yaml`. Any of them can be replaced:

    ObjectRemovalPipeline(segmenter="sam2", dilation_px=8)
"""

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from ml.retouching.inference.inpainters import INPAINTERS
from ml.segmentation.inference.segmenters import SEGMENTERS

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml"


class EmptyMaskError(ValueError):
    """The segmenter found no object at this place."""


@dataclass
class RemovalResult:
    image: np.ndarray  # RGB uint8, same size as the input
    mask: np.ndarray  # uint8, 1 on every pixel that was rebuilt
    object_mask: np.ndarray  # the same before dilation: what the segmenter found
    timings: dict  # milliseconds: load, segmentation, mask, inpainting, total
    segmenter: str
    inpainter: str  # for example "lama", or "telea (fallback)"


def pad_box(box, padding, width, height):
    """Grow a box by `padding` (0.10 = 10 %, half on each side), inside the image."""
    x1, y1, x2, y2 = map(float, box)
    dx = (x2 - x1 + 1) * padding / 2
    dy = (y2 - y1 + 1) * padding / 2
    return [
        max(0.0, x1 - dx),
        max(0.0, y1 - dy),
        min(width - 1.0, x2 + dx),
        min(height - 1.0, y2 + dy),
    ]


def dilate(mask, px):
    """Grow the mask by `px` pixels in every direction."""
    if px == 0:
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask, kernel)


def resolve_device(device):
    """Turn "auto" into "cuda" if a GPU is usable, else "cpu"."""
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _is_out_of_memory(error):
    """True for the GPU and CPU memory errors of Python and torch."""
    # Torch raises a RuntimeError in both cases, so the text has to be checked.
    text = str(error).lower()
    return isinstance(error, MemoryError) or (
        isinstance(error, RuntimeError)
        and ("out of memory" in text or "can't allocate memory" in text)
    )


def _check_image(image):
    if not isinstance(image, np.ndarray):
        raise TypeError(
            f"image must be a NumPy array, got {type(image).__name__}. "
            "For a PIL image, use np.array(image.convert('RGB'))."
        )
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "image must be RGB uint8 with shape (H, W, 3), "
            f"got {image.dtype} with shape {image.shape}."
        )


def _check_prompt(click, box, width, height):
    if click is None and box is None:
        raise ValueError("Give a click (click_coords) or a box (options['box']).")
    if click is not None and box is not None:
        raise ValueError("Give a click or a box, not both.")
    if click is not None:
        if len(click) != 2:
            raise ValueError(f"A click is (x, y), got {click}.")
        x, y = click
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"Click {click} is outside the {width}x{height} image.")
    else:
        if len(box) != 4:
            raise ValueError(f"A box is [x1, y1, x2, y2], got {box}.")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(
                f"Box {box} is not valid for a {width}x{height} image. "
                "It needs x1 < x2 and y1 < y2, inside the image."
            )


class ObjectRemovalPipeline:
    def __init__(self, config=DEFAULT_CONFIG, **overrides):
        """Read the settings. No model is loaded yet.

        `segmenter`, `inpainter` and `fallback` accept a name or a ready object.
        """
        settings = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        unknown = set(overrides) - set(settings)
        if unknown:
            raise ValueError(f"Unknown setting(s): {sorted(unknown)}")
        settings.update(overrides)
        if settings["dilation_px"] < 0 or settings["box_padding"] < 0:
            raise ValueError("dilation_px and box_padding must be >= 0.")
        self.settings = settings
        self._check_name("segmenter", SEGMENTERS)
        self._check_name("inpainter", INPAINTERS)
        self._check_name("fallback", INPAINTERS)
        self._models = {}
        self._inpainter_broken = False

    def _check_name(self, role, registry):
        choice = self.settings[role]
        if isinstance(choice, str) and choice not in registry:
            raise ValueError(f"Unknown {role} '{choice}', use one of {list(registry)}.")

    def _model(self, role):
        """Create the model of this role once, then reuse it."""
        if role not in self._models:
            choice = self.settings[role]
            if isinstance(choice, str):
                device = resolve_device(self.settings["device"])
                if role == "segmenter":
                    choice = SEGMENTERS[choice](device=device)
                else:
                    choice = INPAINTERS[choice](
                        device=device, seed=self.settings["seed"]
                    )
            self._models[role] = choice
        return self._models[role]

    def _load_models(self):
        self._model("segmenter").load()
        if self._inpainter_broken:
            return
        try:
            self._model("inpainter").load()
        except Exception as error:
            if self.settings["fallback"] is None:
                raise
            # Do not try again on every image: a failed download can be slow.
            self._inpainter_broken = True
            logger.warning(
                "Cannot load %s, using the fallback from now on: %s",
                self._model("inpainter").name,
                error,
            )

    def _inpaint(self, image, mask):
        """Return the filled image and the name of the model that made it."""
        if not self._inpainter_broken:
            inpainter = self._model("inpainter")
            try:
                return inpainter(image, mask), inpainter.name
            except Exception as error:
                if self.settings["fallback"] is None or not _is_out_of_memory(error):
                    raise
                logger.warning(
                    "%s ran out of memory, using the fallback for this image: %s",
                    inpainter.name,
                    error,
                )
        fallback = self._model("fallback")
        return fallback(image, mask), f"{fallback.name} (fallback)"

    def process(self, image, click_coords=None, options=None) -> RemovalResult:
        """Remove one object from an RGB uint8 image.

        Give `click_coords=(x, y)` or `options={"box": [x1, y1, x2, y2]}`, in pixels
        of the image. A box is usually more accurate than a click.
        """
        options = dict(options or {})
        box = options.pop("box", None)
        if options:
            raise ValueError(f"Unknown option(s): {sorted(options)}")
        _check_image(image)
        height, width = image.shape[:2]
        _check_prompt(click_coords, box, width, height)

        timings = {}

        @contextmanager
        def step(name):
            start = time.perf_counter()
            yield
            timings[name] = (time.perf_counter() - start) * 1e3
            logger.info("%s: %.1f ms", name, timings[name])

        with step("total"):
            with step("load"):
                self._load_models()
            segmenter = self._model("segmenter")
            with step("segmentation"):
                if box is not None:
                    box = pad_box(box, self.settings["box_padding"], width, height)
                mask = segmenter.segment(image, point=click_coords, box=box)
            if not mask.any():
                raise EmptyMaskError(
                    "No object was found here. Try another click, or draw a box."
                )
            with step("mask"):
                object_mask = mask
                mask = dilate(mask, self.settings["dilation_px"])
            with step("inpainting"):
                output, inpainter_name = self._inpaint(image, mask)

        return RemovalResult(
            image=output,
            mask=mask,
            object_mask=object_mask,
            timings=timings,
            segmenter=segmenter.name,
            inpainter=inpainter_name,
        )
