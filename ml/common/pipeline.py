"""Object removal: click or box -> mask -> filled image.

    from ml.common.pipeline import ObjectRemovalPipeline

    pipeline = ObjectRemovalPipeline()
    result = pipeline.process(image, click_coords=(320, 180))
    result = pipeline.process(image, options={"box": [x1, y1, x2, y2]})

The same work in two steps, to correct the mask in between:

    mask = pipeline.segment(image, click_coords=(320, 180))
    filled, model_name = pipeline.inpaint(image, mask)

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

# Larger photos are filled on a crop around the mask, never sent whole to the model.
MAX_SIDE = 1024
# The crop shows the model at least this many pixels of background on each side...
MIN_CONTEXT = 128
# ...and more around a large hole: this part of its longest side.
CONTEXT_RATIO = 0.5


class EmptyMaskError(ValueError):
    """No object was found at this place, or the given mask is empty."""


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


def _crop_range(first, last, context, size):
    """Start and end of the crop on one axis, inside an image of `size` pixels.

    Near a border, the crop is moved instead of cut: the model keeps its context.
    """
    length = min(size, last - first + 1 + 2 * context)
    start = min(max(0, first - context), size - length)
    return start, start + length


def crop_around(mask):
    """Return the (rows, columns) slices of the mask with some context around it."""
    x, y, w, h = cv2.boundingRect(mask)
    context = max(MIN_CONTEXT, round(CONTEXT_RATIO * max(w, h)))
    height, width = mask.shape
    rows = _crop_range(y, y + h - 1, context, height)
    columns = _crop_range(x, x + w - 1, context, width)
    return slice(*rows), slice(*columns)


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


def _check_mask(mask, image):
    """Return the mask as uint8 with 0 and 1. Any value above 0 is in the hole."""
    mask = np.asarray(mask)
    if mask.shape != image.shape[:2]:
        raise ValueError(f"Mask {mask.shape} does not fit image {image.shape[:2]}.")
    mask = (mask > 0).astype(np.uint8)
    if not mask.any():
        raise EmptyMaskError("The mask is empty: there is nothing to remove.")
    return mask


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

    def _load_inpainter(self):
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

    def _inpaint_large(self, image, mask):
        """Same as `_inpaint` for a large photo: only a crop goes to the model."""
        area = crop_around(mask)
        crop, hole = image[area], mask[area]
        h, w = hole.shape
        scale = MAX_SIDE / max(h, w)
        if scale >= 1:
            filled, name = self._inpaint(crop, hole)
        else:
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
            # A small pixel that covers even a bit of the hole belongs to the hole.
            # Otherwise the edge of the object would stay visible to the model.
            small_hole = cv2.resize(
                hole.astype(np.float32), size, interpolation=cv2.INTER_AREA
            )
            small_hole = (small_hole > 0).astype(np.uint8)
            filled, name = self._inpaint(small, small_hole)
            filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
        result = image.copy()
        result[area][hole == 1] = filled[hole == 1]
        return result, name

    def segment(self, image, click_coords=None, box=None):
        """Find one object. Return its mask before dilation: uint8, 1 on the object.

        Give `click_coords=(x, y)` or `box=[x1, y1, x2, y2]`, in pixels of the image.
        """
        _check_image(image)
        height, width = image.shape[:2]
        _check_prompt(click_coords, box, width, height)
        if box is not None:
            box = pad_box(box, self.settings["box_padding"], width, height)
        mask = self._model("segmenter").segment(image, point=click_coords, box=box)
        if not mask.any():
            raise EmptyMaskError(
                "No object was found here. Try another click, or draw a box."
            )
        return mask

    def inpaint(self, image, mask):
        """Fill exactly this mask: it is not dilated here (see `dilate`).

        Return the filled image, same size as the input, and the name of the model
        that made it. All pixels outside the mask stay identical.
        """
        _check_image(image)
        mask = _check_mask(mask, image)
        self._load_inpainter()
        if max(mask.shape) > MAX_SIDE:
            return self._inpaint_large(image, mask)
        return self._inpaint(image, mask)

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
                self._model("segmenter").load()
                self._load_inpainter()
            with step("segmentation"):
                object_mask = self.segment(image, click_coords, box)
            with step("mask"):
                mask = dilate(object_mask, self.settings["dilation_px"])
            with step("inpainting"):
                output, inpainter_name = self.inpaint(image, mask)

        return RemovalResult(
            image=output,
            mask=mask,
            object_mask=object_mask,
            timings=timings,
            segmenter=self._model("segmenter").name,
            inpainter=inpainter_name,
        )
