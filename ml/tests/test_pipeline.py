"""Tests of the pipeline with small fake models: no torch, no weights, no network."""

import logging
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ml.common.pipeline import EmptyMaskError, ObjectRemovalPipeline, dilate, pad_box
from ml.retouching.inference.inpainters import (
    Inpainter,
    StableDiffusionInpainter,
    TeleaInpainter,
)
from ml.segmentation.inference.segmenters import Segmenter

IMAGE = np.random.default_rng(0).integers(0, 200, (40, 60, 3), dtype=np.uint8)


class FakePredictor:
    """Same interface as the SAM predictors. The object is x 20-29, y 10-19."""

    def __init__(self, empty=False):
        self.empty = empty
        self.encoded = 0
        self.prompts = []

    def set_image(self, image):
        self.encoded += 1
        self.shape = image.shape[:2]

    def predict(self, point_coords, point_labels, box, multimask_output):
        self.prompts.append((point_coords, box))
        masks = np.zeros((3, *self.shape), dtype=bool)
        masks[0] = True  # a wrong mask with a low score
        if not self.empty:
            masks[1, 10:20, 20:30] = True
        return masks, np.array([0.2, 0.9, 0.1]), None


class FakeSegmenter(Segmenter):
    name = "fake-segmenter"

    def __init__(self, empty=False):
        super().__init__()
        self.empty = empty

    def _build_predictor(self):
        return FakePredictor(self.empty)


class FakeInpainter(Inpainter):
    """Paints the WHOLE image in 255, or fails in the requested way."""

    name = "fake-inpainter"

    def __init__(self, load_error=None, run_error=None):
        super().__init__()
        self.load_error, self.run_error = load_error, run_error
        self.load_calls = 0

    def _build_model(self):
        self.load_calls += 1
        if self.load_error:
            raise self.load_error
        return "ready"

    def _run(self, image, mask):
        if self.run_error:
            raise self.run_error
        return np.full_like(image, 255)


def make(**overrides):
    settings = {"segmenter": FakeSegmenter(), "inpainter": FakeInpainter()}
    return ObjectRemovalPipeline(**{**settings, **overrides})


# Normal use


@pytest.mark.parametrize(
    "prompt", [{"click_coords": (25, 15)}, {"options": {"box": [18, 8, 32, 22]}}]
)
def test_only_the_mask_is_changed(prompt):
    before = IMAGE.copy()
    result = make().process(IMAGE, **prompt)
    inside = result.mask == 1
    assert np.array_equal(result.image[~inside], IMAGE[~inside])
    assert (result.image[inside] == 255).all()
    assert inside[10:20, 20:30].all() and not inside.all()
    assert np.array_equal(IMAGE, before)  # the input is not modified
    assert (result.segmenter, result.inpainter) == ("fake-segmenter", "fake-inpainter")


def test_every_step_is_timed_and_logged(caplog):
    with caplog.at_level(logging.INFO):
        timings = make().process(IMAGE, click_coords=(25, 15)).timings
    steps = {"load", "segmentation", "mask", "inpainting", "total"}
    assert set(timings) == steps
    assert timings["total"] >= sum(timings[s] for s in steps - {"total"})
    assert all(f"{s}:" in caplog.text for s in steps)


def test_box_is_padded_and_limits_the_mask():
    pipeline = make(dilation_px=0, box_padding=0.10)
    # Width 5 and height 10: padding adds 0.25 px and 0.5 px on each side.
    mask = pipeline.process(IMAGE, options={"box": [20, 10, 24, 19]}).mask
    _, box = pipeline._model("segmenter").predictor.prompts[0]
    assert box.tolist() == [19.75, 9.5, 24.25, 19.5]
    assert mask.sum() == 5 * 10


def test_same_image_is_encoded_once():
    pipeline = make()
    pipeline.process(IMAGE, click_coords=(25, 15))
    pipeline.process(IMAGE, click_coords=(26, 16))
    assert pipeline._model("segmenter").predictor.encoded == 1
    pipeline.process(IMAGE + 1, click_coords=(25, 15))
    assert pipeline._model("segmenter").predictor.encoded == 2


def test_dilate_and_pad_box():
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[4, 4] = 1
    assert dilate(mask, 0).sum() == 1
    assert dilate(mask, 1).sum() == 5  # a cross
    assert pad_box([0, 0, 59, 39], 0.10, 60, 40) == [0, 0, 59, 39]


# Errors


@pytest.mark.parametrize(
    "image, error",
    [
        ("photo.jpg", TypeError),
        (IMAGE.astype(np.float32), ValueError),
        (IMAGE[:, :, 0], ValueError),
        (np.zeros((40, 60, 4), dtype=np.uint8), ValueError),
    ],
)
def test_wrong_image(image, error):
    with pytest.raises(error, match="image must be"):
        make().process(image, click_coords=(25, 15))


@pytest.mark.parametrize(
    "click, options, message",
    [
        (None, None, "Give a click"),
        ((25, 15), {"box": [18, 8, 32, 22]}, "not both"),
        ((60, 15), None, "outside"),
        ((-1, 15), None, "outside"),
        ((1, 2, 3), None, "A click is"),
        (None, {"box": [32, 8, 18, 22]}, "not valid"),
        (None, {"box": [18, 8, 61, 22]}, "not valid"),
        (None, {"box": [18, 8, 32]}, "A box is"),
        ((25, 15), {"boxx": 1}, "Unknown option"),
    ],
)
def test_wrong_prompt(click, options, message):
    with pytest.raises(ValueError, match=message):
        make().process(IMAGE, click_coords=click, options=options)


def test_empty_mask():
    with pytest.raises(EmptyMaskError, match="No object"):
        make(segmenter=FakeSegmenter(empty=True)).process(IMAGE, click_coords=(1, 1))


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"segmenter": "sam9"}, "Unknown segmenter"),
        ({"dilatation": 3}, "Unknown setting"),
        ({"dilation_px": -1}, ">= 0"),
    ],
)
def test_wrong_settings(overrides, message):
    with pytest.raises(ValueError, match=message):
        make(**overrides)


# Fallback


def test_fallback_when_the_model_cannot_load(caplog):
    broken = FakeInpainter(load_error=OSError("no network"))
    pipeline = make(inpainter=broken)
    for _ in range(2):
        result = pipeline.process(IMAGE, click_coords=(25, 15))
        assert result.inpainter == "telea (fallback)"
    outside = result.mask == 0
    assert np.array_equal(result.image[outside], IMAGE[outside])
    assert broken.load_calls == 1
    assert "no network" in caplog.text


@pytest.mark.parametrize(
    "error",
    [
        MemoryError(),
        RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"),
        RuntimeError("DefaultCPUAllocator: can't allocate memory"),
    ],
)
def test_fallback_when_memory_is_full(error, caplog):
    inpainter = FakeInpainter(run_error=error)
    pipeline = make(inpainter=inpainter)
    result = pipeline.process(IMAGE, click_coords=(25, 15))
    assert result.inpainter == "telea (fallback)"
    assert "out of memory" in caplog.text
    # A smaller image may fit, so the main model is tried again next time.
    inpainter.run_error = None
    result = pipeline.process(IMAGE, click_coords=(25, 15))
    assert result.inpainter == "fake-inpainter"


def test_other_errors_are_not_hidden():
    pipeline = make(inpainter=FakeInpainter(run_error=RuntimeError("a real bug")))
    with pytest.raises(RuntimeError, match="a real bug"):
        pipeline.process(IMAGE, click_coords=(25, 15))


def test_without_fallback_the_error_is_raised():
    pipeline = make(inpainter=FakeInpainter(load_error=OSError("no")), fallback=None)
    with pytest.raises(OSError):
        pipeline.process(IMAGE, click_coords=(25, 15))


# Models


def test_heavy_libraries_are_not_imported_early():
    code = (
        "import sys; from ml.common.pipeline import ObjectRemovalPipeline; "
        "ObjectRemovalPipeline(); "
        "print([m for m in ('torch', 'mobile_sam', 'sam2', 'diffusers') "
        "if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_telea_fills_a_flat_image():
    image = np.full((40, 60, 3), (10, 120, 230), dtype=np.uint8)
    mask = np.zeros((40, 60), dtype=np.uint8)
    mask[10:20, 20:30] = 1
    damaged = image.copy()
    damaged[mask == 1] = 0
    # OpenCV rounds its averages, so allow 2 levels out of 255.
    assert np.allclose(TeleaInpainter()(damaged, mask), image, rtol=0, atol=2)


def test_stable_diffusion_does_not_depend_on_image_order():
    torch = pytest.importorskip("torch")
    from PIL import Image

    def fake_pipe(generator, height, width, **_):
        noise = torch.randint(0, 256, (height, width, 3), generator=generator)
        picture = Image.fromarray(noise.numpy().astype(np.uint8))
        return SimpleNamespace(images=[picture], nsfw_content_detected=None)

    inpainter = StableDiffusionInpainter(seed=1)
    inpainter.model = fake_pipe
    mask = np.zeros((40, 60), dtype=np.uint8)
    mask[10:20, 20:30] = 1
    first = inpainter(IMAGE, mask)
    assert np.array_equal(first, inpainter(IMAGE, mask))
    inpainter.seed = 2
    assert not np.array_equal(first, inpainter(IMAGE, mask))


def test_stable_diffusion_blocked_result_is_an_error():
    pytest.importorskip("torch")
    from PIL import Image

    black = SimpleNamespace(
        images=[Image.new("RGB", (512, 512))], nsfw_content_detected=[True]
    )
    inpainter = StableDiffusionInpainter()
    inpainter.model = lambda **_: black
    with pytest.raises(RuntimeError, match="safety filter"):
        inpainter(IMAGE, np.ones((40, 60), dtype=np.uint8))
