"""Tests of the two separate steps, `segment` and `inpaint`, with fake models."""

import cv2
import numpy as np
import pytest

from ml.common.pipeline import (
    MAX_SIDE,
    EmptyMaskError,
    ObjectRemovalPipeline,
    crop_around,
)
from ml.retouching.inference.inpainters import Inpainter
from ml.segmentation.inference.segmenters import Segmenter


class SquareSegmenter(Segmenter):
    """Finds a square of 10 px, or nothing."""

    name = "square"

    def __init__(self, empty=False):
        super().__init__()
        self.empty = empty

    def load(self):
        pass

    def segment(self, image, point=None, box=None):
        self.prompt = (point, box)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        if not self.empty:
            mask[10:20, 20:30] = 1
        return mask


class SpyInpainter(Inpainter):
    """Paints everything in 255 and remembers what it received."""

    name = "spy"

    def __init__(self, error=None):
        super().__init__()
        self.error = error
        self.calls = []

    def load(self):
        pass

    def _run(self, image, mask):
        self.calls.append((image.copy(), mask.copy()))
        if self.error:
            raise self.error
        return np.full_like(image, 255)


def make(**overrides):
    settings = {"segmenter": SquareSegmenter(), "inpainter": SpyInpainter()}
    return ObjectRemovalPipeline(**{**settings, **overrides})


def photo(height, width):
    values = np.random.default_rng(0).integers(0, 200, (height, width, 3))
    return values.astype(np.uint8)


def hole(height, width, rows, columns):
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[slice(*rows), slice(*columns)] = 1
    return mask


# segment


def test_segment_returns_the_mask_before_dilation():
    pipeline = make()
    image = photo(40, 60)
    mask = pipeline.segment(image, click_coords=(25, 15))
    assert mask.dtype == np.uint8 and mask.sum() == 10 * 10
    result = pipeline.process(image, click_coords=(25, 15))
    assert np.array_equal(result.object_mask, mask)
    assert result.mask.sum() > mask.sum()


def test_segment_pads_the_box():
    pipeline = make(box_padding=0.10)
    pipeline.segment(photo(40, 60), box=[20, 10, 24, 19])
    assert pipeline.settings["segmenter"].prompt == (None, [19.75, 9.5, 24.25, 19.5])


def test_segment_errors():
    image = photo(40, 60)
    with pytest.raises(ValueError, match="Give a click"):
        make().segment(image)
    with pytest.raises(ValueError, match="outside"):
        make().segment(image, click_coords=(60, 0))
    with pytest.raises(EmptyMaskError):
        make(segmenter=SquareSegmenter(empty=True)).segment(image, click_coords=(1, 1))


# inpaint


@pytest.mark.parametrize("scale", [1, 255, True])
def test_inpaint_fills_exactly_the_mask(scale):
    image = photo(40, 60)
    mask = hole(40, 60, (5, 9), (0, 7))
    output, name = make().inpaint(image, mask * scale)
    assert name == "spy"
    assert (output[mask == 1] == 255).all()
    assert np.array_equal(output[mask == 0], image[mask == 0])


def test_inpaint_errors():
    image = photo(40, 60)
    with pytest.raises(ValueError, match="does not fit"):
        make().inpaint(image, np.ones((60, 40), dtype=np.uint8))
    with pytest.raises(EmptyMaskError, match="empty"):
        make().inpaint(image, np.zeros((40, 60), dtype=np.uint8))


def test_at_the_limit_the_model_receives_the_whole_image():
    image = photo(300, MAX_SIDE)
    mask = hole(300, MAX_SIDE, (5, 9), (0, 7))
    pipeline = make()
    pipeline.inpaint(image, mask)
    [(seen, seen_mask)] = pipeline.settings["inpainter"].calls
    assert np.array_equal(seen, image) and np.array_equal(seen_mask, mask)


@pytest.mark.parametrize(
    "rows, columns",
    [
        ((700, 800), (900, 1000)),  # in the middle, small
        ((0, 60), (0, 50)),  # corners and borders
        ((1440, 1500), (1950, 2000)),
        ((0, 1500), (400, 420)),
        ((150, 1450), (200, 1900)),  # large: the crop is reduced
        ((0, 1500), (0, 2000)),  # everything
        ((777, 778), (1999, 2000)),  # one pixel
    ],
)
def test_large_photo(rows, columns):
    image = photo(1500, 2000)
    before = image.copy()
    mask = hole(1500, 2000, rows, columns)
    pipeline = make()
    output, _ = pipeline.inpaint(image, mask)
    assert output.shape == image.shape and output.dtype == np.uint8
    assert np.array_equal(output[mask == 0], image[mask == 0])
    assert np.array_equal(image, before)
    [(seen, seen_mask)] = pipeline.settings["inpainter"].calls
    filled = mask
    if seen.shape != image[crop_around(mask)].shape:
        # The crop was reduced, so the edge of the hole blends with the background.
        filled = cv2.erode(mask, np.ones((9, 9), dtype=np.uint8))
    assert filled.any() and (output[filled == 1] == 255).all()
    assert max(seen.shape[:2]) <= MAX_SIDE
    assert seen_mask.any()


def test_small_object_in_a_large_photo_keeps_its_details():
    image = photo(1500, 2000)
    mask = hole(1500, 2000, (700, 800), (900, 1000))
    pipeline = make()
    pipeline.inpaint(image, mask)
    [(seen, seen_mask)] = pipeline.settings["inpainter"].calls
    area = crop_around(mask)
    assert np.array_equal(seen, image[area])  # not reduced
    assert seen_mask.sum() == mask.sum()


def test_reduced_crop_hides_the_whole_object():
    """No pixel of the object may reach the model outside the hole."""
    image = np.zeros((3000, 4000, 3), dtype=np.uint8)
    mask = hole(3000, 4000, (301, 2502), (403, 3604))
    image[mask == 1] = 200
    pipeline = make()
    pipeline.inpaint(image, mask)
    [(seen, seen_mask)] = pipeline.settings["inpainter"].calls
    assert max(seen.shape[:2]) == MAX_SIDE
    assert (seen[seen_mask == 0] == 0).all()


def test_crop_is_moved_at_the_border():
    rows, columns = crop_around(hole(1500, 2000, (0, 100), (1900, 2000)))
    assert (rows.start, rows.stop) == (0, 356)  # 100 + 2 x 128
    assert (columns.start, columns.stop) == (1644, 2000)


def test_fallback_also_works_on_a_large_photo():
    image = photo(1500, 2000)
    mask = hole(1500, 2000, (700, 720), (900, 920))
    pipeline = make(inpainter=SpyInpainter(error=MemoryError()))
    output, name = pipeline.inpaint(image, mask)
    assert name == "telea (fallback)"
    assert np.array_equal(output[mask == 0], image[mask == 0])
