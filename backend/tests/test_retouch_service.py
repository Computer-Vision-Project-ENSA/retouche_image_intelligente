"""Tests of the ML service with a fake pipeline. Skipped in CI (no ML package)."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from PIL import Image

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("yaml")

from backend.app.services.retouch import RetouchService  # noqa: E402
from ml.common.pipeline import EmptyMaskError  # noqa: E402


class FakePipeline:
    """Fails if two calculations run at the same time."""

    def __init__(self):
        self.running = False
        self.empty = False

    def _work(self):
        assert not self.running
        self.running = True
        time.sleep(0.02)
        self.running = False

    def segment(self, image, click_coords=None, box=None):
        self._work()
        if self.empty:
            raise EmptyMaskError("nothing")
        return (image[:, :, 0] > 100).astype(np.uint8)

    def inpaint(self, image, mask):
        self._work()
        result = image.copy()
        result[mask > 0] = 7
        return result, "fake"


def test_each_user_gets_their_own_result():
    service = RetouchService(FakePipeline())

    def use(number):
        photo = Image.new("RGB", (10 + number, 8), "black")
        photo.paste((200, 0, 0), (number, 0, number + 1, 8))
        mask, timings = service.segment(photo, click=(number, 0))
        result, model, duration = service.inpaint(photo, mask)
        assert mask.mode == "L" and mask.getbbox() == (number, 0, number + 1, 8)
        assert result.getpixel((number, 0)) == (7, 7, 7)
        assert set(timings) == {"waiting", "segmentation"}
        return result.size, model, duration > 0

    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(use, range(5)))
    assert results == [((10 + n, 8), "fake", True) for n in range(5)]


def test_no_object_gives_no_mask():
    pipeline = FakePipeline()
    pipeline.empty = True
    service = RetouchService(pipeline)
    assert service.segment(Image.new("RGB", (8, 8)), click=(1, 1))[0] is None
