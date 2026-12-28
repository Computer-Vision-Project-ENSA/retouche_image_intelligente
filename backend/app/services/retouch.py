"""The machine learning part of the API.

Import this file only when it is needed: it uses NumPy, OpenCV and torch, which
are not installed in CI.
"""

import time
from threading import Lock

import numpy as np
from PIL import Image

from ml.common.pipeline import EmptyMaskError, ObjectRemovalPipeline


def _ms(start):
    return round((time.perf_counter() - start) * 1e3, 1)


class RetouchService:
    """One pipeline shared by all users.

    The lock lets one calculation run at a time: the segmenter keeps the last image
    in memory, so two users at the same moment would mix their photos.
    The models are loaded on the first call, which is therefore slower.
    """

    def __init__(self, pipeline=None):
        self._pipeline = pipeline or ObjectRemovalPipeline()
        self._lock = Lock()

    def segment(self, photo, click=None, box=None):
        """Return the mask (255 on the object) and the timings in milliseconds.

        The mask is None if there is no object at this place.
        """
        pixels = np.asarray(photo)
        start = time.perf_counter()
        with self._lock:
            timings = {"waiting": _ms(start)}
            start = time.perf_counter()
            try:
                mask = self._pipeline.segment(pixels, click_coords=click, box=box)
            except EmptyMaskError:
                mask = None
            timings["segmentation"] = _ms(start)
        return None if mask is None else Image.fromarray(mask * 255), timings

    def inpaint(self, photo, mask):
        """Return the filled photo, the model name and the time in milliseconds."""
        pixels, hole = np.asarray(photo), np.asarray(mask)
        with self._lock:
            start = time.perf_counter()
            filled, model = self._pipeline.inpaint(pixels, hole)
            duration = _ms(start)
        return Image.fromarray(filled), model, duration


# Created once, when this file is first imported.
service = RetouchService()
