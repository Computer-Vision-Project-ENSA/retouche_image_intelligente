"""Segmentation models: from a click or a box to the mask of one object.

Creating a segmenter is cheap. The heavy libraries and the weights are loaded by
`load()`, which is called automatically on the first use.
"""

import hashlib
from pathlib import Path

import numpy as np

CACHE_DIR = Path.home() / ".cache" / "retouche"


class Segmenter:
    """Common behaviour. Subclasses only say how to build their predictor.

    MobileSAM and SAM 2 predictors share the same interface: `set_image` runs the
    slow image encoder, then `predict` answers a click or a box quickly.
    """

    name = "base"

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.predictor = None
        self._image_key = None

    def _build_predictor(self):
        raise NotImplementedError

    def load(self):
        if self.predictor is None:
            self.predictor = self._build_predictor()

    def forget_image(self):
        """Encode the next image again, even if it is the same (for fair timings)."""
        self._image_key = None

    def _predict(self, image, point, box):
        # The encoder runs again only when the image changes.
        key = (image.shape, hashlib.md5(image.tobytes()).hexdigest())
        if key != self._image_key:
            self._image_key = None  # stays None if set_image fails
            self.predictor.set_image(image)
            self._image_key = key
        return self.predictor.predict(
            point_coords=None if point is None else np.float32([point]),
            point_labels=None if point is None else np.int32([1]),
            box=None if box is None else np.float32(box),
            multimask_output=True,
        )

    def segment(self, image, point=None, box=None):
        """Return a uint8 mask of shape (H, W): 1 on the object, 0 elsewhere.

        Give either `point` (x, y) or `box` [x1, y1, x2, y2], in image pixels.
        The model proposes three masks; the one it trusts most is kept.
        """
        self.load()
        masks, scores, _ = self._predict(image, point, box)
        mask = (masks[int(np.argmax(scores))] > 0).astype(np.uint8)
        if box is not None:
            # A mask asked with a box must not go outside this box.
            x1, y1, x2, y2 = np.round(box).astype(int)
            inside = np.zeros_like(mask)
            inside[max(0, y1) : y2 + 1, max(0, x1) : x2 + 1] = 1
            mask &= inside
        return mask


class MobileSAMSegmenter(Segmenter):
    """MobileSAM: small and fast, the default choice."""

    name = "mobilesam"
    URL = (
        "https://github.com/ChaoningZhang/MobileSAM/raw/"
        "f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights/mobile_sam.pt"
    )
    SHA256_START = "6dbb90523a35330f"

    def _build_predictor(self):
        from mobile_sam import SamPredictor, sam_model_registry
        from torch.hub import download_url_to_file

        path = CACHE_DIR / "mobile_sam.pt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            download_url_to_file(self.URL, str(path), hash_prefix=self.SHA256_START)
        model = sam_model_registry["vit_t"](checkpoint=str(path))
        return SamPredictor(model.to(self.device).eval())


class SAM2Segmenter(Segmenter):
    """SAM 2.1 tiny: more accurate, slower. Needs ml/requirements-gpu.txt."""

    name = "sam2"
    MODEL_ID = "facebook/sam2.1-hiera-tiny"

    def _build_predictor(self):
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        return SAM2ImagePredictor.from_pretrained(self.MODEL_ID, device=self.device)


SEGMENTERS = {cls.name: cls for cls in (MobileSAMSegmenter, SAM2Segmenter)}
