"""Metrics for the object-removal pipeline (segmentation, inpainting, speed, human).

PSNR, SSIM, LPIPS and `timed` follow
`ml/retouching/evaluation/4-inpainting-benchmark.ipynb`, so new numbers can be
compared with the ones the team already measured.

Conventions:
- a mask is a 2D array; every value above 0 belongs to the object;
- an image is an RGB uint8 array of shape (H, W, 3);
- NaN means "this metric is not defined here", never "bad score".
"""

import logging
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------------


def _mask_pair(pred, gt):
    """Return both masks as boolean arrays, after checking their shapes."""
    pred, gt = np.asarray(pred) > 0, np.asarray(gt) > 0
    if pred.ndim != 2 or pred.shape != gt.shape:
        raise ValueError(
            f"Masks must be 2D with the same shape, got {pred.shape} and {gt.shape}."
        )
    return pred, gt


def iou(pred, gt) -> float:
    """Intersection over Union: |P ∩ G| / |P ∪ G|.

    1 is perfect, 0 means no overlap. Two empty masks agree, so they score 1.
    """
    pred, gt = _mask_pair(pred, gt)
    union = np.count_nonzero(pred | gt)
    if union == 0:
        return 1.0
    return np.count_nonzero(pred & gt) / union


def dice(pred, gt) -> float:
    """Dice score: 2 |P ∩ G| / (|P| + |G|).

    Same idea as IoU but softer on small errors. Two empty masks score 1.
    """
    pred, gt = _mask_pair(pred, gt)
    total = np.count_nonzero(pred) + np.count_nonzero(gt)
    if total == 0:
        return 1.0
    return 2 * np.count_nonzero(pred & gt) / total


def _boundary(mask):
    """Object pixels that touch the background (mask minus its 3x3 erosion).

    The image border does not count as a contour, as in segmentation notebook 2.
    """
    mask = mask.astype(np.uint8)
    return (mask - cv2.erode(mask, np.ones((3, 3), np.uint8))) > 0


def _share_near(points, target, tolerance):
    """Share of `points` at most `tolerance` pixels away from `target`."""
    # distanceTransform gives the distance to the nearest zero pixel.
    distance = cv2.distanceTransform(
        (~target).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    return float(np.mean(distance[points] <= tolerance + 1e-3))


def boundary_f1(pred, gt, tolerance: int = 2) -> float:
    """Contour quality: 2 * precision * recall / (precision + recall).

    precision = share of the predicted contour within `tolerance` px of the true one.
    recall    = share of the true contour within `tolerance` px of the predicted one.

    IoU hides bad edges on large objects; this metric shows them.
    Two empty masks score 1, one empty mask scores 0.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0.")
    pred, gt = _mask_pair(pred, gt)
    if not pred.any() or not gt.any():
        return float(pred.any() == gt.any())
    pred_edge, gt_edge = _boundary(pred), _boundary(gt)
    if not pred_edge.any() or not gt_edge.any():
        # A mask that fills the whole image has no contour.
        return float(pred_edge.any() == gt_edge.any())
    precision = _share_near(pred_edge, gt_edge, tolerance)
    recall = _share_near(gt_edge, pred_edge, tolerance)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def ghost_ratio(pred, gt) -> float:
    """Part of the object that was missed: |G \\ P| / |G|.

    These pixels stay in the final photo as a "ghost". 0 is perfect, 1 means the
    whole object is left. No object means nothing can be left, so the score is 0.
    """
    pred, gt = _mask_pair(pred, gt)
    if not gt.any():
        return 0.0
    return np.count_nonzero(gt & ~pred) / np.count_nonzero(gt)


def collateral_ratio(pred, gt) -> float:
    """Background erased by mistake, relative to the object size: |P \\ G| / |G|.

    0 is perfect. It can be above 1: 2.0 means that the wrongly erased area is
    twice as big as the object. If there is no object, the score is 0 for an empty
    prediction and NaN otherwise (there is no size to compare with).
    """
    pred, gt = _mask_pair(pred, gt)
    if not gt.any():
        return float("nan") if pred.any() else 0.0
    return np.count_nonzero(pred & ~gt) / np.count_nonzero(gt)


# --------------------------------------------------------------------------
# Inpainting
# --------------------------------------------------------------------------


def crop_slices(mask, margin: int, shape):
    """Return (rows, columns) slices of the mask box, grown by `margin` pixels.

    SSIM and LPIPS are measured on this crop. On the full image, the untouched
    pixels would hide the errors made inside the hole.
    """
    if margin < 0:
        raise ValueError("margin must be >= 0.")
    ys, xs = np.where(np.asarray(mask) > 0)
    if len(xs) == 0:
        raise ValueError("Empty mask: it has no bounding box.")
    h, w = shape[:2]
    return (
        slice(int(max(0, ys.min() - margin)), int(min(h, ys.max() + margin + 1))),
        slice(int(max(0, xs.min() - margin)), int(min(w, xs.max() + margin + 1))),
    )


def psnr_hole(gt, pred, mask) -> float:
    """PSNR inside the hole, in dB: 10 * log10(255² / MSE).

    MSE is the mean squared difference over the mask pixels only. Higher is better.
    Identical pixels give infinity, an empty mask gives NaN.
    """
    m = np.asarray(mask) > 0
    if not m.any():
        return float("nan")
    diff = np.asarray(gt, np.float64)[m] - np.asarray(pred, np.float64)[m]
    mse = np.mean(diff**2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def ssim_crop(gt, pred) -> float:
    """Structural similarity of two crops, averaged over small windows.

    SSIM = (2 μa μb + C1)(2 σab + C2) / ((μa² + μb² + C1)(σa² + σb² + C2))

    μ is the mean, σ² the variance, σab the covariance, C1 = (0.01 * 255)² and
    C2 = (0.03 * 255)². 1 means identical. The window is 7x7, or smaller for tiny
    crops. Different shapes, or a crop under 3 px, give NaN.
    """
    if gt.shape != pred.shape or gt.ndim != 3:
        return float("nan")
    win = min(7, *gt.shape[:2])
    if win % 2 == 0:
        win -= 1
    if win < 3:
        return float("nan")
    return float(
        structural_similarity(gt, pred, channel_axis=2, data_range=255, win_size=win)
    )


class LPIPSMetric:
    """Perceptual distance between two crops (LPIPS with AlexNet).

    LPIPS = Σ_layers mean_xy || w * (features(a) - features(b)) ||²

    0 means identical, lower is better. It follows human judgement better than PSNR
    or SSIM. Crops are resized to fit `size` x `size` and padded with black.

    The network is loaded on the first real comparison, not when the object is
    created. If it cannot be loaded, a warning is logged and scores are NaN.
    """

    def __init__(self, device: str = "cpu", size: int = 256):
        self.device, self.size = device, size
        self.net = None
        self._load_failed = False

    def _load(self):
        try:
            import lpips
            import torch

            # The small weight file shipped inside the lpips package uses an old
            # format that recent torch versions refuse by default. It comes from
            # the installed package, so we can trust it and load it ourselves.
            path = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
            weights = torch.load(path, map_location="cpu", weights_only=False)
            net = lpips.LPIPS(net="alex", pretrained=False, verbose=False)
            unknown = [k for k in weights if k not in net.state_dict()]
            if unknown:
                raise RuntimeError(f"Unexpected LPIPS weights: {unknown}")
            net.load_state_dict(weights, strict=False)
            self.net = net.to(self.device).eval()
        except Exception as exc:
            self._load_failed = True
            logger.warning("LPIPS is not available, scores will be NaN: %s", exc)

    def _prepare(self, image):
        import torch

        h, w = image.shape[:2]
        scale = min(self.size / h, self.size / w)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top : top + nh, left : left + nw] = resized
        tensor = torch.from_numpy(canvas).permute(2, 0, 1).float()
        return tensor.div(127.5).sub(1).unsqueeze(0).to(self.device)

    def __call__(self, a, b) -> float:
        if a.size == 0 or a.shape != b.shape:
            return float("nan")
        if self.net is None and not self._load_failed:
            self._load()
        if self.net is None:
            return float("nan")
        import torch

        with torch.inference_mode():
            return float(self.net(self._prepare(a), self._prepare(b)).item())


# --------------------------------------------------------------------------
# Speed and memory
# --------------------------------------------------------------------------


class Timed(NamedTuple):
    """Result of `timed`. Unpacks as `output, latency_ms, extra_vram_mb`."""

    output: Any
    latency_ms: float
    extra_vram_mb: float


def _cuda():
    """Return torch.cuda if the program already uses torch with a GPU."""
    # Reading sys.modules avoids importing torch just to time a CPU function.
    torch = sys.modules.get("torch")
    return torch.cuda if torch is not None and torch.cuda.is_available() else None


def timed(fn, *args, **kwargs) -> Timed:
    """Call `fn(*args, **kwargs)` and measure it.

    latency_ms    = (end - start) * 1000
    extra_vram_mb = (peak memory during the call - memory before it) / 2^20

    The memory used by the model weights is not included if the model was loaded
    before the call. Without a GPU, extra_vram_mb is 0. The first call of a model is
    slower, so do one warm-up call before measuring.
    """
    cuda = _cuda()
    before = 0
    if cuda:
        # GPU work is asynchronous: wait for it before reading the clock.
        cuda.synchronize()
        cuda.reset_peak_memory_stats()
        before = cuda.memory_allocated()
    start = time.perf_counter()
    output = fn(*args, **kwargs)
    if cuda:
        cuda.synchronize()
    latency_ms = (time.perf_counter() - start) * 1e3
    extra = max(0, cuda.max_memory_allocated() - before) / 2**20 if cuda else 0.0
    return Timed(output, latency_ms, extra)


# --------------------------------------------------------------------------
# Human score
# --------------------------------------------------------------------------


def mos_summary(csv_path) -> pd.DataFrame:
    """Mean Opinion Score of each method: MOS = sum(ratings) / count(ratings).

    The CSV needs the columns `method` and `rating`, one line per rating, from
    1 (bad) to 5 (excellent). Other columns are ignored.

    An empty rating means "not rated yet": it is not counted. A method without any
    rating stays in the table with count 0 and an empty (NaN) mean.
    Returns a table indexed by method, with the columns `mean` and `count`.
    """
    data = pd.read_csv(csv_path)
    missing = {"method", "rating"} - set(data.columns)
    if missing:
        raise ValueError(f"Missing column(s) in {csv_path}: {sorted(missing)}")
    if data["method"].isna().any():
        raise ValueError(f"Some lines have no method in {csv_path}.")
    data["rating"] = pd.to_numeric(data["rating"])
    rated = data["rating"].dropna()
    wrong = rated[~rated.between(1, 5)]
    if not wrong.empty:
        raise ValueError(f"Ratings must be between 1 and 5, got {wrong.tolist()}.")
    return data.groupby("method")["rating"].agg(["mean", "count"])
