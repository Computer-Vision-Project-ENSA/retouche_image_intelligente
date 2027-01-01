"""Tests of the metrics, on small cases that can be computed by hand."""

import math
import time
from pathlib import Path

import numpy as np
import pytest

from ml.common import evaluation as ev


def rect(x1, y1, x2, y2, size=20):
    """Square mask image with a filled rectangle (x2 and y2 are excluded)."""
    mask = np.zeros((size, size), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 1
    return mask


EMPTY = rect(0, 0, 0, 0)
FULL = rect(0, 0, 20, 20)
LEFT = rect(2, 2, 6, 6)  # 16 pixels
SHIFTED = rect(4, 2, 8, 6)  # 16 pixels, 8 of them shared with LEFT
FAR = rect(12, 12, 16, 16)  # 16 pixels, none shared with LEFT


# Segmentation


@pytest.mark.parametrize(
    "pred, gt, expected_iou, expected_dice, expected_ghost, expected_collateral",
    [
        (LEFT, LEFT, 1, 1, 0, 0),
        (FAR, LEFT, 0, 0, 1, 1),
        (SHIFTED, LEFT, 8 / 24, 16 / 32, 8 / 16, 8 / 16),
        (EMPTY, LEFT, 0, 0, 1, 0),
        (EMPTY, EMPTY, 1, 1, 0, 0),
    ],
    ids=["identical", "disjoint", "half overlap", "empty prediction", "both empty"],
)
def test_area_metrics(
    pred, gt, expected_iou, expected_dice, expected_ghost, expected_collateral
):
    assert ev.iou(pred, gt) == pytest.approx(expected_iou)
    assert ev.dice(pred, gt) == pytest.approx(expected_dice)
    assert ev.ghost_ratio(pred, gt) == pytest.approx(expected_ghost)
    assert ev.collateral_ratio(pred, gt) == pytest.approx(expected_collateral)


def test_prediction_without_any_object():
    assert ev.iou(LEFT, EMPTY) == 0
    assert ev.ghost_ratio(LEFT, EMPTY) == 0
    assert math.isnan(ev.collateral_ratio(LEFT, EMPTY))


def test_collateral_can_exceed_one():
    # 400 pixels predicted for a 16-pixel object.
    assert ev.collateral_ratio(FULL, LEFT) == pytest.approx(384 / 16)


def test_mask_values_do_not_matter():
    assert ev.iou(LEFT * 255, LEFT.astype(bool)) == 1


@pytest.mark.parametrize(
    "metric", [ev.iou, ev.dice, ev.boundary_f1, ev.ghost_ratio, ev.collateral_ratio]
)
def test_masks_with_different_shapes_are_refused(metric):
    with pytest.raises(ValueError, match="same shape"):
        metric(LEFT, rect(2, 2, 6, 6, size=10))


@pytest.mark.parametrize(
    "pred, gt, expected",
    [
        (LEFT, LEFT, 1),
        (FAR, LEFT, 0),
        (EMPTY, EMPTY, 1),
        (EMPTY, LEFT, 0),
        (LEFT, EMPTY, 0),
        (FULL, FULL, 1),
        (FULL, EMPTY, 0),
        (FULL, LEFT, 0),
    ],
)
def test_boundary_f1_simple_cases(pred, gt, expected):
    assert ev.boundary_f1(pred, gt) == expected


def test_boundary_f1_tolerance():
    # A 4x4 square has a 12-pixel contour. Moved by 1 px to the right, 6 contour
    # pixels fall on the old contour: the top and bottom rows share 3 pixels each,
    # and the side columns share none.
    moved = rect(3, 2, 7, 6)
    assert ev.boundary_f1(moved, LEFT, tolerance=0) == pytest.approx(6 / 12)
    assert ev.boundary_f1(moved, LEFT, tolerance=1) == 1


def test_boundary_f1_refuses_negative_tolerance():
    with pytest.raises(ValueError, match="tolerance"):
        ev.boundary_f1(LEFT, LEFT, tolerance=-1)


# Inpainting


def gray(value, size=20):
    return np.full((size, size, 3), value, dtype=np.uint8)


def test_psnr_identical_and_empty_hole():
    assert ev.psnr_hole(gray(100), gray(100), LEFT) == math.inf
    assert math.isnan(ev.psnr_hole(gray(100), gray(100), EMPTY))


def test_psnr_known_value():
    # Every pixel differs by 10, so MSE = 100.
    expected = 10 * math.log10(255**2 / 100)
    assert ev.psnr_hole(gray(100), gray(110), LEFT) == pytest.approx(expected)
    # uint8 must not wrap around: 110 - 100 and 100 - 110 give the same error.
    assert ev.psnr_hole(gray(110), gray(100), LEFT) == pytest.approx(expected)


def test_psnr_ignores_pixels_outside_the_hole():
    pred = gray(100)
    pred[15:, 15:] = 0
    assert ev.psnr_hole(gray(100), pred, LEFT) == math.inf


def test_ssim_identical_and_known_value():
    image = np.random.default_rng(0).integers(0, 256, (20, 20, 3), dtype=np.uint8)
    assert ev.ssim_crop(image, image) == pytest.approx(1)
    # Flat images have no variance: only the brightness term is left.
    c1 = (0.01 * 255) ** 2
    expected = (2 * 100 * 110 + c1) / (100**2 + 110**2 + c1)
    assert ev.ssim_crop(gray(100), gray(110)) == pytest.approx(expected)


def test_ssim_is_nan_when_not_defined():
    assert math.isnan(ev.ssim_crop(gray(0, size=2), gray(0, size=2)))
    assert math.isnan(ev.ssim_crop(gray(0, size=8), gray(0, size=9)))


def test_crop_slices_stays_inside_the_image():
    assert ev.crop_slices(LEFT, 1, LEFT.shape) == (slice(1, 7), slice(1, 7))
    assert ev.crop_slices(LEFT, 50, LEFT.shape) == (slice(0, 20), slice(0, 20))
    with pytest.raises(ValueError, match="Empty mask"):
        ev.crop_slices(EMPTY, 1, EMPTY.shape)


def test_lpips_is_loaded_only_when_used(monkeypatch):
    calls = []
    monkeypatch.setattr(ev.LPIPSMetric, "_load", lambda self: calls.append(1))
    metric = ev.LPIPSMetric()
    assert math.isnan(metric(gray(0, size=8), gray(0, size=9)))
    assert calls == []
    metric(gray(0), gray(0))
    assert calls == [1]


def test_lpips_that_cannot_load_gives_nan_and_warns_once(monkeypatch, caplog):
    # None in sys.modules makes `import lpips` fail.
    monkeypatch.setitem(ev.sys.modules, "lpips", None)
    metric = ev.LPIPSMetric()
    assert math.isnan(metric(gray(0), gray(0)))
    assert math.isnan(metric(gray(0), gray(0)))
    assert len(caplog.records) == 1


def test_lpips_real_network():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lpips")
    weights = Path(torch.hub.get_dir()) / "checkpoints"
    if not list(weights.glob("alexnet-*.pth")):
        pytest.skip("AlexNet weights are not in the cache")
    image = np.random.default_rng(0).integers(0, 256, (40, 60, 3), dtype=np.uint8)
    metric = ev.LPIPSMetric()
    assert metric(image, image) == pytest.approx(0, abs=1e-6)
    assert metric(image, 255 - image) > 0.05


# Speed and memory


def test_timed_on_cpu(monkeypatch):
    monkeypatch.setattr(ev, "_cuda", lambda: None)

    def slow_add(a, b=0):
        time.sleep(0.02)
        return a + b

    output, latency_ms, extra_vram_mb = ev.timed(slow_add, 2, b=3)
    assert output == 5
    assert latency_ms >= 19
    assert extra_vram_mb == 0


def test_timed_reports_extra_vram(monkeypatch):
    class FakeCuda:
        def synchronize(self):
            pass

        def reset_peak_memory_stats(self):
            pass

        def memory_allocated(self):
            return 100 * 2**20

        def max_memory_allocated(self):
            return 350 * 2**20

    monkeypatch.setattr(ev, "_cuda", FakeCuda)
    assert ev.timed(lambda: None).extra_vram_mb == 250


# Human score


def write_csv(tmp_path, text):
    path = tmp_path / "ratings.csv"
    path.write_text(text)
    return path


def test_mos_summary(tmp_path):
    path = write_csv(
        tmp_path, "image_id,method,rating\n1,a,5\n2,a,4\n3,a,\n1,b,2\n1,c,\n"
    )
    summary = ev.mos_summary(path)
    assert summary.loc["a", "mean"] == 4.5
    assert summary.loc["a", "count"] == 2
    assert summary.loc["b", "mean"] == 2
    assert summary.loc["c", "count"] == 0
    assert math.isnan(summary.loc["c", "mean"])


@pytest.mark.parametrize(
    "text, message",
    [
        ("method,rating\na,6\n", "between 1 and 5"),
        ("method,rating\na,0\n", "between 1 and 5"),
        ("method,rating\n,3\n", "no method"),
        ("method,score\na,3\n", "rating"),
    ],
)
def test_mos_summary_refuses_bad_files(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        ev.mos_summary(write_csv(tmp_path, text))
