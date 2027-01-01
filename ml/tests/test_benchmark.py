"""Tests of the benchmark with fake models and fake photos."""

import numpy as np
import pandas as pd
import pytest

from ml.benchmark import build_golden_set as gs
from ml.benchmark import run_benchmark as rb
from ml.common.pipeline import ObjectRemovalPipeline
from ml.tests.test_golden_set import QUOTAS, fake_lvis
from ml.tests.test_pipeline import FakeInpainter, FakePredictor, FakeSegmenter


class NearPredictor(FakePredictor):
    """Finds a square around the click, or everything inside the box."""

    def predict(self, point_coords, point_labels, box, multimask_output):
        masks = np.zeros((1, *self.shape), dtype=bool)
        if box is not None:
            masks[0] = True
        else:
            x, y = point_coords[0].astype(int)
            masks[0, y - 5 : y + 6, x - 5 : x + 6] = True
        return masks, np.array([1.0]), None


class NearSegmenter(FakeSegmenter):
    def _build_predictor(self):
        return NearPredictor()


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A 4-photo golden set. Every model call is recorded in `calls`."""
    data = gs.build(fake_lvis(), seed=1, quotas=QUOTAS)
    calls = []

    class Inpainter(FakeInpainter):
        def _run(self, image, mask):
            calls.append(1)
            if len(calls) in fail_at:
                raise RuntimeError("fake\nproblem")
            return super()._run(image, mask)

    def photo(item):
        rng = np.random.default_rng(item["image_id"])
        return rng.integers(0, 200, (300, 400, 3), dtype=np.uint8)

    def fake_pipeline(method, device):
        return ObjectRemovalPipeline(
            segmenter=NearSegmenter(),
            inpainter=Inpainter(),
            fallback=None,
            device=device,
        )

    fail_at = set()
    monkeypatch.setattr(gs, "load_golden_set", lambda: data)
    monkeypatch.setattr(gs, "load_image", photo)
    monkeypatch.setattr(rb, "build_pipeline", fake_pipeline)
    monkeypatch.setattr(
        rb.ev, "LPIPSMetric", lambda device: lambda a, b: float(np.mean(a != b))
    )

    def run(*arguments):
        rb.main(["--device", "cpu", "--output", str(tmp_path), *arguments])
        return pd.read_csv(tmp_path / "evaluation_per_image.csv")

    run.folder, run.calls, run.fail_at = tmp_path, calls, fail_at
    return run


def test_every_case_is_measured(world):
    rows = world("--methods", "do_nothing,mobilesam_telea")
    telea = rows[rows["method"] == "mobilesam_telea"]
    assert len(telea) == 4 * 2 * 2
    assert telea["iou"].notna().all() and telea["total_ms"].notna().all()
    # In test A the true background is unknown: no image score is allowed.
    assert telea.loc[telea["test"] == "A", rb.IMAGE_SCORES].isna().all(axis=None)
    assert telea.loc[telea["test"] == "B", rb.IMAGE_SCORES].notna().all(axis=None)
    nothing = rows[rows["method"] == "do_nothing"]
    assert len(nothing) == 4 and set(nothing["test"]) == {"B"}
    assert nothing[rb.MASK_SCORES + rb.TIMES].isna().all(axis=None)
    assert rows[rb.MEMORY].isna().all(axis=None)  # no GPU, so no number


def test_a_failure_is_recorded_and_the_run_continues(world, capsys):
    world.fail_at.add(3)  # call 1 is the warm-up
    rows = world("--methods", "mobilesam_telea")
    assert len(rows) == 16
    bad = rows[rows["error"].notna()]
    assert bad["error"].tolist() == ["RuntimeError: fake problem"]
    assert bad[rb.MASK_SCORES + rb.TIMES].isna().all(axis=None)
    summary = pd.read_csv(world.folder / "evaluation_summary.csv")
    assert summary.loc[summary["size"] == "all", "failed"].sum() == 1


def test_a_failed_warm_up_does_not_stop_the_method(world):
    world.fail_at.add(1)
    rows = world("--methods", "mobilesam_telea")
    assert len(rows) == 16 and rows["error"].isna().all()


def test_a_stopped_run_continues(world):
    world("--methods", "mobilesam_telea", "--limit", "2")
    assert len(world.calls) == 1 + 8
    rows = world("--methods", "mobilesam_telea")
    assert len(rows) == 16 and not rows.duplicated(rb.KEY).any()
    assert len(world.calls) == (1 + 8) + (1 + 8)
    world("--methods", "mobilesam_telea")
    assert len(world.calls) == 18  # nothing left, not even a warm-up


def test_a_method_that_cannot_load_does_not_stop_the_others(world, monkeypatch):
    working = rb.build_pipeline

    def build(method, device):
        if method == "sam2_lama":
            raise ImportError("sam2 is not installed")
        return working(method, device)

    monkeypatch.setattr(rb, "build_pipeline", build)
    with pytest.raises(SystemExit, match="sam2_lama"):
        world("--methods", "sam2_lama,mobilesam_telea")
    rows = pd.read_csv(world.folder / "evaluation_per_image.csv")
    assert set(rows["method"]) == {"mobilesam_telea"}


def test_summary_keeps_machines_apart_and_marks_missing_methods(world):
    rows = world("--methods", "mobilesam_telea")
    other = rows.assign(hardware="Tesla T4", total_ms=1.0)
    other.to_csv(world.folder / "evaluation_per_image_kaggle.csv", index=False)
    world("--report-only")
    summary = pd.read_csv(world.folder / "evaluation_summary.csv")
    telea = summary[(summary["method"] == "mobilesam_telea")]
    whole = telea[(telea["size"] == "all") & (telea["test"] == "B")]
    assert len(whole) == 2 * 2  # two prompts, two machines
    assert (whole["images"] == 4).all()
    assert (telea.loc[telea["hardware"] == "Tesla T4", "total_ms"] == 1).all()
    missing = summary[summary["status"] == "not run"]
    assert set(missing["method"]) == {
        "do_nothing",
        "mobilesam_lama",
        "mobilesam_sd",
        "sam2_telea",
        "sam2_lama",
        "sam2_sd",
    }
    assert missing[rb.IMAGE_SCORES + rb.TIMES].isna().all(axis=None)


def test_the_gallery_and_blind_ratings(world):
    world("--methods", "mobilesam_telea,mobilesam_lama")
    assert len(list((world.folder / "gallery").glob("*.jpg"))) == 4 * 2 * 2
    template = pd.read_csv(world.folder / "ratings_template.csv", dtype=str)
    assert list(template.columns) == ["rating_id", "picture", "rating"]
    assert len(template) == 4 * 2
    assert all((world.folder / p).exists() for p in template["picture"])

    key = pd.read_csv(world.folder / "ratings_key.csv", dtype=str)
    methods = dict(zip(key["rating_id"], key["method"]))
    template["rating"] = [
        5 if methods[code] == "mobilesam_lama" else 2 for code in template["rating_id"]
    ]
    template.to_csv(world.folder / "ratings.csv", index=False)
    world("--report-only")
    summary = pd.read_csv(world.folder / "ratings_summary.csv", index_col="method")
    assert summary["mean"].to_dict() == {"mobilesam_lama": 5, "mobilesam_telea": 2}


def test_choose_methods():
    assert not rb.NEEDS_GPU & set(rb.choose_methods(None, "cpu"))
    assert rb.choose_methods(None, "cuda") == list(rb.METHODS)
    with pytest.raises(SystemExit, match="needs a GPU"):
        rb.choose_methods(["mobilesam_sd"], "cpu")
    with pytest.raises(SystemExit, match="Unknown"):
        rb.choose_methods(["magic"], "cpu")


def test_limit_keeps_every_size():
    items = [{"size": s} for s in ["small"] * 10 + ["medium"] * 20 + ["large"] * 20]
    sizes = [item["size"] for item in rb.pick(items, 3)]
    assert sizes == ["small", "medium", "large"]
    assert rb.pick(items, None) == items
