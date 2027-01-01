"""Tests of the golden set, with a tiny fake LVIS file and no network."""

import cv2
import numpy as np
import pytest

from ml.benchmark import build_golden_set as gs

QUOTAS = {"small": 1, "medium": 2, "large": 1}


def square(x, y, side):
    return [[x, y, x + side, y, x + side, y + side, x, y + side]]


def fake_lvis():
    """Eight 400x300 photos. Each one holds one square object."""
    names = ["cup", "dog", "car", "bench", "person", "skirt", "bird", "lamp"]
    sides = [20, 50, 60, 110, 50, 50, 20, 60]
    lvis = {
        "images": [
            {
                "id": i,
                "width": 400,
                "height": 300,
                "license": 4,
                "coco_url": f"http://example.com/{i}.jpg",
                "flickr_url": "",
            }
            for i in range(8)
        ],
        "categories": [{"id": i, "name": name} for i, name in enumerate(names)],
        "annotations": [
            {
                "id": 100 + i,
                "image_id": i,
                "category_id": i,
                "area": side**2,
                "bbox": [40, 30, side, side],
                "segmentation": square(40, 30, side),
            }
            for i, side in enumerate(sides)
        ],
    }
    return lvis


def categories(golden):
    return {item["category"] for item in golden["items"]}


def test_quotas_and_same_seed_same_result():
    golden = gs.build(fake_lvis(), seed=1, quotas=QUOTAS)
    assert [i["size"] for i in golden["items"]] == [
        "small",
        "medium",
        "medium",
        "large",
    ]
    assert len(categories(golden)) == 4
    assert golden == gs.build(fake_lvis(), seed=1, quotas=QUOTAS)


@pytest.mark.parametrize("area, tier", [(1023, "small"), (1024, "medium")])
def test_size_limits(area, tier):
    assert gs.size_tier(area) == tier
    assert gs.size_tier(9215) == "medium"
    assert gs.size_tier(9216) == "large"


@pytest.mark.parametrize("seed", range(5))
def test_worn_clothes_are_never_chosen_and_people_never_pasted(seed):
    golden = gs.build(fake_lvis(), seed=seed, quotas=QUOTAS)
    assert "skirt" not in categories(golden)
    by_id = {i["image_id"]: i for i in golden["items"]}
    for item in golden["items"]:
        donor = by_id[item["paste"]["donor_image_id"]]
        assert donor is not item
        assert donor["category"] != "person"


@pytest.mark.parametrize(
    "change",
    [
        {"iscrowd": 1},
        {"segmentation": square(40, 30, 20) + square(80, 30, 20)},
        {"area": 100},
        {"area": 50_000},
        {"bbox": [2, 30, 50, 50]},
        {"bbox": [347, 30, 50, 50]},
    ],
    ids=["crowd", "two parts", "too small", "too big", "left border", "right border"],
)
def test_refused_objects(change):
    lvis = fake_lvis()
    annotation, image = lvis["annotations"][1], lvis["images"][1]
    assert gs.is_candidate(annotation, image)
    assert not gs.is_candidate({**annotation, **change}, image)


def test_licence_without_modification_is_refused():
    lvis = fake_lvis()
    image = {**lvis["images"][1], "license": 3}
    assert not gs.is_candidate(lvis["annotations"][1], image)


def test_covered_share():
    small = {"id": 1, "segmentation": square(40, 30, 20)}
    half = {"id": 2, "segmentation": square(50, 30, 100)}
    assert gs.covered_share(small, [small], 300, 400) == 0
    assert gs.covered_share(small, [small, half], 300, 400) == pytest.approx(0.5)


def test_click_is_inside_a_curved_object():
    # A "U" shape: its centre of mass is in the empty middle.
    mask = np.zeros((60, 60), dtype=np.uint8)
    mask[10:50, 10:50] = 1
    mask[10:40, 20:40] = 0
    (x, y), box = gs.click_and_box(mask)
    assert mask[y, x] == 1
    assert box == [10, 10, 49, 49]


def test_object_is_pasted_on_the_free_area():
    occupied = np.ones((100, 100), dtype=np.uint8)
    occupied[40:62, 50:72] = 0  # the only free place for a 20x20 object
    shape = np.ones((20, 20), dtype=np.uint8)
    (left, top), share = gs.find_position(shape, occupied, np.random.default_rng(0))
    assert share == 0
    assert occupied[top : top + 20, left : left + 20].sum() == 0
    too_big = np.ones((95, 20), dtype=np.uint8)
    assert gs.find_position(too_big, occupied, np.random.default_rng(0)) is None


def test_paste_changes_only_the_mask():
    golden = gs.build(fake_lvis(), seed=1, quotas=QUOTAS)
    by_id = {i["image_id"]: i for i in golden["items"]}
    rng = np.random.default_rng(0)
    for item in golden["items"]:
        donor = by_id[item["paste"]["donor_image_id"]]
        image = rng.integers(0, 100, (300, 400, 3), dtype=np.uint8)
        donor_image = rng.integers(100, 200, (300, 400, 3), dtype=np.uint8)
        before = image.copy()
        mixed, mask = gs.paste_object(item, donor, image, donor_image)
        assert np.array_equal(image, before)
        assert np.array_equal(mixed[mask == 0], image[mask == 0])
        x1, y1, x2, y2 = donor["box"]
        left, top = item["paste"]["position"]
        moved = mixed[top : top + y2 - y1 + 1, left : left + x2 - x1 + 1]
        assert np.array_equal(moved, donor_image[y1 : y2 + 1, x1 : x2 + 1])


def test_load_image_uses_the_cache_and_finds_damaged_files(tmp_path):
    item = {"image_id": 7, "coco_url": "unused", "width": 30, "height": 20}
    path = tmp_path / "000000000007.jpg"
    cv2.imwrite(str(path), np.full((20, 30, 3), (255, 0, 0), dtype=np.uint8))
    image = gs.load_image(item, tmp_path)
    assert image.shape == (20, 30, 3)
    assert image[0, 0, 2] > 200  # blue in BGR is the last channel in RGB
    path.write_bytes(b"broken")
    with pytest.raises(RuntimeError, match="damaged"):
        gs.load_image(item, tmp_path)


def test_lfs_pointer_gives_a_clear_error(tmp_path):
    path = tmp_path / "golden_set.json"
    path.write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(RuntimeError, match="git lfs pull"):
        gs.load_golden_set(path)


def test_the_real_golden_set():
    try:
        items = gs.load_golden_set()["items"]
    except RuntimeError:
        pytest.skip("golden_set.json is a Git LFS pointer here")
    sizes = [item["size"] for item in items]
    assert {size: sizes.count(size) for size in gs.QUOTAS} == gs.QUOTAS
    assert len({item["image_id"] for item in items}) == 50
    assert len({item["category"] for item in items}) == 50
    by_id = {item["image_id"]: item for item in items}
    for item in items:
        donor = by_id[item["paste"]["donor_image_id"]]
        assert donor["category"] not in gs.NEVER_PASTED
        assert item["paste"]["covered_share"] <= gs.MAX_PASTE_COVERED
        for mask, prompt in (
            (gs.object_mask(item), item),
            (gs.pasted_mask(item, donor), item["paste"]),
        ):
            click, box = gs.click_and_box(mask)
            assert (click, box) == (prompt["click"], prompt["box"])
            assert mask[click[1], click[0]] == 1
