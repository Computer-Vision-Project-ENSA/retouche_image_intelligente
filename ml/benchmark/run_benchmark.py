"""Run the pipelines on the golden set and write the results.

    python ml/benchmark/run_benchmark.py --limit 3      # quick check
    python ml/benchmark/run_benchmark.py                # everything this machine can do
    python ml/benchmark/run_benchmark.py --report-only  # rebuild tables and pictures

Every photo is used 4 times per method: test A and test B (see
build_golden_set.py), each one with a box and with a click.

A stopped run continues where it was: start the same command again. To measure
something again, delete its lines in evaluation_per_image.csv.

Files written in results/:
    evaluation_per_image.csv   one line per method, photo, test and prompt
    evaluation_summary.csv     averages, for all photos and for each object size
    gallery/                   input, mask and result of each method
    ratings/ and ratings_template.csv   pictures to score without knowing the method

Results of another machine: put its evaluation_per_image_<name>.csv in results/ and
its pictures in results/outputs/, then use --report-only. Only compare speeds that
have the same value in the `hardware` column.

Where the scores are measured:
    iou, dice, boundary_f1       mask of the segmenter, before dilation
    ghost, collateral            dilated mask: what is really left or erased
    psnr_hole, ssim, lpips       test B only, on the true object grown by 5 px. This
                                 area is the same for every method.
    psnr_full                    test B only, on the whole photo. It also shows the
                                 damage done far from the object.
"""

import argparse
import gc
import hashlib
import platform
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

if __name__ == "__main__":  # started as a script: make `ml` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.benchmark import build_golden_set as golden
from ml.common import evaluation as ev
from ml.common.pipeline import ObjectRemovalPipeline, dilate, resolve_device
from ml.retouching.inference.inpainters import INPAINTERS
from ml.segmentation.inference.segmenters import SEGMENTERS

# name: (segmenter, inpainter). "do_nothing" returns the photo unchanged: a method
# that is not clearly better than it is useless.
METHODS = {
    "do_nothing": None,
    "mobilesam_telea": ("mobilesam", "telea"),
    "mobilesam_lama": ("mobilesam", "lama"),
    "mobilesam_sd": ("mobilesam", "sd"),
    "sam2_telea": ("sam2", "telea"),
    "sam2_lama": ("sam2", "lama"),
    "sam2_sd": ("sam2", "sd"),
}
NEEDS_GPU = {"mobilesam_sd", "sam2_sd"}
PROMPTS = ("box", "click")
REGION_PX = 5  # same dilation as the pipeline

KEY = ["method", "image_id", "test", "prompt", "hardware"]
MASK_SCORES = ["iou", "dice", "boundary_f1", "ghost", "collateral"]
IMAGE_SCORES = ["psnr_hole", "ssim", "lpips", "psnr_full"]
TIMES = ["segmentation_ms", "inpainting_ms", "total_ms"]
MEMORY = ["extra_vram_mb", "peak_vram_mb"]
COLUMNS = [*KEY, "size", "category", "error"]
COLUMNS += [*MASK_SCORES, *IMAGE_SCORES, *TIMES, *MEMORY]


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------


def hardware_name(device):
    """Name of the chip that does the work, to separate the speeds."""
    if device.startswith("cuda"):
        import torch

        return torch.cuda.get_device_name(0)
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def build_pipeline(method, device):
    segmenter, inpainter = METHODS[method]
    # No fallback: a LaMa line must never hold a Telea result.
    return ObjectRemovalPipeline(
        segmenter=SEGMENTERS[segmenter](device=device),
        inpainter=INPAINTERS[inpainter](device=device),
        fallback=None,
        device=device,
    )


def mask_scores(result, truth):
    return {
        "iou": ev.iou(result.object_mask, truth),
        "dice": ev.dice(result.object_mask, truth),
        "boundary_f1": ev.boundary_f1(result.object_mask, truth),
        "ghost": ev.ghost_ratio(result.mask, truth),
        "collateral": ev.collateral_ratio(result.mask, truth),
    }


def image_scores(expected, output, true_mask, lpips):
    hole = dilate(true_mask, REGION_PX)
    crop = ev.crop_slices(hole, 0, expected.shape)
    return {
        "psnr_hole": ev.psnr_hole(expected, output, hole),
        "ssim": ev.ssim_crop(expected[crop], output[crop]),
        "lpips": lpips(expected[crop], output[crop]),
        "psnr_full": ev.psnr_hole(expected, output, np.ones(hole.shape)),
    }


def run_pipeline(pipeline, image, prompt, item_prompt):
    """Call the pipeline once. Return its result, the times and the memory."""
    # Without this, the second prompt on a photo would look much faster.
    pipeline.settings["segmenter"].forget_image()
    if prompt == "box":
        x1, y1, x2, y2 = item_prompt["box"]
        arguments = {"options": {"box": [x1, y1, x2 + 1, y2 + 1]}}
    else:
        arguments = {"click_coords": tuple(item_prompt["click"])}
    result, _, extra_vram = ev.timed(pipeline.process, image, **arguments)
    measures = {name: result.timings[name[:-3]] for name in TIMES}
    if pipeline.settings["device"].startswith("cuda"):
        import torch

        measures["extra_vram_mb"] = extra_vram
        # Includes the weights: this is what the graphics card must hold.
        measures["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return result, measures


def output_path(folder, method, test, prompt, image_id, suffix=".jpg"):
    return folder / "outputs" / method / f"{test}_{prompt}_{image_id}{suffix}"


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    options = [cv2.IMWRITE_JPEG_QUALITY, 95] if path.suffix == ".jpg" else []
    if not cv2.imwrite(str(path), image, options):
        raise OSError(f"Cannot write {path}")


def read_rgb(path):
    image = cv2.imread(str(path)) if path.exists() else None
    return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def test_case(items, item, test):
    """Return (photo to edit, true mask, prompts, expected photo or None)."""
    image = golden.load_image(item)
    if test == "A":
        return image, golden.object_mask(item), item, None
    donor = items[item["paste"]["donor_image_id"]]
    mixed, mask = golden.paste_object(item, donor, image, golden.load_image(donor))
    return mixed, mask, item["paste"], image


test_case.__test__ = False  # its name looks like a test to pytest


def run_method(method, items, by_id, device, folder, lpips, done):
    """Measure one method. Lines are written one by one, so nothing is lost."""
    hardware = hardware_name(device)
    tests = [("B", "none")]
    if METHODS[method]:
        tests = [(test, prompt) for test in "AB" for prompt in PROMPTS]
    todo = [
        (item, test, prompt)
        for item in items
        for test, prompt in tests
        if (method, item["image_id"], test, prompt, hardware) not in done
    ]
    print(f"{method}: {len(todo)} to run on {hardware}", flush=True)
    if not todo:
        return
    pipeline = None
    if METHODS[method]:
        pipeline = build_pipeline(method, device)
        # A model that cannot load stops this method here.
        pipeline.settings["segmenter"].load()
        pipeline.settings["inpainter"].load()
        # Warm-up: the first call is always slower, so it is not measured.
        image, _, prompts, _ = test_case(by_id, todo[0][0], "A")
        try:
            run_pipeline(pipeline, image, "box", prompts)
        except Exception as error:
            print(f"  warm-up failed: {type(error).__name__}: {error}", flush=True)

    csv_path = folder / "evaluation_per_image.csv"
    for number, (item, test, prompt) in enumerate(todo, start=1):
        image, truth, prompts, expected = test_case(by_id, item, test)
        row = dict.fromkeys(COLUMNS)
        row.update(method=method, image_id=item["image_id"], test=test, prompt=prompt)
        row.update(hardware=hardware)
        shown = item
        if test == "B":
            shown = by_id[item["paste"]["donor_image_id"]]
        row.update(size=shown["size"], category=shown["category"])
        try:
            output = image
            if pipeline:
                result, measures = run_pipeline(pipeline, image, prompt, prompts)
                output = result.image
                row.update(measures, **mask_scores(result, truth))
                place = (folder, method, test, prompt, item["image_id"])
                save_image(output_path(*place), output)
                save_image(output_path(*place, ".png"), result.mask * 255)
            if expected is not None:
                row.update(image_scores(expected, output, truth, lpips))
        except Exception as error:
            # Keep only the error: half a line of scores would be misleading.
            message = " ".join(f"{type(error).__name__}: {error}".split())
            row.update(dict.fromkeys(MASK_SCORES + IMAGE_SCORES + TIMES + MEMORY))
            row["error"] = message[:300]
            print(f"  {item['image_id']} {test} {prompt}: {message}", flush=True)
        new_file = not csv_path.exists()
        pd.DataFrame([row], columns=COLUMNS).to_csv(
            csv_path, mode="a", header=new_file, index=False
        )
        if number % 20 == 0 or number == len(todo):
            print(f"  {number}/{len(todo)}", flush=True)


def free_memory():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------


def read_results(folder):
    """Read the results of every machine."""
    paths = sorted(folder.glob("evaluation_per_image*.csv"))
    if not paths:
        raise SystemExit(f"No result in {folder} yet.")
    rows = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    return rows.drop_duplicates(KEY, keep="last")


def summarise(rows):
    """Average each group. Failed images are counted, not averaged.

    Speeds are medians: one slow call (another program running) must not change them.
    A method without any line is kept, marked "not run", with empty cells.
    """
    everything = pd.concat([rows.assign(size="all"), rows], ignore_index=True)
    ok = everything["error"].isna()
    keys = ["test", "prompt", "size", "method", "hardware"]
    groups = everything.groupby(keys)
    table = groups.agg(images=("image_id", "nunique"), failed=("error", "count")).join(
        everything[ok].groupby(keys)[MASK_SCORES + IMAGE_SCORES].mean()
    )
    table = table.join(everything[ok].groupby(keys)[TIMES].median())
    table = table.join(everything[ok].groupby(keys)[MEMORY].max()).reset_index()
    table.insert(0, "status", "measured")
    missing = [m for m in METHODS if m not in set(rows["method"])]
    if missing:
        absent = pd.DataFrame({"status": "not run", "method": missing})
        table = pd.concat([table, absent], ignore_index=True)
    return table.round(4)


def panel(image, title, size=360):
    """One picture of the gallery, with its title. None gives an empty panel."""
    tile = np.full((size + 26, size, 3), 255, dtype=np.uint8)
    if image is None:
        title += ": no result"
    else:
        scale = size / max(image.shape[:2])
        small = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )[:size, :size]
        tile[26 : 26 + small.shape[0], : small.shape[1]] = small
    cv2.putText(tile, title, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return tile


def draw_prompt(image, prompt, prompts):
    image = image.copy()
    if prompt == "box":
        x1, y1, x2, y2 = prompts["box"]
        cv2.rectangle(image, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (255, 255, 0), 2)
    else:
        cv2.circle(image, tuple(prompts["click"]), 6, (255, 255, 255), -1)
        cv2.circle(image, tuple(prompts["click"]), 4, (255, 0, 0), -1)
    return image


def save_gallery(folder, items, by_id, methods):
    for item in items:
        for test in "AB":
            image, _, prompts, expected = test_case(by_id, item, test)
            for prompt in PROMPTS:
                place = (test, prompt, item["image_id"])
                panels = [panel(draw_prompt(image, prompt, prompts), "input")]
                for segmenter in dict.fromkeys(METHODS[m][0] for m in methods):
                    masks = [
                        output_path(folder, m, *place, ".png")
                        for m in methods
                        if METHODS[m][0] == segmenter
                    ]
                    path = next((p for p in masks if p.exists()), None)
                    overlay = None
                    if path:
                        overlay = image.copy()
                        overlay[cv2.imread(str(path), 0) > 127] = (255, 0, 255)
                    panels.append(panel(overlay, f"mask {segmenter}"))
                for method in methods:
                    output = read_rgb(output_path(folder, method, *place))
                    panels.append(panel(output, method))
                if expected is not None:
                    panels.append(panel(expected, "exact answer"))
                name = f"{test}_{prompt}_{item['image_id']}.jpg"
                save_image(folder / "gallery" / name, np.hstack(panels))


def rating_id(image_id, method):
    """Code that hides the method. Adding a method does not change the others."""
    text = f"{golden.SEED}/{image_id}/{method}"
    return hashlib.sha256(text.encode()).hexdigest()[:10]


def save_rating_files(folder, items, methods):
    """Prepare the human scoring of test A with a box, in a shuffled order."""
    rows = []
    for item in items:
        before = draw_prompt(golden.load_image(item), "box", item)
        for method in methods:
            path = output_path(folder, method, "A", "box", item["image_id"])
            after = read_rgb(path)
            if after is None:
                continue
            code = rating_id(item["image_id"], method)
            pair = np.hstack([panel(before, "before", 640), panel(after, "after", 640)])
            save_image(folder / "ratings" / f"{code}.jpg", pair)
            rows.append((code, f"ratings/{code}.jpg", "", method, item["image_id"]))
    columns = ["rating_id", "picture", "rating", "method", "image_id"]
    # The codes are random-looking, so sorting by code shuffles the methods.
    table = pd.DataFrame(rows, columns=columns).sort_values("rating_id")
    table[columns[:3]].to_csv(folder / "ratings_template.csv", index=False)
    key = table[["rating_id", "method", "image_id"]]
    key.to_csv(folder / "ratings_key.csv", index=False)


def score_ratings(folder):
    """Use ratings.csv (a filled copy of the template), if it exists."""
    path = folder / "ratings.csv"
    if not path.exists():
        return None
    key = pd.read_csv(folder / "ratings_key.csv", dtype={"rating_id": str})
    ratings = pd.read_csv(path, dtype={"rating_id": str})
    joined = ratings.merge(key, on="rating_id", how="left", validate="one_to_one")
    joined.to_csv(folder / "ratings_with_methods.csv", index=False)
    summary = ev.mos_summary(folder / "ratings_with_methods.csv")
    summary.to_csv(folder / "ratings_summary.csv")
    return summary


def write_reports(folder, items, by_id):
    rows = read_results(folder)
    table = summarise(rows)
    table.to_csv(folder / "evaluation_summary.csv", index=False)
    methods = [m for m in METHODS if METHODS[m] and m in set(rows["method"])]
    seen = set(rows["image_id"])
    shown = [item for item in items if item["image_id"] in seen]
    save_gallery(folder, shown, by_id, methods)
    save_rating_files(folder, shown, methods)
    columns = ["test", "prompt", "method", "images", "failed", "iou", "ghost"]
    columns += ["lpips", "psnr_hole", "ssim", "total_ms", "hardware"]
    print(table[table["size"] == "all"][columns].round(3).to_string(index=False))
    for method in table.loc[table["status"] == "not run", "method"]:
        print(f"{method}: not run")
    scores = score_ratings(folder)
    if scores is not None:
        print(scores)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def pick(items, limit):
    """First `limit` photos, taken regularly so that every size is present."""
    if not limit or limit >= len(items):
        return items
    return [items[i * len(items) // limit] for i in range(limit)]


def choose_methods(names, device):
    """Methods to run. By default, everything that this device can run."""
    if names is None:
        names = [m for m in METHODS if device != "cpu" or m not in NEEDS_GPU]
        for method in [m for m in METHODS if m not in names]:
            print(f"{method}: skipped, it needs a GPU (see kaggle_sd.ipynb)")
    unknown = [m for m in names if m not in METHODS]
    if unknown:
        raise SystemExit(f"Unknown method(s) {unknown}, use {list(METHODS)}.")
    if device == "cpu" and NEEDS_GPU & set(names):
        raise SystemExit(f"{sorted(NEEDS_GPU & set(names))} needs a GPU.")
    return names


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Benchmark on the golden set.")
    parser.add_argument("--methods", help="comma-separated names, default: all")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--limit", type=int, help="number of photos")
    parser.add_argument("--output", type=Path, default=golden.ROOT / "results")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(arguments)

    all_items = golden.load_golden_set()["items"]
    by_id = {item["image_id"]: item for item in all_items}
    failed = []
    if not args.report_only:
        device = resolve_device(args.device)
        methods = choose_methods(args.methods and args.methods.split(","), device)
        items = pick(all_items, args.limit)
        args.output.mkdir(parents=True, exist_ok=True)
        for item in items:  # download everything first, donors included
            golden.load_image(item)
            golden.load_image(by_id[item["paste"]["donor_image_id"]])
        lpips = ev.LPIPSMetric(device=device)
        blank = np.zeros((64, 64, 3), dtype=np.uint8)
        if np.isnan(lpips(blank, blank)):
            raise SystemExit("LPIPS does not work here, see the warning above.")
        done = set()
        if (args.output / "evaluation_per_image.csv").exists():
            old = pd.read_csv(args.output / "evaluation_per_image.csv")
            done = set(old[KEY].itertuples(index=False, name=None))
        for method in methods:
            try:
                run_method(method, items, by_id, device, args.output, lpips, done)
            except Exception as error:
                # The model itself does not work: go on with the other methods.
                failed.append(method)
                print(f"{method} stopped: {type(error).__name__}: {error}", flush=True)
            free_memory()
    write_reports(args.output, all_items, by_id)
    if failed:
        raise SystemExit(f"These methods did not run completely: {failed}")


if __name__ == "__main__":
    main()
