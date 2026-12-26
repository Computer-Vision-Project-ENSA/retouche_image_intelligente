"""Build and read the golden set: 50 LVIS photos with one chosen object each.

Build it again (same seed = same file), from the repo root:

    python ml/benchmark/build_golden_set.py

Each photo gives two tests:

- Test A, real removal: remove the real object. Nobody knows the true background,
  so only the mask can be measured.
- Test B, known background: paste the object of another golden photo on this one,
  then remove it. The untouched photo is the exact answer.

Limits of test B: a pasted object has no shadow and its edges are sharper than
real ones, so it is easier to segment than a real object.

Photos are downloaded to ~/.cache. The repo only keeps `golden_set.json`.
"""

import argparse
import json
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_SET = Path(__file__).with_name("golden_set.json")
ANNOTATIONS = ROOT / "ml/data/docs/LVIS/lvis_v1_val.json"
SHEETS = ROOT / "results" / "golden_set"
IMAGE_CACHE = Path.home() / ".cache" / "retouche" / "golden_images"

SEED = 42
# Number of photos per object size, with the COCO area limits (32² and 96² pixels).
QUOTAS = {"small": 10, "medium": 20, "large": 20}
MIN_AREA = 200  # smaller objects are a few pixels wide: a user would not click them
MAX_IMAGE_SHARE = 0.30  # with a bigger hole there is not enough background left
MAX_COVERED = 0.20  # share of the object that other annotated objects may cover
BORDER = 5  # pixels: skip objects cut by the image border
# Licences 3 and 6 forbid modified versions, and both tests modify the photo.
FORBIDDEN_LICENSES = {3, 6}
# Real people are never pasted into another photo.
NEVER_PASTED = {"person"}
MAX_PASTE_COVERED = 0.05  # try another object above this share

# LVIS does not annotate every person or car, so `covered_share` misses many worn
# clothes and fixed parts. Nobody removes these alone, so they are never chosen.
WORN = """
anklet apron arctic_(type_of_shoe) armband ballet_skirt bandage bandanna barrette
baseball_cap baseball_glove bathrobe beanie belt belt_buckle beret bib blazer blouse
bolo_tie bonnet boot bow-tie bowler_hat boxing_glove bracelet brassiere breechcloth
bridal_gown broach cap_(headwear) cape cardigan chap choker cincture cloak coat corset
costume coverall cowboy_hat crown cufflink diaper dress dress_hat dress_suit earphone
earring eyepatch fedora flannel fleece flip-flop_(sandal) flipper_(footwear)
football_helmet glove goggles hair_curler hairnet halter_top hat headband headscarf
helmet jacket jean jersey jewel jewelry jumpsuit kilt kimono knee_pad lab_coat lanyard
legging_(clothing) life_jacket mask mitten neckerchief necklace necktie nightshirt
overalls_(clothing) pajamas parka polo_shirt poncho raincoat ring robe roller_skate
sandal_(type_of_shoe) scarf shawl shirt shoe short_pants shower_cap ski_boot ski_parka
skirt skullcap sling_(bandage) slipper_(footwear) sock sombrero spectacles sportswear
suit_(clothing) sunglasses sunhat suspenders sweat_pants sweatband sweater sweatshirt
swimsuit tank_top_(clothing) tassel tiara tights_(clothing) trousers turban tux
underdrawers underwear veil vest watch wedding_ring wet_suit wig wooden_leg wristband
wristlet
""".split()
FIXED_PARTS = """
antenna blinder_(for_horses) blinker bottle_cap brake_light button camera_lens clasp
control cornice crossbar dog_collar doorknob drawer fireplace flap fume_hood handle
headboard headlight headstall_(for_horses) hinge kitchen_sink knob lampshade
latch license_plate mast motor noseband_(for_animals) propeller rearview_mirror
reflector saddle_(on_an_animal) saddle_blanket sail sink steering_wheel stirrup strap
taillight vent wagon_wheel water_faucet wheel windshield_wiper
""".split()
NEVER_CHOSEN = {*WORN, *FIXED_PARTS}


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


def size_tier(area):
    """COCO sizes: small < 32², medium < 96², large from 96²."""
    if area < 32**2:
        return "small"
    return "medium" if area < 96**2 else "large"


def polygons_to_mask(polygons, height, width):
    """Draw LVIS polygons as a uint8 mask (1 = object)."""
    parts = coco_mask.frPyObjects(polygons, height, width)
    return coco_mask.decode(coco_mask.merge(parts))


def click_and_box(mask):
    """Simulate the user: a click inside the object and a tight box around it.

    The click is the point farthest from the object edges. The centre of mass can
    fall outside a curved object (a banana), this point cannot.
    """
    # The zero frame makes the image border count as an edge.
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(distance.argmax()), mask.shape)
    ys, xs = np.where(mask > 0)
    box = [int(v) for v in (xs.min(), ys.min(), xs.max(), ys.max())]
    return [int(x), int(y)], box


# --------------------------------------------------------------------------
# Reading the golden set (used by the benchmark)
# --------------------------------------------------------------------------


def load_golden_set(path=GOLDEN_SET):
    text = Path(path).read_text(encoding="utf-8")
    if text.startswith("version https://git-lfs"):
        raise RuntimeError(f"{path} is not downloaded. Run: git lfs pull")
    return json.loads(text)


def load_image(item, cache=IMAGE_CACHE):
    """Return the photo as RGB uint8, downloading it only the first time."""
    path = Path(cache) / f"{item['image_id']:012d}.jpg"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(item["coco_url"], timeout=30) as response:
            data = response.read()
        # Write then rename: a stopped download never leaves a broken photo.
        partial = path.with_suffix(".part")
        partial.write_bytes(data)
        partial.replace(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (item["height"], item["width"]):
        raise RuntimeError(f"{path} is damaged. Delete it and try again.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def object_mask(item):
    """Test A: the true mask of the chosen object."""
    return polygons_to_mask(item["segmentation"], item["height"], item["width"])


def pasted_mask(item, donor):
    """Test B: the true mask of the donor object, at its place on this photo."""
    x1, y1, x2, y2 = donor["box"]
    left, top = item["paste"]["position"]
    shape = object_mask(donor)[y1 : y2 + 1, x1 : x2 + 1]
    mask = np.zeros((item["height"], item["width"]), dtype=np.uint8)
    mask[top : top + shape.shape[0], left : left + shape.shape[1]] = shape
    return mask


def paste_object(item, donor, image, donor_image):
    """Test B: return (photo with the pasted object, its true mask).

    `image` is not modified: it is the exact answer that the pipeline must find.
    """
    mask = pasted_mask(item, donor)
    result = image.copy()
    # Both selections read pixels row by row, so they are in the same order.
    result[mask == 1] = donor_image[object_mask(donor) == 1]
    return result, mask


# --------------------------------------------------------------------------
# Building the golden set
# --------------------------------------------------------------------------


def is_candidate(annotation, image):
    """Quick checks, without drawing any mask."""
    x, y, w, h = annotation["bbox"]
    width, height = image["width"], image["height"]
    return (
        not annotation.get("iscrowd", 0)
        # Several polygons mean that something hides a part of the object.
        and len(annotation["segmentation"]) == 1
        and MIN_AREA <= annotation["area"] <= MAX_IMAGE_SHARE * width * height
        and image["license"] not in FORBIDDEN_LICENSES
        and min(x, y, width - x - w, height - y - h) >= BORDER
    )


def covered_share(annotation, neighbours, height, width):
    """Largest share of the object that another annotated object covers.

    A high value means a part of something bigger, like a shirt on a person.
    """
    mask = polygons_to_mask(annotation["segmentation"], height, width)
    shares = [
        (mask & polygons_to_mask(other["segmentation"], height, width)).sum()
        for other in neighbours
        if other["id"] != annotation["id"]
    ]
    return max(shares, default=0) / max(1, mask.sum())


def choose_objects(lvis, rng, quotas):
    """Pick random objects: every photo and every category is used once."""
    images = {image["id"]: image for image in lvis["images"]}
    names = {category["id"]: category["name"] for category in lvis["categories"]}
    by_image = defaultdict(list)
    for annotation in lvis["annotations"]:
        by_image[annotation["image_id"]].append(annotation)
    candidates = [
        annotation
        for annotation in lvis["annotations"]
        if names[annotation["category_id"]] not in NEVER_CHOSEN
        and is_candidate(annotation, images[annotation["image_id"]])
    ]

    left = dict(quotas)
    used_images, used_categories, items = set(), set(), []
    for index in rng.permutation(len(candidates)):
        if not any(left.values()):
            break
        annotation = candidates[index]
        image = images[annotation["image_id"]]
        tier = size_tier(annotation["area"])
        height, width = image["height"], image["width"]
        if (
            left[tier] == 0
            or image["id"] in used_images
            or annotation["category_id"] in used_categories
            or covered_share(annotation, by_image[image["id"]], height, width)
            > MAX_COVERED
        ):
            continue
        mask = polygons_to_mask(annotation["segmentation"], height, width)
        click, box = click_and_box(mask)
        left[tier] -= 1
        used_images.add(image["id"])
        used_categories.add(annotation["category_id"])
        items.append(
            {
                "image_id": image["id"],
                "coco_url": image["coco_url"],
                "flickr_url": image["flickr_url"],
                "license": image["license"],
                "width": width,
                "height": height,
                "annotation_id": annotation["id"],
                "category": names[annotation["category_id"]],
                "size": tier,
                "area": annotation["area"],
                "segmentation": annotation["segmentation"],
                "click": click,
                "box": box,
            }
        )
    if any(left.values()):
        raise RuntimeError(f"Not enough objects, still missing: {left}")
    order = list(quotas)
    return sorted(
        items, key=lambda i: (order.index(i["size"]), i["image_id"])
    ), by_image


def find_position(shape, occupied, rng):
    """Find where the object covers the fewest annotated pixels.

    Return ((left, top), covered share), or None if the object does not fit.
    """
    h, w = shape.shape
    inner = occupied[BORDER : -BORDER or None, BORDER : -BORDER or None]
    if h > inner.shape[0] or w > inner.shape[1]:
        return None
    # covered[y, x] = annotated pixels hidden by the object placed at (x, y).
    covered = cv2.matchTemplate(
        inner.astype(np.float32), shape.astype(np.float32), cv2.TM_CCORR
    )
    # The result has small rounding errors, hence the half pixel.
    ys, xs = np.where(covered <= covered.min() + 0.5)
    pick = rng.integers(len(ys))
    share = max(0.0, float(covered[ys[pick], xs[pick]])) / int(shape.sum())
    return (int(xs[pick]) + BORDER, int(ys[pick]) + BORDER), round(share, 4)


def add_pastes(items, by_image, rng):
    """Give every photo an object from another one, using each about once."""
    uses = Counter()
    for item in items:
        occupied = np.zeros((item["height"], item["width"]), dtype=np.uint8)
        for annotation in by_image[item["image_id"]]:
            occupied |= polygons_to_mask(
                annotation["segmentation"], item["height"], item["width"]
            )
        donors = [
            d for d in items if d is not item and d["category"] not in NEVER_PASTED
        ]
        rng.shuffle(donors)
        donors.sort(key=lambda d: uses[d["image_id"]])  # least used first
        best = None
        for donor in donors:
            x1, y1, x2, y2 = donor["box"]
            shape = object_mask(donor)[y1 : y2 + 1, x1 : x2 + 1]
            found = find_position(shape, occupied, rng)
            if found and (best is None or found[1] < best[2]):
                best = (donor, *found)
            if best and best[2] <= MAX_PASTE_COVERED:
                break
        if best is None:
            raise RuntimeError(f"No object fits on photo {item['image_id']}.")
        donor, position, share = best
        uses[donor["image_id"]] += 1
        item["paste"] = {
            "donor_image_id": donor["image_id"],
            "position": list(position),
            "covered_share": share,
        }
        click, box = click_and_box(pasted_mask(item, donor))
        item["paste"].update(click=click, box=box)


def build(lvis, seed=SEED, quotas=QUOTAS):
    rng = np.random.default_rng(seed)
    items, by_image = choose_objects(lvis, rng, quotas)
    add_pastes(items, by_image, rng)
    return {"source": "LVIS v1 val", "seed": seed, "items": items}


# --------------------------------------------------------------------------
# Contact sheets
# --------------------------------------------------------------------------


def draw_tile(image, mask, click, box, label, size=320):
    """Small preview: object outline (pink), box (yellow), click (red)."""
    scale = size / max(image.shape[:2])
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    tile = np.full((size + 24, size, 3), 255, dtype=np.uint8)
    h, w = small.shape[:2]
    small_mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    outlines, _ = cv2.findContours(
        small_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(small, outlines, -1, (255, 0, 255), 1)
    x1, y1, x2, y2 = (round(v * scale) for v in box)
    cv2.rectangle(small, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (255, 255, 0), 1)
    cv2.circle(small, tuple(round(v * scale) for v in click), 3, (255, 0, 0), -1)
    tile[24 : 24 + h, :w] = small
    cv2.putText(tile, label, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return tile


def save_sheet(tiles, path, columns=10):
    blank = np.full_like(tiles[0], 255)
    tiles = tiles + [blank] * (-len(tiles) % columns)
    rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    print("Saved", path)


def save_contact_sheets(golden, folder=SHEETS):
    items = golden["items"]
    with ThreadPoolExecutor(8) as pool:
        images = dict(zip([i["image_id"] for i in items], pool.map(load_image, items)))
    by_id = {item["image_id"]: item for item in items}
    real, pasted = [], []
    for item in items:
        image, paste = images[item["image_id"]], item["paste"]
        label = f"{item['image_id']} {item['size']} {item['category']}"
        real.append(
            draw_tile(image, object_mask(item), item["click"], item["box"], label)
        )
        donor = by_id[paste["donor_image_id"]]
        mixed, mask = paste_object(item, donor, image, images[donor["image_id"]])
        label = f"{item['image_id']} + {donor['category']}"
        pasted.append(draw_tile(mixed, mask, paste["click"], paste["box"], label))
    save_sheet(real, folder / "test_a_real_objects.jpg")
    save_sheet(pasted, folder / "test_b_pasted_objects.jpg")


def main():
    parser = argparse.ArgumentParser(description="Build the 50-photo golden set.")
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--sheets-only", action="store_true", help="keep golden_set.json, only draw it"
    )
    args = parser.parse_args()
    if not args.sheets_only:
        with open(args.annotations, encoding="utf-8") as file:
            if file.read(20).startswith("version https"):
                parser.error(
                    f"{args.annotations} is a Git LFS pointer. Run: "
                    'git lfs pull --include="ml/data/docs/LVIS/lvis_v1_val.json"'
                )
            file.seek(0)
            golden = build(json.load(file), args.seed)
        GOLDEN_SET.write_text(json.dumps(golden, indent=1) + "\n", encoding="utf-8")
        print("Saved", GOLDEN_SET)
    save_contact_sheets(load_golden_set())


if __name__ == "__main__":
    main()
