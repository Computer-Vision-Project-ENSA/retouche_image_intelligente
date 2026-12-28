"""Read the photos and masks sent by the browser. Uses only Pillow.

Every problem becomes an HTTPException with a message in French for the user.
"""

from io import BytesIO

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps

MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 25_000_000
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG"}

TOO_HEAVY = "L'image est trop lourde : 15 Mo au maximum."
TOO_MANY_PIXELS = "L'image est trop grande : 25 mégapixels au maximum."


def _open(upload: UploadFile, types, wrong_type, bad_image):
    """Read only the header of the file, and check the limits."""
    if upload.content_type not in types:
        raise HTTPException(415, wrong_type)
    if upload.size is not None and upload.size > MAX_FILE_BYTES:
        raise HTTPException(413, TOO_HEAVY)
    content = upload.file.read()
    try:
        image = Image.open(BytesIO(content), formats=[FORMATS[t] for t in types])
    except Image.DecompressionBombError:
        raise HTTPException(413, TOO_MANY_PIXELS) from None
    except (OSError, SyntaxError, ValueError):
        raise HTTPException(400, bad_image) from None
    # The pixels are not decoded yet, so a huge image has cost nothing so far.
    if image.width * image.height > MAX_PIXELS:
        raise HTTPException(413, TOO_MANY_PIXELS)
    return image


def _to_rgb(image):
    """Convert to RGB. Transparent areas become white."""
    if image.mode.startswith("I"):  # 16-bit grey: keep the 8 strongest bits
        image = image.convert("I").point(lambda value: value * (1 / 256)).convert("L")
    if image.has_transparency_data:
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        return Image.alpha_composite(white, image).convert("RGB")
    return image.convert("RGB")


def read_photo(upload: UploadFile):
    """Return the photo in RGB, turned the way a browser displays it.

    `info` keeps the colour profile only: without it, the colours of many phone
    photos would change in the result.
    """
    bad_image = "Cette image est illisible ou abîmée."
    image = _open(
        upload,
        ("image/jpeg", "image/png"),
        "Format non accepté : choisissez une image JPEG ou PNG.",
        bad_image,
    )
    try:
        image.load()
        profile = image.info.get("icc_profile") if "RGB" in image.mode else None
        # Phones store the photo unrotated, with a note that says how to turn it.
        photo = _to_rgb(ImageOps.exif_transpose(image))
    except (OSError, SyntaxError, ValueError):
        raise HTTPException(400, bad_image) from None
    photo.info = {"icc_profile": profile} if profile else {}
    return photo


def read_mask(upload: UploadFile, size):
    """Return the mask in grey levels: 255 = pixel to fill, 0 = pixel to keep.

    Black and transparent pixels are kept, all the others are filled.
    """
    bad_mask = "Le masque est illisible."
    image = _open(
        upload, ("image/png",), "Le masque doit être au format PNG.", bad_mask
    )
    if image.size != size:
        raise HTTPException(422, "Le masque n'a pas la même taille que l'image.")
    try:
        rgba = image.convert("RGBA")
    except (OSError, SyntaxError, ValueError):
        raise HTTPException(400, bad_mask) from None
    black = Image.new("RGBA", size, "black")
    grey = Image.alpha_composite(black, rgba).convert("L")
    mask = grey.point(lambda value: 255 if value else 0)
    if mask.getbbox() is None:
        raise HTTPException(422, "Le masque est vide : il n'y a rien à effacer.")
    return mask


def to_png(image):
    # Level 1 is much faster than the default, for a slightly larger file.
    buffer = BytesIO()
    image.save(
        buffer,
        format="PNG",
        compress_level=1,
        icc_profile=image.info.get("icc_profile"),
    )
    return buffer.getvalue()
