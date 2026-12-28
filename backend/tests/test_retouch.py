"""Tests of /api/segment and /api/inpaint with a fake service: no ML package."""

import subprocess
import sys
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from threading import Event, Semaphore

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.api import retouch
from backend.app.main import app
from backend.app.services import images

client = TestClient(app)


class FakeService:
    """Finds a square, paints the hole in blue, remembers what it received."""

    def __init__(self):
        self.found, self.error = True, None

    def segment(self, photo, click=None, box=None):
        if self.error:
            raise self.error
        self.photo, self.click, self.box = photo, click, box
        mask = Image.new("L", photo.size, 0)
        mask.paste(255, (2, 3, 6, 7))
        return (mask if self.found else None), {"waiting": 0.0, "segmentation": 1.0}

    def inpaint(self, photo, mask):
        self.photo, self.mask = photo, mask
        result = photo.copy()
        result.paste((0, 0, 255), mask=mask)
        return result, "telea (fallback)", 12.5


@pytest.fixture
def service():
    fake = FakeService()
    app.dependency_overrides[retouch.get_service] = lambda: fake
    yield fake
    app.dependency_overrides.clear()


def encode(image, image_format="PNG", **options):
    buffer = BytesIO()
    image.save(buffer, format=image_format, **options)
    return buffer.getvalue()


def photo(width=40, height=20, mode="RGB", color="red"):
    return Image.new(mode, (width, height), color)


def square_mask(width=40, height=20):
    mask = Image.new("L", (width, height), 0)
    mask.paste(255, (5, 5, 10, 10))
    return mask


def segment(content=None, kind="image/png", **data):
    content = encode(photo()) if content is None else content
    return client.post(
        "/api/segment", files={"file": ("photo", content, kind)}, data=data
    )


def inpaint(content=None, mask=None, mask_kind="image/png"):
    content = encode(photo()) if content is None else content
    mask = encode(square_mask()) if mask is None else mask
    files = {"file": ("photo", content, "image/png"), "mask": ("m", mask, mask_kind)}
    return client.post("/api/inpaint", files=files)


def check_error(response, status, text):
    assert response.status_code == status
    assert text in response.json()["detail"]


# Normal use


def test_segment_with_a_click(service):
    response = segment(x=39, y=0)
    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"]) == (40, 20)
    assert set(body["timings"]) == {"waiting", "segmentation"}
    mask = Image.open(BytesIO(b64decode(body["mask"])))
    assert (mask.format, mask.mode, mask.size) == ("PNG", "L", (40, 20))
    assert mask.getbbox() == (2, 3, 6, 7)
    assert (service.click, service.box) == ((39, 0), None)


def test_segment_with_a_box(service):
    assert segment(x1=0, y1=0, x2=40, y2=20).status_code == 200
    assert (service.click, service.box) == (None, (0, 0, 40, 20))


def test_inpaint(service):
    response = inpaint()
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-model"] == "telea (fallback)"
    assert response.headers["x-inpainting-ms"] == "12.5"
    result = Image.open(BytesIO(response.content))
    assert result.size == (40, 20)
    assert result.getpixel((5, 5)) == (0, 0, 255)
    assert result.getpixel((4, 5)) == (255, 0, 0)


def test_phone_photo_is_rotated_like_in_the_browser(service):
    exif = Image.Exif()
    exif[0x0112] = 6  # "turn 90 degrees clockwise to display"
    stored = photo(40, 20)
    stored.paste("blue", (0, 0, 20, 20))  # the left becomes the top
    content = encode(stored, "JPEG", exif=exif, quality=95)
    response = segment(content, "image/jpeg", x=10, y=30)
    assert response.status_code == 200
    assert (response.json()["width"], response.json()["height"]) == (20, 40)
    assert service.photo.getpixel((10, 5))[2] > 200
    assert service.photo.getpixel((10, 35))[0] > 200
    # The mask has the displayed size, and so does the result.
    files = {
        "file": ("photo", content, "image/jpeg"),
        "mask": ("mask", encode(square_mask(20, 40)), "image/png"),
    }
    result = client.post("/api/inpaint", files=files)
    image = Image.open(BytesIO(result.content))
    assert image.size == (20, 40) and not image.getexif()


@pytest.mark.parametrize(
    "image, expected",
    [
        (photo(mode="L", color=100), (100, 100, 100)),
        (photo(mode="RGBA", color=(255, 0, 0, 0)), (255, 255, 255)),
        (photo(mode="I;16", color=100 * 256), (100, 100, 100)),
        (photo().convert("P"), (255, 0, 0)),
    ],
)
def test_other_kinds_of_png(service, image, expected):
    assert segment(encode(image), x=1, y=1).status_code == 200
    assert service.photo.mode == "RGB"
    assert service.photo.getpixel((0, 0)) == expected


def test_colour_profile_is_kept(service):
    response = inpaint(encode(photo(), icc_profile=b"a profile"))
    assert Image.open(BytesIO(response.content)).info["icc_profile"] == b"a profile"


def test_mask_from_a_browser_canvas(service):
    """A canvas is RGBA: transparent where nothing was drawn."""
    mask = Image.new("RGBA", (40, 20), (255, 255, 255, 0))
    mask.paste((255, 0, 0, 128), (5, 5, 10, 10))
    assert inpaint(mask=encode(mask)).status_code == 200
    assert service.mask.getbbox() == (5, 5, 10, 10)
    assert service.mask.getcolors() == [(775, 0), (25, 255)]


# Errors


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"x": 1},
        {"x1": 1, "y1": 1, "x2": 5},
        {"x": 1, "y": 1, "x1": 1, "y1": 1, "x2": 5, "y2": 5},
        {"x": 40, "y": 1},
        {"x": -1, "y": 1},
        {"x": "nan", "y": 1},
        {"x": "abc", "y": 1},
        {"x1": 5, "y1": 1, "x2": 5, "y2": 5},
        {"x1": 1, "y1": 1, "x2": 41, "y2": 5},
    ],
)
def test_wrong_coordinates(service, data):
    response = segment(**data)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)


def test_no_object(service):
    service.found = False
    check_error(segment(x=1, y=1), 422, "Aucun objet")


def test_wrong_files(service):
    check_error(segment(b"GIF89a", "image/gif", x=1, y=1), 415, "JPEG ou PNG")
    check_error(segment(b"not an image", x=1, y=1), 400, "illisible")
    noise = Image.effect_noise((200, 200), 90).convert("RGB")
    check_error(segment(encode(noise)[:5000], x=1, y=1), 400, "illisible")
    check_error(client.post("/api/segment", data={"x": 1, "y": 1}), 422, "incomplète")


def test_wrong_masks(service):
    check_error(inpaint(mask_kind="image/jpeg"), 415, "PNG")
    check_error(inpaint(mask=b"no"), 400, "masque")
    check_error(inpaint(mask=encode(square_mask(20, 40))), 422, "même taille")
    check_error(inpaint(mask=encode(Image.new("L", (40, 20)))), 422, "vide")


def test_too_large(service, monkeypatch):
    # A black image of 26 megapixels is a very small file.
    huge = encode(Image.new("1", (6500, 4000)))
    assert len(huge) < 100_000
    decoded = []
    monkeypatch.setattr(images, "_to_rgb", decoded.append)
    check_error(segment(huge, x=1, y=1), 413, "mégapixels")
    assert not decoded
    monkeypatch.setattr(images, "MAX_FILE_BYTES", 50)
    check_error(segment(x=1, y=1), 413, "15 Mo")
    monkeypatch.setattr(retouch, "MAX_BODY_BYTES", 100)
    check_error(segment(x=1, y=1), 413, "15 Mo")


def test_unexpected_error_shows_no_detail(service):
    service.error = RuntimeError("secret path /home/x")
    response = segment(x=1, y=1)
    check_error(response, 500, "Une erreur est survenue")
    assert "secret" not in response.text and "Traceback" not in response.text


# Several users


def test_busy_server(service):
    """One request runs and four wait. The next one is refused, health answers."""
    started, finish = Semaphore(0), Event()

    def slow_segment(photo, click=None, box=None):
        started.release()
        assert finish.wait(20)
        return Image.new("L", photo.size, 255), {}

    service.segment = slow_segment
    with ThreadPoolExecutor(5) as pool:
        try:
            running = [pool.submit(segment, x=1, y=1) for _ in range(5)]
            assert all(started.acquire(timeout=20) for _ in range(5))
            refused = segment(x=1, y=1)
            check_error(refused, 503, "occupé")
            assert "retry-after" in refused.headers
            assert client.get("/api/health").status_code == 200
        finally:
            finish.set()
        assert [r.result().status_code for r in running] == [200] * 5
    # The places are free again, also after errors.
    for _ in range(8):
        assert segment(x=99, y=1).status_code == 422
    assert segment(x=1, y=1).status_code == 200


def test_ml_packages_are_not_imported_at_startup():
    code = (
        "import sys, backend.app.main; "
        "print([m for m in ('numpy', 'cv2', 'torch', 'ml') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"
