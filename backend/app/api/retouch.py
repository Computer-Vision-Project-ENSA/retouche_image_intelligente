"""Routes used by the editor: find an object, then erase it.

Nothing is saved: the browser sends the photo with each request.
The routes are normal `def` functions, so FastAPI runs them in threads and
`/api/health` still answers during a calculation.
"""

import logging
from base64 import b64encode
from contextlib import contextmanager
from threading import BoundedSemaphore

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import Response
from fastapi.routing import APIRoute

from backend.app.services.images import (
    MAX_FILE_BYTES,
    TOO_HEAVY,
    read_mask,
    read_photo,
    to_png,
)

logger = logging.getLogger(__name__)

MAX_WAITING = 4
# One request is calculated, the others wait.
_places = BoundedSemaphore(1 + MAX_WAITING)

# A photo, a mask, and some room for the form fields.
MAX_BODY_BYTES = 2 * MAX_FILE_BYTES + 100_000


class RetouchRoute(APIRoute):
    """Stops a body that is too large, and gives every error in French."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def safe_handler(request: Request):
            received = 0

            async def limited_receive():
                nonlocal received
                message = await request.receive()
                received += len(message.get("body", b""))
                if received > MAX_BODY_BYTES:
                    raise HTTPException(413, TOO_HEAVY)
                return message

            try:
                return await handler(Request(request.scope, limited_receive))
            except HTTPException:
                raise
            except RequestValidationError:
                raise HTTPException(
                    422, "La requête est incomplète ou contient une valeur incorrecte."
                ) from None
            except Exception:
                logger.exception("Error in %s", request.url.path)
                raise HTTPException(
                    500, "Une erreur est survenue. Réessayez dans un instant."
                ) from None

        return safe_handler


router = APIRouter(route_class=RetouchRoute)


def get_service():
    """Import the machine learning code on the first use. Tests replace this."""
    from backend.app.services.retouch import service

    return service


@contextmanager
def _place():
    """Hold a place during the whole request, or refuse it at once."""
    # Taken before the photo is decoded, to also limit the memory used.
    if not _places.acquire(blocking=False):
        raise HTTPException(
            503,
            "Le serveur est occupé. Réessayez dans quelques secondes.",
            headers={"Retry-After": "10"},
        )
    try:
        yield
    finally:
        _places.release()


def _read_prompt(click, box, width, height):
    """Return (click, box): one is None, the other is inside the image."""
    has_click = any(value is not None for value in click)
    has_box = any(value is not None for value in box)
    if has_click == has_box or None in (click if has_click else box):
        raise HTTPException(
            422, "Cliquez sur un objet ou tracez un rectangle, mais pas les deux."
        )
    if has_click:
        x, y = click
        if not (0 <= x < width and 0 <= y < height):
            raise HTTPException(422, "Le clic est en dehors de l'image.")
        return click, None
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise HTTPException(422, "Le rectangle est vide ou dépasse de l'image.")
    return None, box


@router.post("/segment")
def segment(
    file: UploadFile = File(...),
    x: float | None = Form(None),
    y: float | None = Form(None),
    x1: float | None = Form(None),
    y1: float | None = Form(None),
    x2: float | None = Form(None),
    y2: float | None = Form(None),
    service=Depends(get_service),
):
    """Find the object under a click (x, y) or in a box (x1, y1, x2, y2).

    Coordinates are pixels of the original photo, as the browser displays it.
    """
    with _place():
        photo = read_photo(file)
        click, box = _read_prompt((x, y), (x1, y1, x2, y2), *photo.size)
        mask, timings = service.segment(photo, click=click, box=box)
        if mask is None:
            raise HTTPException(
                422, "Aucun objet trouvé ici. Cliquez ailleurs ou tracez un rectangle."
            )
        return {
            "width": photo.width,
            "height": photo.height,
            "mask": b64encode(to_png(mask)).decode("ascii"),
            "timings": timings,
        }


@router.post("/inpaint")
def inpaint(
    file: UploadFile = File(...),
    mask: UploadFile = File(...),
    service=Depends(get_service),
):
    """Fill exactly the white pixels of the mask. Return a PNG at full size."""
    with _place():
        photo = read_photo(file)
        hole = read_mask(mask, photo.size)
        result, model, duration = service.inpaint(photo, hole)
        result.info = photo.info
        return Response(
            to_png(result),
            media_type="image/png",
            headers={
                "Cache-Control": "no-store",
                "X-Model": model,
                "X-Inpainting-Ms": str(duration),
            },
        )
