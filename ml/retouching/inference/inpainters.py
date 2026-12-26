"""Inpainting models: fill the hole left by the removed object.

The model code follows `ml/retouching/evaluation/4-inpainting-benchmark.ipynb`.
Creating an inpainter is cheap. The heavy libraries and the weights are loaded by
`load()`, which is called automatically on the first use.
"""

from pathlib import Path

import cv2
import numpy as np


class Inpainter:
    """Common contract: RGB uint8 image + mask (above 0 = pixels to rebuild)."""

    name = "base"

    def __init__(self, device: str = "cpu", seed: int = 42):
        self.device, self.seed = device, seed
        self.model = None

    def _build_model(self):
        raise NotImplementedError

    def _run(self, image, mask):
        """Return a full RGB uint8 image. `mask` holds only 0 and 1."""
        raise NotImplementedError

    def load(self):
        if self.model is None:
            self.model = self._build_model()

    def __call__(self, image, mask):
        mask = (np.asarray(mask) > 0).astype(np.uint8)
        if mask.shape != image.shape[:2]:
            raise ValueError(f"Mask {mask.shape} does not fit image {image.shape[:2]}.")
        if not mask.any():
            return image.copy()
        self.load()
        generated = self._run(image, mask)
        if generated.shape != image.shape:
            raise ValueError(f"{self.name} returned {generated.shape}.")
        # Models may change the whole image. Keep their pixels only in the hole.
        result = image.copy()
        result[mask == 1] = generated[mask == 1]
        return result


class TeleaInpainter(Inpainter):
    """Classic OpenCV method: no weights, no GPU, but blurry on large holes."""

    name = "telea"
    RADIUS = 3

    def load(self):
        pass  # nothing to load

    def _run(self, image, mask):
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        filled = cv2.inpaint(bgr, mask * 255, self.RADIUS, cv2.INPAINT_TELEA)
        return cv2.cvtColor(filled, cv2.COLOR_BGR2RGB)


class LaMaInpainter(Inpainter):
    """LaMa (big-lama, TorchScript): the best result measured by the team."""

    name = "lama"
    URL = (
        "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/"
        "v0.1.0/big-lama.pt"
    )
    SHA256_START = "7ba7aa7ac37a4d41"

    def _build_model(self):
        import torch

        path = Path(torch.hub.get_dir()) / "checkpoints" / "big-lama.pt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(
                self.URL, str(path), hash_prefix=self.SHA256_START
            )
        return torch.jit.load(str(path), map_location=self.device).eval()

    def _run(self, image, mask):
        import torch
        from torch.nn.functional import pad

        h, w = mask.shape
        image_t = torch.from_numpy(image).permute(2, 0, 1).float().div(255)[None]
        mask_t = torch.from_numpy(mask).float()[None, None]
        # The network needs sides that are multiples of 8. The added pixels repeat
        # the image border and are not part of the hole.
        extra = (0, -w % 8, 0, -h % 8)
        image_t = pad(image_t, extra, mode="replicate")
        mask_t = pad(mask_t, extra)
        with torch.inference_mode():
            out = self.model(image_t.to(self.device), mask_t.to(self.device))
        out = out[0, :, :h, :w].permute(1, 2, 0).clamp(0, 1)
        return out.mul(255).byte().cpu().numpy()


class StableDiffusionInpainter(Inpainter):
    """Stable Diffusion 1.5 inpainting. Needs a GPU and ml/requirements-gpu.txt."""

    name = "sd"
    MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"
    SIZE = 512
    STEPS = 25
    PROMPT = "natural continuation of the surrounding background, realistic photograph"
    NEGATIVE_PROMPT = "duplicate object, extra objects, text, watermark, artifacts"

    def _build_model(self):
        import torch
        from diffusers import StableDiffusionInpaintPipeline

        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            self.MODEL_ID, torch_dtype=dtype, variant="fp16", use_safetensors=True
        ).to(self.device)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def _run(self, image, mask):
        import torch
        from PIL import Image

        # The model works on a square: resize, then centre on a black canvas.
        size, (h, w) = self.SIZE, mask.shape
        scale = min(size / h, size / w)
        nh, nw = max(8, round(h * scale)), max(8, round(w * scale))
        top, left = (size - nh) // 2, (size - nw) // 2
        area = (slice(top, top + nh), slice(left, left + nw))
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas_mask = np.zeros((size, size), dtype=np.uint8)
        canvas[area] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas_mask[area] = cv2.resize(
            mask * 255, (nw, nh), interpolation=cv2.INTER_NEAREST
        )

        # A new generator on every call: the result depends only on the image and
        # the seed, not on the images processed before.
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        output = self.model(
            prompt=self.PROMPT,
            negative_prompt=self.NEGATIVE_PROMPT,
            image=Image.fromarray(canvas),
            mask_image=Image.fromarray(canvas_mask),
            height=size,
            width=size,
            num_inference_steps=self.STEPS,
            generator=generator,
        )
        if any(getattr(output, "nsfw_content_detected", None) or []):
            # The safety filter returns a black image: do not use it as a result.
            raise RuntimeError("The Stable Diffusion safety filter blocked the result.")
        generated = np.asarray(output.images[0], dtype=np.uint8)[area]
        return cv2.resize(generated, (w, h), interpolation=cv2.INTER_CUBIC)


INPAINTERS = {
    cls.name: cls for cls in (TeleaInpainter, LaMaInpainter, StableDiffusionInpainter)
}
