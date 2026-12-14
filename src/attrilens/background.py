"""Optional, local background removal for inference experiments."""
from __future__ import annotations

from functools import lru_cache
import hashlib

from PIL import Image


@lru_cache(maxsize=1)
def get_removal_session():
    try:
        from rembg import new_session
    except ImportError as exc:
        raise RuntimeError('Background removal is not installed. Run: pip install -e ".[background]"') from exc
    return new_session("u2netp", providers=["CPUExecutionProvider"])


def remove_background(image: Image.Image) -> Image.Image:
    """Remove the background and composite on black, as an experiment.

    The black fill is based on inspecting a subset of training images; this is
    not claimed to replicate the original dataset's segmentation pipeline.
    """
    from rembg import remove

    cutout = remove(image.convert("RGB"), session=get_removal_session()).convert("RGBA")
    background = Image.new("RGBA", cutout.size, (0, 0, 0, 255))
    return Image.alpha_composite(background, cutout).convert("RGB")


def prepare_image(image: Image.Image, use_removal: bool, cache: dict | None = None):
    """Return model input and session-local cache, invalidating on image change."""
    if not isinstance(image, Image.Image):
        raise ValueError("Please upload a readable image.")
    if not use_removal:
        return image, cache
    rgb = image.convert("RGB")
    digest = hashlib.sha256(f"{rgb.size}".encode() + rgb.tobytes()).hexdigest()
    if cache and cache.get("digest") == digest and isinstance(cache.get("image"), Image.Image):
        return cache["image"], cache
    cutout = remove_background(rgb)
    return cutout, {"digest": digest, "image": cutout}
