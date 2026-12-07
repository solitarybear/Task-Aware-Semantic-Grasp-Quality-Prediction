"""
Procedural object renderer — lets the whole pipeline run without real photos.
Each region of an object is painted as a coloured part; the picture therefore
carries exactly the information a camera would: which object it is and where
its parts are.
"""

from __future__ import annotations

import random
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

BACKGROUND = (240, 235, 220)

OBJECT_COLORS = {
    "mug":    {"body": (180, 100,  60), "handle": (140,  70,  40)},
    "knife":  {"blade": (200, 200, 210), "handle": (120,  80,  50)},
    "hammer": {"head": (160, 160, 160), "handle": (100,  60,  30)},
    "glass":  {"body": ( 70, 130, 200), "handle": (200, 200, 200)},
    "pan":    {"body": (180, 180, 180), "handle": ( 80,  60,  40)},
}


def region_color(obj_name: str, region: str) -> tuple[int, int, int]:
    """Configured colour, or a stable hash-derived colour for new objects/regions."""
    color = OBJECT_COLORS.get(obj_name, {}).get(region)
    if color is not None:
        return color
    h = zlib.crc32(f"{obj_name}/{region}".encode())
    return (60 + h % 160, 60 + (h >> 8) % 160, 60 + (h >> 16) % 160)


def generate_synthetic_image(obj_name: str, regions: dict, img_size: int = 224,
                             augment: bool = False, rng: random.Random | None = None,
                             aug_cfg: dict | None = None) -> Image.Image:
    """
    Render `regions` ({name: [x1, y1, x2, y2]} in pixels of an `img_size` canvas).
    `augment` adds photometric noise only (colour jitter, blur, sensor noise);
    geometric augmentation is done on the layout so the grasp point can follow it.
    """
    rng = rng or random
    aug_cfg = aug_cfg or {}
    jitter = int(aug_cfg.get("color_jitter", 20))

    def jit(c):
        if not augment or jitter <= 0:
            return tuple(c)
        return tuple(int(np.clip(v + rng.randint(-jitter, jitter), 0, 255)) for v in c)

    img = Image.new("RGB", (img_size, img_size), jit(BACKGROUND))
    draw = ImageDraw.Draw(img)
    outline_w = max(1, round(2 * img_size / 224))

    for region_name, box in regions.items():
        x1, y1, x2, y2 = (float(v) for v in box)
        draw.rectangle([x1, y1, x2, y2], fill=jit(region_color(obj_name, region_name)),
                       outline=(50, 50, 50), width=outline_w)

    if augment:
        blur = rng.uniform(0.0, float(aug_cfg.get("blur_max", 0.8)))
        if blur > 0.05:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur))
        noise_std = float(aug_cfg.get("noise_std", 0.0))
        if noise_std > 0:
            arr = np.asarray(img, dtype=np.float32)
            nrng = np.random.default_rng(rng.randint(0, 2**31 - 1))
            arr = arr + nrng.normal(0.0, noise_std, size=arr.shape)
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img
