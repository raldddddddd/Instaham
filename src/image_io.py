from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

_HEIF_REGISTERED = False


def register_heif() -> bool:
    global _HEIF_REGISTERED
    if _HEIF_REGISTERED:
        return True
    try:
        from pillow_heif import register_heif_opener

        register_heif_opener()
        _HEIF_REGISTERED = True
        return True
    except Exception:
        return False


def open_image(path: str | Path, mode: str = 'RGB') -> Image.Image:
    register_heif()
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)
    return image.convert(mode)


def read_rgb(path: str | Path) -> np.ndarray:
    image = np.asarray(open_image(path, 'RGB'))
    return image


def read_bgr(path: str | Path) -> np.ndarray:
    return cv2.cvtColor(read_rgb(path), cv2.COLOR_RGB2BGR)


def read_gray(path: str | Path) -> np.ndarray:
    return np.asarray(open_image(path, 'L'))


def image_size(path: str | Path) -> tuple[int, int]:
    with open_image(path, 'RGB') as image:
        return image.width, image.height


def is_supported_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.heic', '.heif'}


def convert_to_jpeg(source: str | Path, destination: str | Path, quality: int = 95) -> Path:
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    open_image(source, 'RGB').save(target, format='JPEG', quality=quality)
    return target
