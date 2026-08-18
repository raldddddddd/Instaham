from __future__ import annotations

import hashlib
from pathlib import Path


from .image_io import open_image


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b''):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(path: str | Path, hash_size: int = 16) -> str:
    import imagehash

    return str(imagehash.phash(open_image(path, 'RGB'), hash_size=hash_size))
