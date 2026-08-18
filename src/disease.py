from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .hashing import file_sha256, perceptual_hash
from .image_io import is_supported_image

EXCLUDED_CLASSES = {'unlabeled', 'unlabelled'}


def roboflow_source_group(path: str | Path) -> str:
    stem = Path(path).stem
    stem = stem.split('.rf.')[0]
    stem = re.sub(r'(_jpg|_jpeg|_png)$', '', stem, flags=re.IGNORECASE)
    return stem.lower()


def build_health_manifest(root: str | Path, compute_hashes: bool = False) -> pd.DataFrame:
    root = Path(root)
    split_names = {'train', 'valid', 'val', 'test'}
    rows: list[dict] = []

    for image_path in root.rglob('*'):
        if not image_path.is_file() or not is_supported_image(image_path):
            continue
        rel = image_path.relative_to(root)
        parts = rel.parts
        if len(parts) < 2:
            continue
        if parts[0].lower() in split_names and len(parts) >= 3:
            provided_split = 'valid' if parts[0].lower() == 'val' else parts[0].lower()
            class_name = parts[1]
        else:
            provided_split = ''
            class_name = parts[0]
        if class_name.lower() in EXCLUDED_CLASSES:
            continue

        row = {
            'sample_id': f'health::{str(rel).lower()}',
            'dataset': 'health',
            'image_path': str(image_path.resolve()),
            'class_name': class_name,
            'provided_split': provided_split,
            'source_group': f'health::{roboflow_source_group(image_path)}',
        }
        if compute_hashes:
            try:
                row['sha256'] = file_sha256(image_path)
                row['phash'] = perceptual_hash(image_path)
            except Exception as exc:
                row['hash_error'] = str(exc)
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates('sample_id').sort_values(['class_name', 'source_group', 'image_path']).reset_index(drop=True)
    return df
