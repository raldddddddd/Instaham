from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .image_io import is_supported_image

_WEIGHT_RE = re.compile(r'(?P<weight>\d+(?:\.\d+)?)\s*(?:kg)?', re.IGNORECASE)


def _parse_weight(text: str) -> float | None:
    match = _WEIGHT_RE.search(text.replace('_', ' '))
    return float(match.group('weight')) if match else None


def _find_named_dir(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.exists():
        return direct
    for candidate in root.rglob(name):
        if candidate.is_dir():
            return candidate
    return None


def build_pigrgb_manifest(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    rgb3394 = _find_named_dir(root, 'RGB_3394')
    mask3394 = _find_named_dir(root, 'MASK_3394')
    rgb9579 = _find_named_dir(root, 'RGB_9579')

    rows: list[dict] = []
    if rgb3394 and mask3394:
        mask_map = {
            str(path.relative_to(mask3394).with_suffix('')).lower(): path
            for path in mask3394.rglob('*')
            if path.is_file() and is_supported_image(path)
        }
        for image_path in rgb3394.rglob('*'):
            if not image_path.is_file() or not is_supported_image(image_path):
                continue
            rel_no_suffix = str(image_path.relative_to(rgb3394).with_suffix('')).lower()
            mask_path = mask_map.get(rel_no_suffix)
            folder = image_path.parent.name
            official_fold = next((part for part in image_path.parts if re.fullmatch(r'fold\d+', part, re.I)), '')
            rows.append({
                'sample_id': f'pigrgb_masked::{rel_no_suffix}',
                'dataset': 'pigrgb',
                'subset': 'RGB_3394',
                'image_path': str(image_path.resolve()),
                'mask_path': str(mask_path.resolve()) if mask_path else '',
                'weight_kg': _parse_weight(image_path.stem) or _parse_weight(folder),
                'capture_group': folder,
                'pig_id': '',
                'official_fold': official_fold.lower(),
                'camera_height_m': 1.78,
                'has_mask': bool(mask_path),
                'source_group': f'pigrgb::{folder}',
            })

    if rgb9579:
        for image_path in rgb9579.rglob('*'):
            if not image_path.is_file() or not is_supported_image(image_path):
                continue
            rel_no_suffix = str(image_path.relative_to(rgb9579).with_suffix('')).lower()
            folder = image_path.parent.name
            official_fold = next((part for part in image_path.parts if re.fullmatch(r'fold\d+', part, re.I)), '')
            rows.append({
                'sample_id': f'pigrgb_rgb::{rel_no_suffix}',
                'dataset': 'pigrgb',
                'subset': 'RGB_9579',
                'image_path': str(image_path.resolve()),
                'mask_path': '',
                'weight_kg': _parse_weight(image_path.stem) or _parse_weight(folder),
                'capture_group': folder,
                'pig_id': '',
                'official_fold': official_fold.lower(),
                'camera_height_m': 1.88,
                'has_mask': False,
                'source_group': f'pigrgb::{folder}',
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates('sample_id').sort_values(['subset', 'capture_group', 'image_path']).reset_index(drop=True)
    return df
