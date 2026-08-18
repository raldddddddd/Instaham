from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pandas as pd

from .image_io import is_supported_image


def _reference_profile(path_text: str) -> tuple[str, float | None, float | None]:
    lower = path_text.lower()
    if 'meter stick' in lower:
        return 'meter_stick', 100.0, None
    if '3x131' in lower or '3 x 131' in lower:
        return 'stick_3x131', 131.0, 3.0
    return 'none', None, None


def _parse_weight(folder: str) -> float | None:
    match = re.search(r'\d+(?:\.\d+)?', folder)
    return float(match.group()) if match else None


def _row_from_relative(relative: str, absolute_path: str = '') -> dict:
    path = PurePosixPath(relative)
    parts = path.parts
    weight_folder = parts[-2] if len(parts) >= 2 else ''
    ref_type, ref_length, ref_width = _reference_profile(relative)
    group_id = f'porac::{ref_type}::{weight_folder}'
    return {
        'sample_id': f'porac::{relative.lower()}',
        'dataset': 'porac',
        'image_path': absolute_path,
        'relative_path': relative,
        'file_name': path.name,
        'folder_label': weight_folder,
        'actual_weight_kg': _parse_weight(weight_folder),
        'reference_type': ref_type,
        'reference_length_cm': ref_length,
        'reference_width_cm': ref_width,
        'reference_expected': ref_type != 'none',
        'group_id': group_id,
        'source_group': group_id,
        'pig_id': '',
        'farm_id': '',
        'breed': '',
        'view_label': '',
        'whole_body_visible': '',
        'single_pig': '',
        'reference_complete': '',
        'health_usable': '',
        'notes': '',
    }


def build_porac_manifest(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    rows = []
    for image_path in root.rglob('*'):
        if image_path.is_file() and is_supported_image(image_path):
            rel = image_path.relative_to(root).as_posix()
            rows.append(_row_from_relative(rel, str(image_path.resolve())))
    return pd.DataFrame(rows).sort_values(['reference_type', 'folder_label', 'file_name']).reset_index(drop=True)


def build_porac_template_from_zip(zip_path: str | Path) -> pd.DataFrame:
    rows = []
    with ZipFile(zip_path) as archive:
        for member in archive.namelist():
            if member.endswith('/') or not is_supported_image(member):
                continue
            relative = member
            if relative.startswith('Porac Pig Dataset/'):
                relative = relative[len('Porac Pig Dataset/'):]
            rows.append(_row_from_relative(relative))
    return pd.DataFrame(rows).sort_values(['reference_type', 'folder_label', 'file_name']).reset_index(drop=True)
