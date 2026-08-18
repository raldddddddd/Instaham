from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


def reference_pixel_length(row: pd.Series | dict) -> float | None:
    try:
        x1, y1, x2, y2 = [float(row[key]) for key in ('ref_x1', 'ref_y1', 'ref_x2', 'ref_y2')]
    except (KeyError, TypeError, ValueError):
        return None
    length = math.hypot(x2 - x1, y2 - y1)
    return length if length > 0 else None


def cm_per_pixel(row: pd.Series | dict) -> float | None:
    pixel_length = reference_pixel_length(row)
    try:
        real_length = float(row['reference_length_cm'])
    except (KeyError, TypeError, ValueError):
        return None
    if pixel_length is None or real_length <= 0:
        return None
    return real_length / pixel_length


def create_reference_annotation_template(porac_manifest: pd.DataFrame) -> pd.DataFrame:
    columns = [
        'sample_id', 'image_path', 'reference_type', 'reference_length_cm', 'reference_width_cm',
        'ref_x1', 'ref_y1', 'ref_x2', 'ref_y2', 'reference_complete', 'approved', 'notes',
    ]
    frame = porac_manifest[porac_manifest['reference_expected'] == True].copy()  # noqa: E712
    for column in columns:
        if column not in frame.columns:
            frame[column] = ''
    return frame[columns]


def validate_reference_annotations(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result['reference_pixel_length'] = result.apply(reference_pixel_length, axis=1)
    result['cm_per_pixel'] = result.apply(cm_per_pixel, axis=1)
    result['reference_valid'] = (
        result['approved'].astype(str).str.lower().isin({'true', '1', 'yes'})
        & result['reference_complete'].astype(str).str.lower().isin({'true', '1', 'yes'})
        & result['cm_per_pixel'].notna()
    )
    return result
