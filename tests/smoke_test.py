"""Lightweight parser and format smoke tests.

Run from the project root after installing requirements:
    python tests/smoke_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd

from src.mask_features import (
    extract_five_features, isolate_dorsal_core, isolate_dorsal_core_ji_duan,
    ji_duan_adaptive_kernel_sizes,
)
from src.xgb_experiments import DEFAULT_GRID
from src.reference import cm_per_pixel
from src.splits import assign_group_folds, assert_no_group_leakage, fixed_split_from_folds
from src.yolo_data import polygons_to_yolo_lines


def main() -> None:
    frame = pd.DataFrame({
        'sample_id': [f's{i}' for i in range(10)],
        'source_group': [f'g{i // 2}' for i in range(10)],
        'class_name': ['a', 'b'] * 5,
    })
    frame['fold'] = assign_group_folds(frame, 'source_group', n_splits=5)
    frame['split'] = fixed_split_from_folds(frame['fold'])
    assert_no_group_leakage(frame, 'source_group')

    mask = np.zeros((240, 320), dtype=np.uint8)
    cv2.ellipse(mask, (160, 120), (90, 45), 10, 0, 360, 255, -1)
    core = isolate_dorsal_core(mask)
    features = extract_five_features(core, linear_scale=0.5, preserve_processed_mask=True)
    assert features is not None
    assert 0 < features['RA'] < 1
    assert features['BL'] > features['BW'] > 0

    # Anatomical post-processing smoke test: a synthetic whole-pig silhouette with
    # head, tail and four lateral legs should retain the torso while removing most
    # appendage-only pixels.
    torso = np.zeros((320, 320), dtype=np.uint8)
    cv2.ellipse(torso, (160, 160), (85, 48), 0, 0, 360, 255, -1)
    whole = torso.copy()
    cv2.circle(whole, (62, 160), 28, 255, -1)
    cv2.rectangle(whole, (238, 155), (290, 165), 255, -1)
    for x in (115, 205):
        cv2.rectangle(whole, (x - 10, 190), (x + 10, 260), 255, -1)
        cv2.rectangle(whole, (x - 10, 60), (x + 10, 130), 255, -1)
    torso_core = isolate_dorsal_core(whole)
    appendage_only = (whole > 0) & (torso == 0)
    torso_pixels = torso > 0
    appendage_remaining = np.count_nonzero((torso_core > 0) & appendage_only) / max(np.count_nonzero(appendage_only), 1)
    torso_retained = np.count_nonzero((torso_core > 0) & torso_pixels) / max(np.count_nonzero(torso_pixels), 1)
    assert appendage_remaining < 0.15
    assert torso_retained > 0.90

    # Published-method branch: verify the Ji/Duan adaptive opening is deterministic,
    # returns a usable mask, and uses the documented two adaptive kernel sizes. Its
    # real-mask predictive value is selected later by Notebook 7 rather than asserted
    # from this synthetic silhouette.
    k1, k2 = ji_duan_adaptive_kernel_sizes(whole)
    assert k1 >= k2 >= 3
    ji_core = isolate_dorsal_core_ji_duan(whole)
    ji_features = extract_five_features(ji_core, preserve_processed_mask=True)
    assert ji_features is not None
    assert 0 < ji_features['RA'] < 1

    # Ji's 0.01 learning rate is now a candidate in the real XGBoost grid, not Adam.
    assert 0.01 in DEFAULT_GRID['learning_rate']

    scale = cm_per_pixel({
        'reference_length_cm': 100,
        'ref_x1': 10,
        'ref_y1': 10,
        'ref_x2': 210,
        'ref_y2': 10,
    })
    assert abs(scale - 0.5) < 1e-9

    polygon = np.asarray([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]])
    line = polygons_to_yolo_lines([polygon])[0]
    assert line.startswith('0 ')

    print('INSTAHAM smoke tests passed.')


if __name__ == '__main__':
    main()
