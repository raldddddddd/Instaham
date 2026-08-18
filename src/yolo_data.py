from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
import yaml

from .image_io import read_gray


def binary_mask_to_polygon(mask_path: str | Path, min_area_ratio: float = 0.002) -> list[np.ndarray]:
    mask = read_gray(mask_path)
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    height, width = binary.shape
    valid = [c for c in contours if cv2.contourArea(c) >= min_area_ratio * height * width]
    if not valid:
        return []
    contour = max(valid, key=cv2.contourArea)
    epsilon = 0.0025 * cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2).astype(float)
    if len(polygon) < 3:
        return []
    polygon[:, 0] /= width
    polygon[:, 1] /= height
    return [np.clip(polygon, 0.0, 1.0)]


def coco_annotations_to_polygons(annotations: Iterable[dict], width: int, height: int) -> list[np.ndarray]:
    polygons: list[np.ndarray] = []
    for ann in annotations:
        segmentation = ann.get('segmentation', [])
        if not isinstance(segmentation, list):
            continue
        for flat in segmentation:
            if not isinstance(flat, list) or len(flat) < 6 or len(flat) % 2:
                continue
            points = np.asarray(flat, dtype=float).reshape(-1, 2)
            points[:, 0] /= max(width, 1)
            points[:, 1] /= max(height, 1)
            polygons.append(np.clip(points, 0.0, 1.0))
    return polygons


def polygons_to_yolo_lines(polygons: list[np.ndarray], class_id: int = 0) -> list[str]:
    lines: list[str] = []
    for polygon in polygons:
        if len(polygon) < 3:
            continue
        coords = ' '.join(f'{value:.6f}' for value in polygon.reshape(-1))
        lines.append(f'{class_id} {coords}')
    return lines


def _safe_link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.symlink(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def build_combined_yolo_dataset(
    pigrgb_manifest: pd.DataFrame,
    piglife_manifest: pd.DataFrame,
    piglife_annotations: dict[str, list[dict]],
    output_root: str | Path,
    split_col: str = 'split',
) -> pd.DataFrame:
    output_root = Path(output_root)
    if output_root.exists():
        shutil.rmtree(output_root)
    rows: list[dict] = []

    for row in pigrgb_manifest.itertuples():
        if not getattr(row, 'has_mask', False) or not row.mask_path:
            continue
        split = getattr(row, split_col)
        polygons = binary_mask_to_polygon(row.mask_path)
        if not polygons:
            rows.append({'sample_id': row.sample_id, 'status': 'skipped_bad_mask'})
            continue
        source = Path(row.image_path)
        sample_suffix = str(row.sample_id).split('::', 1)[1].replace('/', '__').replace(chr(92), '__')
        stem = f"pigrgb__{sample_suffix}"
        destination = output_root / 'images' / split / f'{stem}{source.suffix.lower()}'
        _safe_link_or_copy(source, destination)
        label_path = output_root / 'labels' / split / f'{stem}.txt'
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text('\n'.join(polygons_to_yolo_lines(polygons)) + '\n', encoding='utf-8')
        rows.append({'sample_id': row.sample_id, 'dataset': 'pigrgb', 'split': split, 'image_out': str(destination), 'label_out': str(label_path), 'status': 'ok'})

    for row in piglife_manifest.itertuples():
        if not getattr(row, 'is_rgb', False) or not row.image_path:
            continue
        split = getattr(row, split_col)
        annotations = piglife_annotations.get(str(row.annotation_key), [])
        polygons = coco_annotations_to_polygons(annotations, int(row.width), int(row.height))
        if not polygons:
            rows.append({'sample_id': row.sample_id, 'status': 'skipped_no_polygon'})
            continue
        source = Path(row.image_path)
        stem = f'piglife__{int(row.image_id)}__{source.stem}'
        destination = output_root / 'images' / split / f'{stem}{source.suffix.lower()}'
        _safe_link_or_copy(source, destination)
        label_path = output_root / 'labels' / split / f'{stem}.txt'
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text('\n'.join(polygons_to_yolo_lines(polygons)) + '\n', encoding='utf-8')
        rows.append({'sample_id': row.sample_id, 'dataset': 'piglife', 'split': split, 'image_out': str(destination), 'label_out': str(label_path), 'status': 'ok'})

    data_yaml = {
        'path': str(output_root.resolve()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': {0: 'pig'},
    }
    with (output_root / 'data.yaml').open('w', encoding='utf-8') as handle:
        yaml.safe_dump(data_yaml, handle, sort_keys=False)
    return pd.DataFrame(rows)


def validate_yolo_labels(dataset_root: str | Path) -> pd.DataFrame:
    root = Path(dataset_root)
    rows = []
    for label_path in (root / 'labels').rglob('*.txt'):
        try:
            split = label_path.relative_to(root / 'labels').parts[0]
        except Exception:
            split = label_path.parent.name
        issues = []
        instance_count = 0
        for line in label_path.read_text(encoding='utf-8').splitlines():
            parts = line.split()
            instance_count += 1
            if len(parts) < 7 or (len(parts) - 1) % 2:
                issues.append('invalid_token_count')
                continue
            try:
                coords = np.asarray([float(v) for v in parts[1:]])
                if np.any(coords < 0) or np.any(coords > 1):
                    issues.append('coordinate_out_of_range')
            except ValueError:
                issues.append('non_numeric')
        rows.append({'label_path': str(label_path), 'split': split, 'instances': instance_count, 'issues': ';'.join(sorted(set(issues)))})
    return pd.DataFrame(rows)
