from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch


def extract_segmentation_metrics(metrics) -> dict[str, float]:
    precision = float(getattr(metrics.seg, 'mp', np.nan))
    recall = float(getattr(metrics.seg, 'mr', np.nan))
    f1 = float(2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0
    return {
        'box_map50': float(metrics.box.map50),
        'box_map50_95': float(metrics.box.map),
        'mask_precision': precision,
        'mask_recall': recall,
        'mask_f1': f1,
        'mask_map50': float(metrics.seg.map50),
        'mask_map50_95': float(metrics.seg.map),
    }


def _synchronize_device(device: str) -> None:
    value = str(device).lower()
    if value.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif value == 'mps' and hasattr(torch, 'mps') and hasattr(torch.mps, 'synchronize'):
        torch.mps.synchronize()


def _ultralytics_device(device: str) -> int | str:
    value = str(device).lower()
    if value == 'cuda':
        return 0
    if value.startswith('cuda:'):
        return int(value.split(':', 1)[1])
    return value


def yolo_profile(
    model,
    image_path: str | Path,
    imgsz: int,
    device: str = 'cpu',
    warmup_runs: int = 10,
    timed_runs: int = 50,
) -> dict:
    image_path = str(image_path)
    yolo_device = _ultralytics_device(device)
    is_cuda = str(device).lower().startswith('cuda') and torch.cuda.is_available()
    parameters = int(sum(parameter.numel() for parameter in model.model.parameters()))
    gflops = None
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = float(get_flops(model.model, imgsz=imgsz))
    except Exception:
        gflops = None

    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    for _ in range(max(warmup_runs, 0)):
        model.predict(source=image_path, imgsz=imgsz, verbose=False, device=yolo_device)
    _synchronize_device(device)

    timings = []
    for _ in range(max(timed_runs, 1)):
        started = time.perf_counter()
        model.predict(source=image_path, imgsz=imgsz, verbose=False, device=yolo_device)
        _synchronize_device(device)
        timings.append((time.perf_counter() - started) * 1000)

    peak_memory_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if is_cuda else None
    )
    profile_device = (
        torch.cuda.get_device_name(torch.cuda.current_device()) if is_cuda else str(device)
    )
    return {
        'parameters': parameters,
        'gflops': gflops,
        'latency_ms_median': float(np.median(timings)),
        'latency_ms_p90': float(np.percentile(timings, 90)),
        'peak_memory_mb': peak_memory_mb,
        'profile_device': profile_device,
    }


def label_union_mask(label_path: str | Path, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    label_path = Path(label_path)
    if not label_path.exists():
        return mask
    for line in label_path.read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        coords = np.asarray([float(value) for value in parts[1:]], dtype=float).reshape(-1, 2)
        coords[:, 0] *= width
        coords[:, 1] *= height
        points = np.round(coords).astype(np.int32)
        cv2.fillPoly(mask, [points], 1)
    return mask


def result_union_mask(result, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if result.masks is None or len(result.masks.data) == 0:
        return mask
    masks = result.masks.data.detach().cpu().numpy()
    for item in masks:
        resized = cv2.resize((item > 0.5).astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        mask = np.maximum(mask, resized)
    return mask


def union_iou(gt_mask: np.ndarray, pred_mask: np.ndarray) -> float:
    intersection = np.logical_and(gt_mask > 0, pred_mask > 0).sum()
    union = np.logical_or(gt_mask > 0, pred_mask > 0).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection / union)


def evaluate_union_iou(
    model,
    evaluation_manifest: pd.DataFrame,
    imgsz: int = 640,
    conf: float = 0.25,
    sample_limit: int | None = None,
    device: int | str = 'cpu',
) -> pd.DataFrame:
    subset = evaluation_manifest.copy()
    if sample_limit is not None:
        subset = subset.head(sample_limit)
    rows = []
    for row in subset.itertuples(index=False):
        image = cv2.imread(str(row.image_out))
        if image is None:
            rows.append({'sample_id': row.sample_id, 'status': 'unreadable'})
            continue
        height, width = image.shape[:2]
        gt_mask = label_union_mask(row.label_out, width, height)
        results = model.predict(source=str(row.image_out), imgsz=imgsz, conf=conf, verbose=False, device=device)
        pred_mask = result_union_mask(results[0], width, height) if results else np.zeros_like(gt_mask)
        record = {
            'sample_id': row.sample_id,
            'dataset': getattr(row, 'dataset', ''),
            'image_out': row.image_out,
            'label_out': row.label_out,
            'union_iou': union_iou(gt_mask, pred_mask),
            'predicted_pixels': int(pred_mask.sum()),
            'ground_truth_pixels': int(gt_mask.sum()),
            'status': 'ok',
        }
        for column in ['view_group', 'image_description', 'vision_condition', 'environment_condition',
                       'growth_stage', 'has_partial_challenge', 'has_overlap_challenge',
                       'has_rotation_challenge', 'has_distortion_challenge']:
            if hasattr(row, column):
                record[column] = getattr(row, column)
        rows.append(record)
    return pd.DataFrame(rows)


def condition_iou_summary(per_image: pd.DataFrame, condition_columns: list[str]) -> pd.DataFrame:
    rows = []
    valid = per_image[per_image['status'] == 'ok'].copy()
    for column in condition_columns:
        if column not in valid.columns:
            continue
        for value, subset in valid.groupby(column, dropna=False):
            rows.append({
                'condition': column,
                'value': str(value),
                'n': int(len(subset)),
                'mean_union_iou': float(subset['union_iou'].mean()),
                'std_union_iou': float(subset['union_iou'].std(ddof=1)) if len(subset) > 1 else np.nan,
            })
    return pd.DataFrame(rows)
