from __future__ import annotations

import io
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import confusion_matrix


def ensure_parent(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def save_confusion_matrix(
    y_true: Iterable,
    y_pred: Iterable,
    labels: list[str],
    output_path: str | Path,
    normalize: bool = False,
    title: str = 'Confusion Matrix',
) -> Path:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    shown = matrix.astype(float)
    if normalize:
        row_sum = shown.sum(axis=1, keepdims=True)
        shown = np.divide(shown, row_sum, out=np.zeros_like(shown), where=row_sum != 0)

    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.75), max(5, len(labels) * 0.65)))
    image = ax.imshow(shown)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)), labels=labels, rotation=45, ha='right')
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('True class')
    ax.set_title(title)
    threshold = shown.max() / 2 if shown.size else 0
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = shown[row, col]
            text = f'{value:.2f}' if normalize else str(int(matrix[row, col]))
            ax.text(col, row, text, ha='center', va='center',
                    color='white' if value > threshold else 'black', fontsize=8)
    fig.tight_layout()
    target = ensure_parent(output_path)
    fig.savefig(target, dpi=220, bbox_inches='tight')
    plt.close(fig)
    return target


def save_training_history(history_csv: str | Path, output_path: str | Path, title: str) -> Path:
    history = pd.read_csv(history_csv)
    fig, ax = plt.subplots(figsize=(8, 5))
    if 'train_loss' in history:
        ax.plot(history['epoch'], history['train_loss'], label='Training loss')
    if 'val_loss' in history:
        ax.plot(history['epoch'], history['val_loss'], label='Validation loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    target = ensure_parent(output_path)
    fig.savefig(target, dpi=220, bbox_inches='tight')
    plt.close(fig)
    return target


def classifier_safety_metrics(
    predictions: pd.DataFrame,
    weight_label: str = 'dorsal_valid',
) -> dict[str, float | int]:
    required = {'true_label', 'pred_label'}
    missing = required - set(predictions.columns)
    if missing:
        raise KeyError(f'Missing columns for safety evaluation: {sorted(missing)}')
    non_weight = predictions['true_label'].astype(str) != weight_label
    false_accept = non_weight & (predictions['pred_label'].astype(str) == weight_label)
    weight_true = predictions['true_label'].astype(str) == weight_label
    false_reject = weight_true & (predictions['pred_label'].astype(str) != weight_label)
    return {
        'non_weight_images': int(non_weight.sum()),
        'false_weight_accept_count': int(false_accept.sum()),
        'false_weight_accept_rate': float(false_accept.sum() / max(non_weight.sum(), 1)),
        'weight_eligible_images': int(weight_true.sum()),
        'false_weight_reject_count': int(false_reject.sum()),
        'false_weight_reject_rate': float(false_reject.sum() / max(weight_true.sum(), 1)),
    }


def threshold_safety_table(
    predictions: pd.DataFrame,
    thresholds: Iterable[float],
    weight_label: str = 'dorsal_valid',
) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        accepted = predictions['confidence'] >= float(threshold)
        decided = predictions.loc[accepted].copy()
        metrics = classifier_safety_metrics(decided, weight_label) if len(decided) else {
            'false_weight_accept_count': 0,
            'false_weight_accept_rate': np.nan,
            'false_weight_reject_count': 0,
            'false_weight_reject_rate': np.nan,
        }
        rows.append({
            'threshold': float(threshold),
            'coverage': float(accepted.mean()),
            'decided_images': int(accepted.sum()),
            'manual_review_or_reject': int((~accepted).sum()),
            **metrics,
        })
    return pd.DataFrame(rows)



def _synchronize_device(device: str) -> None:
    value = str(device).lower()
    if value.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif value == 'mps' and hasattr(torch, 'mps') and hasattr(torch.mps, 'synchronize'):
        torch.mps.synchronize()


def profile_torch_model(
    model: torch.nn.Module,
    input_size: int,
    device: str,
    warmup_runs: int = 20,
    timed_runs: int = 100,
    checkpoint_path: str | Path | None = None,
) -> dict[str, float | int | str | None]:
    model = model.to(device).eval()
    sample = torch.randn(1, 3, input_size, input_size, device=device)
    parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    gflops = None
    try:
        from thop import profile
        cpu_model = model.to('cpu').eval()
        cpu_sample = sample.to('cpu')
        macs, _ = profile(cpu_model, inputs=(cpu_sample,), verbose=False)
        gflops = float((2 * macs) / 1e9)
        model = cpu_model.to(device)
        sample = cpu_sample.to(device)
    except Exception:
        gflops = None

    is_cuda = str(device).lower().startswith('cuda') and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for _ in range(max(warmup_runs, 0)):
            _ = model(sample)
        _synchronize_device(device)
        timings = []
        for _ in range(max(timed_runs, 1)):
            started = time.perf_counter()
            _ = model(sample)
            _synchronize_device(device)
            timings.append((time.perf_counter() - started) * 1000)

    peak_memory_mb = None
    if is_cuda:
        peak_memory_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))

    size_mb = None
    if checkpoint_path and Path(checkpoint_path).exists():
        size_mb = float(Path(checkpoint_path).stat().st_size / (1024 ** 2))

    return {
        'parameters': parameters,
        'gflops': gflops,
        'latency_ms_median': float(np.median(timings)),
        'latency_ms_p90': float(np.percentile(timings, 90)),
        'peak_memory_mb': peak_memory_mb,
        'checkpoint_size_mb': size_mb,
        'profile_device': device,
        'timed_runs': int(timed_runs),
    }


def save_per_class_report(report: pd.DataFrame, output_path: str | Path, title: str) -> Path:
    class_rows = report.loc[[idx for idx in report.index if idx not in {'accuracy', 'macro avg', 'weighted avg'}]].copy()
    columns = [column for column in ['precision', 'recall', 'f1-score'] if column in class_rows]
    fig, ax = plt.subplots(figsize=(10, max(5, len(class_rows) * 0.45)))
    class_rows[columns].plot(kind='barh', ax=ax)
    ax.set_xlim(0, 1)
    ax.set_xlabel('Score')
    ax.set_title(title)
    ax.grid(axis='x', alpha=0.2)
    fig.tight_layout()
    target = ensure_parent(output_path)
    fig.savefig(target, dpi=220, bbox_inches='tight')
    plt.close(fig)
    return target


def save_regression_diagnostics(
    predictions: pd.DataFrame,
    target_col: str,
    prediction_col: str,
    output_dir: str | Path,
    prefix: str,
) -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clean = predictions.dropna(subset=[target_col, prediction_col]).copy()
    clean['residual'] = clean[target_col] - clean[prediction_col]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(clean[target_col], clean[prediction_col], alpha=0.6)
    low = min(clean[target_col].min(), clean[prediction_col].min())
    high = max(clean[target_col].max(), clean[prediction_col].max())
    ax.plot([low, high], [low, high], linestyle='--')
    ax.set_xlabel('Actual weight (kg)')
    ax.set_ylabel('Predicted weight (kg)')
    ax.set_title('Predicted versus actual weight')
    ax.grid(alpha=0.2)
    fig.tight_layout()
    pred_path = output_dir / f'{prefix}_predicted_vs_actual.png'
    fig.savefig(pred_path, dpi=220, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(clean[prediction_col], clean['residual'], alpha=0.6)
    ax.axhline(0, linestyle='--')
    ax.set_xlabel('Predicted weight (kg)')
    ax.set_ylabel('Residual: actual - predicted (kg)')
    ax.set_title('Residual analysis')
    ax.grid(alpha=0.2)
    fig.tight_layout()
    residual_path = output_dir / f'{prefix}_residuals.png'
    fig.savefig(residual_path, dpi=220, bbox_inches='tight')
    plt.close(fig)
    return {'predicted_vs_actual': str(pred_path), 'residuals': str(residual_path)}


def regression_fold_metrics(
    predictions: pd.DataFrame,
    target_col: str = 'weight_kg',
    prediction_col: str = 'prediction',
    fold_col: str = 'fold',
) -> pd.DataFrame:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    rows = []
    for fold, subset in predictions.groupby(fold_col):
        rows.append({
            'fold': int(fold),
            'n': int(len(subset)),
            'mae': float(mean_absolute_error(subset[target_col], subset[prediction_col])),
            'rmse': float(mean_squared_error(subset[target_col], subset[prediction_col]) ** 0.5),
            'r2': float(r2_score(subset[target_col], subset[prediction_col])) if len(subset) > 1 else np.nan,
        })
    return pd.DataFrame(rows)


def regression_error_by_weight_range(
    predictions: pd.DataFrame,
    target_col: str = 'weight_kg',
    prediction_col: str = 'prediction',
    bins: list[float] | None = None,
) -> pd.DataFrame:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    clean = predictions.dropna(subset=[target_col, prediction_col]).copy()
    if bins is None:
        quantiles = clean[target_col].quantile([0, 0.25, 0.5, 0.75, 1]).to_numpy()
        bins = sorted(set(float(value) for value in quantiles))
    if len(bins) < 3:
        return pd.DataFrame()
    clean['weight_range'] = pd.cut(clean[target_col], bins=bins, include_lowest=True, duplicates='drop')
    rows = []
    for weight_range, subset in clean.groupby('weight_range', observed=True):
        rows.append({
            'weight_range': str(weight_range),
            'n': len(subset),
            'mae': float(mean_absolute_error(subset[target_col], subset[prediction_col])),
            'rmse': float(mean_squared_error(subset[target_col], subset[prediction_col]) ** 0.5),
            'r2': float(r2_score(subset[target_col], subset[prediction_col])) if len(subset) > 1 else np.nan,
        })
    return pd.DataFrame(rows)


def save_feature_importance(model, feature_names: list[str], output_path: str | Path) -> Path:
    importance = getattr(model, 'feature_importances_', None)
    if importance is None:
        raise AttributeError('Model has no feature_importances_ attribute.')
    frame = pd.DataFrame({'feature': feature_names, 'importance': importance}).sort_values('importance')
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(frame['feature'], frame['importance'])
    ax.set_xlabel('Importance')
    ax.set_title('XGBoost feature importance')
    ax.grid(axis='x', alpha=0.2)
    fig.tight_layout()
    target = ensure_parent(output_path)
    fig.savefig(target, dpi=220, bbox_inches='tight')
    plt.close(fig)
    return target


def capture_environment(output_path: str | Path) -> dict:
    packages = {}
    for name in ['torch', 'torchvision', 'ultralytics', 'timm', 'xgboost', 'sklearn', 'pandas', 'numpy', 'cv2']:
        try:
            module = __import__(name)
            packages[name] = getattr(module, '__version__', 'unknown')
        except Exception as exc:
            packages[name] = f'unavailable: {type(exc).__name__}'
    mps_available = bool(
        hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    )
    record = {
        'python': sys.version,
        'platform': platform.platform(),
        'packages': packages,
        'cuda_available': torch.cuda.is_available(),
        'cuda_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'mps_available': mps_available,
    }
    target = ensure_parent(output_path)
    target.write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record
