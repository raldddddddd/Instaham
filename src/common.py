from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic and hasattr(torch.backends, 'cudnn'):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def save_json(data: Any, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, default=str)


def load_json(path: str | Path) -> Any:
    with Path(path).open('r', encoding='utf-8') as handle:
        return json.load(handle)


def get_device(preference: str = 'auto') -> str:
    """Resolve a PyTorch device without making CUDA mandatory.

    Supported values: auto, cpu, cuda, cuda:<index>, and mps.
    """
    try:
        import torch
    except ImportError:
        if str(preference).lower() not in {'auto', 'cpu'}:
            raise RuntimeError('PyTorch is not installed, so only CPU fallback is available.')
        return 'cpu'

    requested = str(preference or 'auto').strip().lower()

    if requested == 'auto':
        if torch.cuda.is_available():
            return 'cuda'
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'

    if requested == 'cpu':
        return 'cpu'

    if requested.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"runtime.device is '{requested}', but CUDA is unavailable. "
                "Set runtime.device to 'auto' or 'cpu', or install a compatible NVIDIA PyTorch build."
            )
        return requested

    if requested == 'mps':
        if not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
            raise RuntimeError(
                "runtime.device is 'mps', but Apple Metal acceleration is unavailable. "
                "Set runtime.device to 'auto' or 'cpu'."
            )
        return 'mps'

    raise ValueError("runtime.device must be one of: auto, cpu, cuda, cuda:<index>, or mps.")


def to_yolo_device(device: str) -> int | str:
    """Convert the resolved PyTorch device into an Ultralytics device argument."""
    value = str(device).lower()
    if value == 'cuda':
        return 0
    if value.startswith('cuda:'):
        return int(value.split(':', 1)[1])
    if value in {'cpu', 'mps'}:
        return value
    return value


def should_use_amp(device: str, setting: str | bool = 'auto') -> bool:
    """Use mixed precision only when explicitly enabled on a CUDA device."""
    is_cuda = str(device).lower().startswith('cuda')
    if isinstance(setting, bool):
        return bool(setting and is_cuda)
    normalized = str(setting).strip().lower()
    if normalized == 'auto':
        return is_cuda
    if normalized in {'true', '1', 'yes', 'on'}:
        return is_cuda
    if normalized in {'false', '0', 'no', 'off'}:
        return False
    raise ValueError("runtime.amp must be auto, true, or false.")
