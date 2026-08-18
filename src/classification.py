from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageFilter
from io import BytesIO
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

try:
    from tqdm.auto import tqdm
except ImportError:  # Training still works if tqdm is unavailable.
    tqdm = None

from .common import ensure_dir, set_global_seed
from .image_io import open_image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ManifestImageDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        label_col: str,
        class_to_idx: dict[str, int],
        transform: Callable,
        cache_dir: str | Path | None = None,
        cache_max_side: int | None = None,
        cache_quality: int = 95,
    ):
        self.frame = frame.reset_index(drop=True)
        self.label_col = label_col
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.cache_max_side = int(cache_max_side) if cache_max_side else None
        self.cache_quality = int(cache_quality)
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.frame)

    def _cache_path(self, source_path: str | Path) -> Path:
        source = Path(source_path)
        try:
            stat = source.stat()
            fingerprint = f'{source.resolve()}|{stat.st_size}|{stat.st_mtime_ns}'
        except OSError:
            fingerprint = str(source.resolve())
        digest = hashlib.sha1(fingerprint.encode('utf-8', errors='ignore')).hexdigest()
        return self.cache_dir / f'{digest}.jpg'

    def _open_cached(self, source_path: str | Path):
        if self.cache_dir is None or self.cache_max_side is None:
            return open_image(source_path, 'RGB')

        cache_path = self._cache_path(source_path)
        if cache_path.exists():
            try:
                return open_image(cache_path, 'RGB')
            except Exception:
                try:
                    cache_path.unlink(missing_ok=True)
                except OSError:
                    pass

        image = open_image(source_path, 'RGB')
        width, height = image.size
        longest = max(width, height)
        if longest > self.cache_max_side:
            scale = self.cache_max_side / float(longest)
            resized = (max(1, round(width * scale)), max(1, round(height * scale)))
            image = image.resize(resized, Image.Resampling.LANCZOS)

        # Atomic write so multiple DataLoader workers cannot leave a partial cache file.
        tmp_path = cache_path.with_suffix(f'.{os.getpid()}.tmp.jpg')
        try:
            image.save(tmp_path, format='JPEG', quality=self.cache_quality, optimize=False)
            os.replace(tmp_path, cache_path)
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return image

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = self._open_cached(row['image_path'])
        image = self.transform(image)
        label = self.class_to_idx[str(row[self.label_col])]
        return image, label, str(row['sample_id'])


def build_transforms(image_size: int = 224, train: bool = True):
    if train:
        return T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.8, 1.25)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize(int(image_size * 1.14)),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)


def make_loaders(
    frame: pd.DataFrame,
    label_col: str,
    batch_size: int,
    image_size: int,
    num_workers: int = 0,
    device: str = 'cpu',
    cache_dir: str | Path | None = None,
    cache_max_side: int | None = None,
    prefetch_factor: int = 4,
) -> tuple[dict[str, DataLoader], dict[str, int]]:
    classes = sorted(frame[label_col].astype(str).unique())
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    loaders = {}
    generator = torch.Generator()
    generator.manual_seed(42)
    for split in ['train', 'val', 'test']:
        subset = frame[frame['split'] == split].copy()

        dataset = ManifestImageDataset(
            subset,
            label_col,
            class_to_idx,
            build_transforms(image_size, train=split == 'train'),
            cache_dir=cache_dir,
            cache_max_side=cache_max_side,
        )

        is_train = split == 'train'

        # Keep training aggressive, but make validation/test lighter. On Windows,
        # persistent spawned workers retain another copy of the Python process and
        # can exhaust the paging file when validation workers are started.
        split_workers = max(0, int(num_workers)) if is_train else min(2, max(0, int(num_workers)))
        requested_prefetch = max(1, int(prefetch_factor))
        split_prefetch = requested_prefetch if is_train else min(2, requested_prefetch)

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=split_workers,
            pin_memory=str(device).lower().startswith('cuda'),
            persistent_workers=is_train and split_workers > 0 and os.name != 'nt',
            prefetch_factor=split_prefetch if split_workers > 0 else None,
            worker_init_fn=_seed_worker,
            generator=generator,
        )
    return loaders, class_to_idx


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    progress_desc: str | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()

    def _predict(active_loader: DataLoader, description: str | None):
        probabilities, labels, sample_ids = [], [], []
        iterator = active_loader
        if description and tqdm is not None:
            iterator = tqdm(
                active_loader,
                total=len(active_loader),
                desc=description,
                unit='batch',
                dynamic_ncols=True,
                leave=True,
                mininterval=0.5,
            )
        for images, target, ids in iterator:
            logits = model(images.to(device, non_blocking=str(device).lower().startswith('cuda')))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.append(target.numpy())
            sample_ids.extend(ids)
        return np.concatenate(probabilities), np.concatenate(labels), sample_ids

    try:
        return _predict(loader, progress_desc)
    except RuntimeError as exc:
        message = str(exc).lower()
        windows_mapping_failure = os.name == 'nt' and any(marker in message for marker in (
            "couldn't open shared file mapping",
            'error code: <1455>',
            'paging file is too small',
        ))
        if not windows_mapping_failure or int(getattr(loader, 'num_workers', 0) or 0) == 0:
            raise

        # A worker process failed while placing a CPU tensor in Windows shared
        # memory. Repeat the deterministic evaluation from the beginning without
        # multiprocessing; this changes throughput only, not predictions.
        print(
            'Windows DataLoader shared-memory/pagefile exhaustion detected; '
            'retrying this evaluation with num_workers=0.'
        )
        fallback_loader = DataLoader(
            loader.dataset,
            batch_size=loader.batch_size,
            sampler=loader.sampler,
            num_workers=0,
            collate_fn=loader.collate_fn,
            pin_memory=loader.pin_memory,
            drop_last=loader.drop_last,
        )
        retry_desc = f'{progress_desc} [single-process retry]' if progress_desc else None
        return _predict(fallback_loader, retry_desc)


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray, class_names: list[str]) -> dict:
    y_pred = probabilities.argmax(axis=1)
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'macro_precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'macro_recall': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'weighted_f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
        'classification_report': classification_report(y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True),
    }
    try:
        one_hot = np.eye(len(class_names))[y_true]
        metrics['macro_roc_auc_ovr'] = roc_auc_score(one_hot, probabilities, average='macro', multi_class='ovr')
    except ValueError:
        metrics['macro_roc_auc_ovr'] = None
    return metrics


def train_classifier(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    class_to_idx: dict[str, int],
    output_dir: str | Path,
    device: str,
    epochs: int = 150,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int | None = 15,
    optimizer_name: str = 'AdamW',
    scheduler_factor: float = 0.5,
    scheduler_patience: int = 5,
    label_smoothing: float = 0.0,
    seed: int = 42,
    use_amp: bool | None = None,
    resume: bool = True,
) -> dict:
    """Train a classifier with crash-safe full-state resume support.

    ``best.pt`` remains the inference/evaluation checkpoint. ``last.pt`` is a
    full training-state checkpoint containing model, optimizer, scheduler,
    GradScaler, epoch, early-stopping state, history, and RNG state. A
    ``training_complete`` flag prevents a completed/early-stopped run from
    starting over when the notebook is rerun.
    """
    set_global_seed(seed)
    output_dir = ensure_dir(output_dir)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer_key = str(optimizer_name).strip().lower()
    if optimizer_key == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_key == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        raise ValueError(f'Unsupported classifier optimizer: {optimizer_name}. Use Adam or AdamW.')
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=float(scheduler_factor), patience=int(scheduler_patience)
    )
    amp_enabled = str(device).lower().startswith('cuda') if use_amp is None else bool(
        use_amp and str(device).lower().startswith('cuda')
    )
    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)

    best_path = output_dir / 'best.pt'
    last_path = output_dir / 'last.pt'
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    train_loader = loaders.get('train')
    val_loader = loaders.get('val')
    training_config = {
        'epochs': int(epochs),
        'learning_rate': float(learning_rate),
        'weight_decay': float(weight_decay),
        'patience': None if patience is None else int(patience),
        'optimizer_name': optimizer_key,
        'scheduler_factor': float(scheduler_factor),
        'scheduler_patience': int(scheduler_patience),
        'label_smoothing': float(label_smoothing),
        'seed': int(seed),
        'amp_enabled': bool(amp_enabled),
        # Protect resume from silently mixing a run trained with a different
        # batch/DataLoader configuration.
        'batch_size': int(getattr(train_loader, 'batch_size', 0) or 0),
        'train_num_workers': int(getattr(train_loader, 'num_workers', 0) or 0),
        'val_num_workers': int(getattr(val_loader, 'num_workers', 0) or 0),
        'train_prefetch_factor': (
            None if getattr(train_loader, 'prefetch_factor', None) is None
            else int(train_loader.prefetch_factor)
        ),
        'val_prefetch_factor': (
            None if getattr(val_loader, 'prefetch_factor', None) is None
            else int(val_loader.prefetch_factor)
        ),
    }

    def _loader_generator_states() -> dict:
        states = {}
        seen = set()
        for name, loader in loaders.items():
            generator = getattr(loader, 'generator', None)
            if generator is None or id(generator) in seen:
                continue
            seen.add(id(generator))
            try:
                states[name] = generator.get_state()
            except Exception:
                pass
        return states

    def _restore_loader_generator_states(states: dict | None) -> None:
        if not states:
            return
        restored = set()
        for name, state in states.items():
            loader = loaders.get(name)
            generator = getattr(loader, 'generator', None) if loader is not None else None
            if generator is None or id(generator) in restored:
                continue
            try:
                generator.set_state(state)
                restored.add(id(generator))
            except Exception:
                pass

    def _capture_rng_state() -> dict:
        state = {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(),
            'loader_generators': _loader_generator_states(),
        }
        if torch.cuda.is_available():
            state['torch_cuda'] = torch.cuda.get_rng_state_all()
        return state

    def _restore_rng_state(state: dict | None) -> None:
        if not state:
            return
        try:
            if state.get('python') is not None:
                random.setstate(state['python'])
            if state.get('numpy') is not None:
                np.random.set_state(state['numpy'])
            if state.get('torch_cpu') is not None:
                cpu_state = state['torch_cpu']
                if not isinstance(cpu_state, torch.Tensor):
                    cpu_state = torch.as_tensor(cpu_state, dtype=torch.uint8)
                cpu_state = cpu_state.detach().cpu().to(dtype=torch.uint8)
                torch.set_rng_state(cpu_state)
            if torch.cuda.is_available() and state.get('torch_cuda') is not None:
                cuda_states = []
                for cuda_state in state['torch_cuda']:
                    if not isinstance(cuda_state, torch.Tensor):
                        cuda_state = torch.as_tensor(cuda_state, dtype=torch.uint8)
                    cuda_states.append(cuda_state.detach().cpu().to(dtype=torch.uint8))
                torch.cuda.set_rng_state_all(cuda_states)
            _restore_loader_generator_states(state.get('loader_generators'))
        except Exception as exc:
            raise RuntimeError(f'Could not restore classifier RNG state from {last_path}: {exc}') from exc

    def _assert_compatible_checkpoint(checkpoint: dict) -> None:
        stored_classes = checkpoint.get('class_to_idx')
        if stored_classes is not None and dict(stored_classes) != dict(class_to_idx):
            raise RuntimeError(f'Classifier checkpoint class mapping does not match current data: {last_path}')
        stored = checkpoint.get('training_config') or {}
        for key in [
            'epochs', 'patience', 'optimizer_name', 'scheduler_patience',
            'seed', 'amp_enabled', 'batch_size', 'train_num_workers',
            'val_num_workers', 'train_prefetch_factor', 'val_prefetch_factor',
        ]:
            if key in stored and stored[key] != training_config[key]:
                raise RuntimeError(
                    f'Classifier checkpoint {key}={stored[key]!r} does not match current '
                    f'{key}={training_config[key]!r}: {last_path}'
                )
        for key in ['learning_rate', 'weight_decay', 'scheduler_factor', 'label_smoothing']:
            if key in stored and abs(float(stored[key]) - float(training_config[key])) > 1e-12:
                raise RuntimeError(
                    f'Classifier checkpoint {key}={stored[key]!r} does not match current '
                    f'{key}={training_config[key]!r}: {last_path}'
                )

    history = []
    best_metric = -np.inf
    bad_epochs = 0
    start_epoch = 1
    resume_action = 'new'
    training_complete = False
    stop_reason = None

    if resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if not isinstance(checkpoint, dict) or 'model_state' not in checkpoint:
            raise RuntimeError(f'Invalid classifier resume checkpoint: {last_path}')
        _assert_compatible_checkpoint(checkpoint)
        history = list(checkpoint.get('history') or [])
        best_metric = float(checkpoint.get('best_metric', checkpoint.get('val_macro_f1', -np.inf)))
        bad_epochs = int(checkpoint.get('bad_epochs', 0))
        completed_epoch = int(checkpoint.get('epoch', 0))
        training_complete = bool(checkpoint.get('training_complete', False))
        stop_reason = checkpoint.get('stop_reason')

        if training_complete:
            resume_action = 'reuse_completed'
            start_epoch = completed_epoch + 1
            print(
                f'Classifier run already completed at epoch {completed_epoch} '
                f'({stop_reason or "completed"}); reusing best.pt.'
            )
        else:
            required = ['optimizer_state', 'scheduler_state', 'scaler_state']
            missing = [key for key in required if key not in checkpoint]
            if missing:
                raise RuntimeError(
                    f'Classifier last.pt is not fully resumable; missing {missing}: {last_path}'
                )
            model.load_state_dict(checkpoint['model_state'])
            optimizer.load_state_dict(checkpoint['optimizer_state'])
            scheduler.load_state_dict(checkpoint['scheduler_state'])
            scaler.load_state_dict(checkpoint['scaler_state'])
            _restore_rng_state(checkpoint.get('rng_state'))
            start_epoch = completed_epoch + 1
            resume_action = 'resume'
            print(f'Resuming classifier from epoch {completed_epoch}; next epoch is {start_epoch}.')

    if resume_action != 'reuse_completed':
        # Keep historical epoch durations when resuming so elapsed/ETA reflect the whole run.
        historical_seconds = sum(float(row.get('seconds', 0.0) or 0.0) for row in history)
        session_started = time.perf_counter()

        def _format_duration(seconds: float) -> str:
            seconds = max(0, int(round(float(seconds))))
            hours, rem = divmod(seconds, 3600)
            minutes, secs = divmod(rem, 60)
            if hours:
                return f'{hours}h {minutes:02d}m {secs:02d}s'
            return f'{minutes}m {secs:02d}s'

        for epoch in range(start_epoch, epochs + 1):
            model.train()
            running_loss, correct, total = 0.0, 0, 0
            started = time.perf_counter()

            train_loader = loaders['train']
            train_iterator = train_loader
            if tqdm is not None:
                train_iterator = tqdm(
                    train_loader,
                    total=len(train_loader),
                    desc=f'Epoch {epoch}/{epochs} [train]',
                    unit='batch',
                    dynamic_ncols=True,
                    leave=True,
                    mininterval=0.5,
                )

            for images, target, _ in train_iterator:
                non_blocking = str(device).lower().startswith('cuda')
                images = images.to(device, non_blocking=non_blocking)
                target = target.to(device, non_blocking=non_blocking)
                optimizer.zero_grad(set_to_none=True)
                amp_context = torch.autocast(device_type='cuda') if amp_enabled else nullcontext()
                with amp_context:
                    logits = model(images)
                    loss = criterion(logits, target)
                if amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                running_loss += loss.item() * images.size(0)
                correct += (logits.argmax(1) == target).sum().item()
                total += images.size(0)

                if tqdm is not None and hasattr(train_iterator, 'set_postfix'):
                    gpu_mem_gb = (
                        torch.cuda.memory_reserved() / (1024 ** 3)
                        if torch.cuda.is_available() and str(device).lower().startswith('cuda')
                        else 0.0
                    )
                    train_iterator.set_postfix(
                        loss=f'{running_loss / max(total, 1):.4f}',
                        acc=f'{correct / max(total, 1):.4f}',
                        lr=f'{optimizer.param_groups[0]["lr"]:.2e}',
                        gpu_mem=f'{gpu_mem_gb:.2f}G',
                        refresh=False,
                    )

            val_prob, val_true, _ = predict_loader(
                model,
                loaders['val'],
                device,
                progress_desc=f'Epoch {epoch}/{epochs} [val]',
            )
            val_pred = val_prob.argmax(1)
            val_accuracy = accuracy_score(val_true, val_pred)
            val_f1 = f1_score(val_true, val_pred, average='macro', zero_division=0)
            val_loss = float(-np.mean(np.log(np.clip(val_prob[np.arange(len(val_true)), val_true], 1e-8, 1))))
            scheduler.step(val_loss)

            epoch_seconds = time.perf_counter() - started
            train_loss = running_loss / max(total, 1)
            train_accuracy = correct / max(total, 1)
            current_lr = optimizer.param_groups[0]['lr']

            record = {
                'epoch': epoch,
                'train_loss': train_loss,
                'train_accuracy': train_accuracy,
                'val_loss': val_loss,
                'val_accuracy': val_accuracy,
                'val_macro_f1': val_f1,
                'learning_rate': current_lr,
                'seconds': epoch_seconds,
            }
            history.append(record)

            improved = val_f1 > best_metric
            if improved:
                best_metric = val_f1
                bad_epochs = 0
                torch.save({
                    'model_state': model.state_dict(),
                    'class_to_idx': class_to_idx,
                    'epoch': epoch,
                    'val_macro_f1': val_f1,
                    'training_config': training_config,
                }, best_path)
            else:
                bad_epochs += 1

            early_stop = patience is not None and bad_epochs >= int(patience)
            reached_ceiling = epoch >= int(epochs)
            training_complete = bool(early_stop or reached_ceiling)
            stop_reason = 'early_stopping' if early_stop else ('epoch_ceiling' if reached_ceiling else None)

            total_elapsed = historical_seconds + (time.perf_counter() - session_started)
            completed_epochs = max(len(history), 1)
            average_epoch_seconds = total_elapsed / completed_epochs
            remaining_epochs = max(int(epochs) - int(epoch), 0)
            eta_seconds = average_epoch_seconds * remaining_epochs
            patience_text = (
                f'{bad_epochs}/{int(patience)}'
                if patience is not None
                else 'disabled'
            )
            improved_text = 'BEST' if improved else '-'

            print(
                f'Epoch {epoch}/{epochs} | '
                f'train_loss={train_loss:.4f} | '
                f'train_acc={train_accuracy:.4f} | '
                f'val_loss={val_loss:.4f} | '
                f'val_acc={val_accuracy:.4f} | '
                f'val_macro_f1={val_f1:.4f} | '
                f'best_f1={best_metric:.4f} {improved_text} | '
                f'lr={current_lr:.2e} | '
                f'patience={patience_text} | '
                f'epoch={_format_duration(epoch_seconds)} | '
                f'elapsed={_format_duration(total_elapsed)} | '
                f'ETA_to_ceiling={_format_duration(eta_seconds)}',
                flush=True,
            )

            # Write the full state AFTER each completed epoch. If the process is interrupted
            # later, this checkpoint resumes at the next epoch without restarting the run.
            torch.save({
                'checkpoint_format': 'instaham_classifier_resume_v1',
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'scaler_state': scaler.state_dict(),
                'class_to_idx': class_to_idx,
                'epoch': int(epoch),
                'best_metric': float(best_metric),
                'bad_epochs': int(bad_epochs),
                'history': history,
                'training_complete': training_complete,
                'stop_reason': stop_reason,
                'training_config': training_config,
                'rng_state': _capture_rng_state(),
            }, last_path)
            pd.DataFrame(history).to_csv(output_dir / 'history.csv', index=False)

            if early_stop:
                print(f'Early stopping at epoch {epoch}; best validation macro-F1={best_metric:.6f}.')
                break

    if not best_path.exists():
        raise FileNotFoundError(f'Classifier best checkpoint was not found: {best_path}')

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state'])
    test_prob, test_true, test_ids = predict_loader(model, loaders['test'], device, progress_desc='Final evaluation')
    metrics = classification_metrics(test_true, test_prob, class_names)
    predicted_index = test_prob.argmax(1)
    predictions = pd.DataFrame({
        'sample_id': test_ids,
        'true_index': test_true,
        'pred_index': predicted_index,
        'true_label': [class_names[int(index)] for index in test_true],
        'pred_label': [class_names[int(index)] for index in predicted_index],
        'confidence': test_prob.max(1),
    })
    for idx, name in enumerate(class_names):
        predictions[f'prob__{name}'] = test_prob[:, idx]
    predictions.to_csv(output_dir / 'test_predictions.csv', index=False)
    pd.DataFrame(history).to_csv(output_dir / 'history.csv', index=False)
    (output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    (output_dir / 'classes.json').write_text(json.dumps(class_to_idx, indent=2), encoding='utf-8')
    return {
        'metrics': metrics,
        'best_path': str(best_path),
        'last_path': str(last_path),
        'history': history,
        'resume_action': resume_action,
        'training_complete': bool(training_complete),
        'stop_reason': stop_reason,
    }

def build_corruption_transform(image_size: int, condition: str):
    base = build_transforms(image_size, train=False)

    def apply(image):
        image = image.convert('RGB')
        if condition == 'clean':
            changed = image
        elif condition == 'dark':
            changed = ImageEnhance.Brightness(image).enhance(0.65)
        elif condition == 'bright':
            changed = ImageEnhance.Brightness(image).enhance(1.35)
        elif condition == 'blur':
            changed = image.filter(ImageFilter.GaussianBlur(radius=1.5))
        elif condition == 'jpeg':
            buffer = BytesIO()
            image.save(buffer, format='JPEG', quality=45)
            buffer.seek(0)
            changed = Image.open(buffer).convert('RGB')
        else:
            raise ValueError(f'Unknown condition: {condition}')
        return base(changed)
    return apply


def make_evaluation_loader(
    frame: pd.DataFrame,
    label_col: str,
    class_to_idx: dict[str, int],
    batch_size: int,
    image_size: int,
    condition: str = 'clean',
    num_workers: int = 0,
    device: str = 'cpu',
    cache_dir: str | Path | None = None,
    cache_max_side: int | None = None,
    prefetch_factor: int = 4,
) -> DataLoader:
    dataset = ManifestImageDataset(
        frame.reset_index(drop=True), label_col, class_to_idx,
        build_corruption_transform(image_size, condition),
        cache_dir=cache_dir, cache_max_side=cache_max_side,
    )
    generator = torch.Generator().manual_seed(42)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=str(device).lower().startswith('cuda'),
        persistent_workers=num_workers > 0 and os.name != 'nt',
        prefetch_factor=int(prefetch_factor) if num_workers > 0 else None,
        worker_init_fn=_seed_worker,
        generator=generator,
    )


def evaluate_corruption_suite(
    model: nn.Module,
    test_frame: pd.DataFrame,
    label_col: str,
    class_to_idx: dict[str, int],
    batch_size: int,
    image_size: int,
    device: str,
    conditions: list[str] | None = None,
    num_workers: int = 0,
    cache_dir: str | Path | None = None,
    cache_max_side: int | None = None,
    prefetch_factor: int = 4,
) -> pd.DataFrame:
    conditions = conditions or ['clean', 'dark', 'bright', 'blur', 'jpeg']
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    rows = []
    for condition in conditions:
        loader = make_evaluation_loader(
            test_frame, label_col, class_to_idx, batch_size, image_size, condition,
            num_workers=num_workers, device=device, cache_dir=cache_dir,
            cache_max_side=cache_max_side, prefetch_factor=prefetch_factor,
        )
        probabilities, labels, _ = predict_loader(model, loader, device)
        metrics = classification_metrics(labels, probabilities, class_names)
        rows.append({
            'condition': condition,
            'n': len(labels),
            'accuracy': metrics['accuracy'],
            'macro_precision': metrics['macro_precision'],
            'macro_recall': metrics['macro_recall'],
            'macro_f1': metrics['macro_f1'],
            'weighted_f1': metrics['weighted_f1'],
            'macro_roc_auc_ovr': metrics.get('macro_roc_auc_ovr'),
        })
    output = pd.DataFrame(rows)
    clean_f1 = output.loc[output['condition'] == 'clean', 'macro_f1']
    baseline = float(clean_f1.iloc[0]) if len(clean_f1) else np.nan
    output['macro_f1_drop_from_clean'] = baseline - output['macro_f1']
    return output
