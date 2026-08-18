from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def write_run_manifest(output_path, *, task, model, seed, config, dataset_manifest=None, notes=None):
    record = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'task': task,
        'model': model,
        'seed': int(seed),
        'config': config,
        'dataset_manifest': str(dataset_manifest) if dataset_manifest else None,
        'notes': notes or [],
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, default=str), encoding='utf-8')
    return record
