from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def read_json_if_exists(path: str | Path) -> dict:
    target = Path(path)
    if not target.exists():
        return {}
    return json.loads(target.read_text(encoding='utf-8'))


def collect_classification_results(root: str | Path) -> pd.DataFrame:
    rows = []
    for metrics_path in Path(root).rglob('metrics.json'):
        metrics = read_json_if_exists(metrics_path)
        rows.append({'run_dir': str(metrics_path.parent), **{k: v for k, v in metrics.items() if not isinstance(v, (dict, list))}})
    return pd.DataFrame(rows)
