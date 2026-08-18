from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def find_project_root(start: str | Path | None = None) -> Path:
    """Find the project root by locating configs/project.yaml."""
    candidates: list[Path] = []
    if start is not None:
        candidates.append(Path(start).expanduser().resolve())
    candidates.extend([Path.cwd().resolve(), Path('/content/drive/MyDrive/INSTAHAM-training')])

    for candidate in candidates:
        for path in [candidate, *candidate.parents]:
            if (path / 'configs' / 'project.yaml').exists():
                return path
    raise FileNotFoundError(
        'Could not find configs/project.yaml. Set PROJECT_ROOT to the extracted project folder.'
    )


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open('r', encoding='utf-8') as handle:
        data = yaml.safe_load(handle)
    return data or {}


def load_project_config(project_root: str | Path | None = None) -> tuple[Path, dict[str, Any]]:
    root = find_project_root(project_root)
    cfg = load_yaml(root / 'configs' / 'project.yaml')
    return root, cfg


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()
