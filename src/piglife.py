from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

_IMAGE_CODE_RE = re.compile(r's(1[12]\d{2})')
_FOUR_DIGIT_RE = re.compile(r'(?<!\d)(\d{4})(?!\d)')

_MANIFEST_COLUMNS = [
    'sample_id',
    'annotation_key',
    'dataset',
    'image_id',
    'image_path',
    'file_name',
    'width',
    'height',
    'instance_count',
    'sequence_id',
    'source_group',
    'original_split',
    'codes',
    'growth_stage',
    'vision_condition',
    'environment_condition',
    'animal_condition',
    'image_code',
    'image_description',
    'is_rgb',
    'is_ir',
    'view_group',
    'has_partial_challenge',
    'has_overlap_challenge',
    'has_rotation_challenge',
    'has_distortion_challenge',
]


def load_name_dictionary(names_dir: str | Path | None) -> dict[int, str]:
    mapping: dict[int, str] = {}
    if not names_dir:
        return mapping
    root = Path(names_dir)
    dictionary = root / 'Dictionary.csv'
    if dictionary.exists():
        frame = pd.read_csv(dictionary)
        mapping.update({int(row.ID): str(row.Category).strip() for row in frame.itertuples()})
    else:
        for csv_path in root.glob('*_list.csv'):
            frame = pd.read_csv(csv_path)
            id_col = frame.columns[0]
            desc_col = frame.columns[1]
            for _, row in frame.iterrows():
                if pd.notna(row[id_col]):
                    mapping[int(row[id_col])] = str(row[desc_col]).strip()
    return mapping


def sequence_id_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    return stem.rsplit('-', 1)[0] if '-' in stem else stem


def decode_filename(filename: str, dictionary: dict[int, str] | None = None) -> dict:
    stem = Path(filename).stem
    codes = [int(value) for value in _FOUR_DIGIT_RE.findall(stem)]
    image_match = _IMAGE_CODE_RE.search(stem)
    image_code = int(image_match.group(1)) if image_match else None
    desc = (dictionary or {}).get(image_code, '') if image_code else ''
    is_rgb = bool(image_code and 1100 <= image_code < 1200)
    is_ir = bool(image_code and 1200 <= image_code < 1300)
    if image_code in {1132, 1120}:
        view_group = 'top'
    elif image_code in {1110, 1111, 1112, 1113, 1121, 1130, 1131}:
        view_group = 'non_top'
    else:
        view_group = 'unknown'
    descriptions = [(dictionary or {}).get(code, '') for code in codes]
    def first_description(low, high):
        return next((description for code, description in zip(codes, descriptions) if low <= code < high), '')
    return {
        'sequence_id': sequence_id_from_filename(filename),
        'codes': codes,
        'growth_stage': first_description(1000, 1100),
        'vision_condition': first_description(2000, 3000),
        'environment_condition': first_description(3000, 4000),
        'animal_condition': first_description(4000, 5000),
        'image_code': image_code,
        'image_description': desc,
        'is_rgb': is_rgb,
        'is_ir': is_ir,
        'view_group': view_group,
        'has_partial_challenge': 2306 in codes,
        'has_overlap_challenge': 2301 in codes,
        'has_rotation_challenge': 2304 in codes,
        'has_distortion_challenge': 2305 in codes,
    }


def _index_images(image_roots: list[str | Path]) -> dict[str, str]:
    index: dict[str, str] = {}
    for root_value in image_roots:
        root = Path(root_value)
        if not root.exists():
            continue
        for path in root.rglob('*'):
            if path.is_file():
                index.setdefault(path.name, str(path.resolve()))
    return index


def build_piglife_manifest(
    json_paths: list[str | Path],
    image_roots: list[str | Path],
    names_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, list[dict]], dict[str, dict]]:
    dictionary = load_name_dictionary(names_dir)
    image_index = _index_images(image_roots)
    unique_images: dict[str, dict] = {}
    annotations: dict[str, list[dict]] = defaultdict(list)
    original_split: dict[str, str] = {}

    for json_path_value in json_paths:
        json_path = Path(json_path_value)
        if not json_path.exists():
            continue
        with json_path.open('r', encoding='utf-8') as handle:
            data = json.load(handle)
        split_name = 'test' if 'test' in json_path.stem.lower() else 'train'
        for image in data.get('images', []):
            key = f"{split_name}:{int(image['id'])}"
            unique_images.setdefault(key, image)
            original_split.setdefault(key, split_name)
        for ann in data.get('annotations', []):
            key = f"{split_name}:{int(ann['image_id'])}"
            annotations[key].append(ann)

    rows: list[dict] = []
    for annotation_key, image in unique_images.items():
        image_id = int(image['id'])
        basename = Path(image['file_name']).name
        decoded = decode_filename(basename, dictionary)
        local_path = image_index.get(basename, '')
        rows.append({
            'sample_id': f'piglife::{annotation_key}',
            'annotation_key': annotation_key,
            'dataset': 'piglife',
            'image_id': image_id,
            'image_path': local_path,
            'file_name': basename,
            'width': int(image.get('width', 0)),
            'height': int(image.get('height', 0)),
            'instance_count': len(annotations.get(annotation_key, [])),
            'sequence_id': decoded['sequence_id'],
            'source_group': f"piglife::{decoded['sequence_id']}",
            'original_split': original_split.get(annotation_key, ''),
            **{k: v for k, v in decoded.items() if k != 'sequence_id'},
        })

    # Supplying the schema keeps an empty manifest usable by audit notebooks when
    # a dataset has not been downloaded (and avoids sorting a column-less frame).
    df = pd.DataFrame(rows, columns=_MANIFEST_COLUMNS)
    if not df.empty:
        df = df.sort_values(['sequence_id', 'file_name']).reset_index(drop=True)
    return df, dict(annotations), unique_images
