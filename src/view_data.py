from __future__ import annotations

import pandas as pd

VALID_VIEW_LABELS = {'dorsal_valid', 'health_only', 'reject'}
VIEW_LABEL_ALIASES = {'dorsal_only': 'dorsal_valid'}


def build_view_annotation_queue(
    pigrgb: pd.DataFrame,
    piglife: pd.DataFrame,
    health: pd.DataFrame,
    porac: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []

    for row in pigrgb.itertuples():
        rows.append({
            'sample_id': row.sample_id,
            'dataset': 'pigrgb',
            'image_path': row.image_path,
            'source_group': row.source_group,
            'suggested_view_label': 'dorsal_valid',
            'suggestion_reason': 'Fixed overhead PIGRGB acquisition; manually reject cropped/occluded/posture-invalid cases.',
            'view_label': '',
            'approved': False,
            'notes': '',
        })

    for row in piglife.itertuples():
        if getattr(row, 'is_ir', False):
            suggestion, reason = 'reject', 'Infrared image; study is RGB-only.'
        elif getattr(row, 'instance_count', 0) != 1:
            suggestion, reason = 'reject', 'Multiple or zero pig instances.'
        elif getattr(row, 'has_partial_challenge', False):
            suggestion, reason = 'reject', 'Filename metadata indicates partial visibility.'
        elif getattr(row, 'view_group', '') == 'top':
            suggestion, reason = 'dorsal_valid', 'RGB top/ceiling view with one annotated pig.'
        elif getattr(row, 'view_group', '') == 'non_top':
            suggestion, reason = 'health_only', 'Non-top RGB view.'
        else:
            suggestion, reason = '', 'Unknown view metadata; manual review required.'
        rows.append({
            'sample_id': row.sample_id,
            'dataset': 'piglife',
            'image_path': row.image_path,
            'source_group': row.source_group,
            'suggested_view_label': suggestion,
            'suggestion_reason': reason,
            'view_label': '',
            'approved': False,
            'notes': '',
        })

    for row in health.itertuples():
        rows.append({
            'sample_id': row.sample_id,
            'dataset': 'health',
            'image_path': row.image_path,
            'source_group': row.source_group,
            'suggested_view_label': 'health_only',
            'suggestion_reason': 'Health dataset includes close-ups and supplementary views; verify manually.',
            'view_label': '',
            'approved': False,
            'notes': '',
        })

    for row in porac.itertuples():
        rows.append({
            'sample_id': row.sample_id,
            'dataset': 'porac',
            'image_path': row.image_path,
            'source_group': row.source_group,
            'suggested_view_label': '',
            'suggestion_reason': 'Local image requires manual view and quality review.',
            'view_label': getattr(row, 'view_label', ''),
            'approved': False,
            'notes': '',
        })

    return pd.DataFrame(rows).drop_duplicates('sample_id').reset_index(drop=True)


def validate_view_annotations(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = {'approved', 'view_label'}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f'View annotations are missing required columns: {sorted(missing_columns)}')

    approved_mask = (
        df['approved']
        .fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({'true', '1', 'yes'})
    )
    approved = df.loc[approved_mask].copy()
    approved['view_label'] = (
        approved['view_label']
        .fillna('')
        .astype(str)
        .str.strip()
        .str.lower()
        .replace(VIEW_LABEL_ALIASES)
    )

    missing_labels = approved['view_label'].eq('')
    if missing_labels.any():
        raise ValueError(
            f'{int(missing_labels.sum())} approved rows have no view_label. '
            'Label them or set approved=False.'
        )
    invalid = approved[~approved['view_label'].isin(VALID_VIEW_LABELS)]
    if not invalid.empty:
        raise ValueError(f'Approved rows contain invalid labels: {invalid.view_label.value_counts().to_dict()}')
    return approved
