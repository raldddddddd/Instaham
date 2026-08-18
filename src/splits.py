from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


def assign_group_folds(
    df: pd.DataFrame,
    group_col: str,
    n_splits: int = 5,
    stratify_col: str | None = None,
    seed: int = 42,
) -> pd.Series:
    if df.empty:
        return pd.Series(dtype='int64')
    groups = df[group_col].fillna('').astype(str)
    unique_groups = groups.nunique()
    if unique_groups < 2:
        raise ValueError(f'Need at least 2 unique groups in {group_col}; found {unique_groups}.')
    n_splits = min(n_splits, unique_groups)
    fold = np.full(len(df), -1, dtype=int)

    if stratify_col and stratify_col in df.columns:
        y = df[stratify_col].fillna('missing').astype(str)
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(df, y, groups)
    else:
        splitter = GroupKFold(n_splits=n_splits)
        splits = splitter.split(df, groups=groups)

    for fold_id, (_, val_idx) in enumerate(splits):
        fold[val_idx] = fold_id
    return pd.Series(fold, index=df.index, name='fold')


def assign_regression_folds(
    df: pd.DataFrame,
    group_col: str,
    target_col: str,
    n_splits: int = 5,
    seed: int = 42,
    n_bins: int = 8,
) -> pd.Series:
    values = pd.to_numeric(df[target_col], errors='coerce')
    valid = values.notna()
    result = pd.Series(-1, index=df.index, dtype='int64')
    if valid.sum() == 0:
        return assign_group_folds(df, group_col, n_splits=n_splits, seed=seed)
    bins = pd.qcut(values[valid], q=min(n_bins, values[valid].nunique()), duplicates='drop').astype(str)
    temp = df.loc[valid].copy()
    temp['_target_bin'] = bins
    result.loc[valid] = assign_group_folds(temp, group_col, n_splits, '_target_bin', seed)
    if (~valid).any():
        missing = df.loc[~valid].copy()
        result.loc[~valid] = assign_group_folds(missing, group_col, min(n_splits, missing[group_col].nunique()), seed=seed)
    return result


def fixed_split_from_folds(folds: pd.Series, test_fold: int = 0, val_fold: int = 1) -> pd.Series:
    split = pd.Series('train', index=folds.index, dtype='object')
    split.loc[folds == val_fold] = 'val'
    split.loc[folds == test_fold] = 'test'
    return split


def assert_no_group_leakage(df: pd.DataFrame, group_col: str, split_col: str = 'split') -> None:
    counts = df.groupby(group_col)[split_col].nunique()
    leaking = counts[counts > 1]
    if not leaking.empty:
        raise AssertionError(f'{len(leaking)} groups appear in multiple splits. Examples: {leaking.head().to_dict()}')


def split_summary(df: pd.DataFrame, split_col: str = 'split', class_col: str | None = None) -> pd.DataFrame:
    if class_col and class_col in df.columns:
        return df.groupby([split_col, class_col]).size().rename('count').reset_index()
    return df.groupby(split_col).size().rename('count').reset_index()
