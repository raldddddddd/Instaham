from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, ParameterGrid
from xgboost import XGBRegressor

FEATURES = ['RA', 'LC', 'BL', 'BW', 'E']

DEFAULT_GRID = {
    'n_estimators': [300, 600],
    'learning_rate': [0.01, 0.03, 0.05],
    'max_depth': [3, 5],
    'min_child_weight': [1, 3],
    'subsample': [0.8],
    'colsample_bytree': [0.8, 1.0],
    'reg_alpha': [0.0, 0.1],
    'reg_lambda': [1.0, 2.0],
}


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(mean_squared_error(y_true, y_pred) ** 0.5),
        'r2': float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float('nan'),
    }


def _make_model(params: dict, random_state: int) -> XGBRegressor:
    return XGBRegressor(
        objective='reg:squarederror',
        eval_metric='mae',
        tree_method='hist',
        random_state=random_state,
        n_jobs=-1,
        **params,
    )


def grouped_cv_search(
    frame: pd.DataFrame,
    group_col: str,
    target_col: str = 'weight_kg',
    n_splits: int = 5,
    parameter_grid: dict | None = None,
    random_state: int = 42,
) -> tuple[dict, pd.DataFrame]:
    data = frame.dropna(subset=FEATURES + [target_col, group_col]).copy().reset_index(drop=True)
    groups = data[group_col].astype(str).to_numpy()
    n_splits = min(n_splits, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError('Need at least two unique groups for grouped cross-validation.')
    splitter = GroupKFold(n_splits=n_splits)
    records = []
    for params in ParameterGrid(parameter_grid or DEFAULT_GRID):
        fold_records = []
        for fold, (train_idx, val_idx) in enumerate(splitter.split(data, groups=groups)):
            model = _make_model(params, random_state + fold)
            model.fit(data.iloc[train_idx][FEATURES], data.iloc[train_idx][target_col], verbose=False)
            prediction = model.predict(data.iloc[val_idx][FEATURES])
            fold_records.append(regression_metrics(data.iloc[val_idx][target_col], prediction))
        records.append({
            **params,
            'mean_cv_mae': float(np.mean([row['mae'] for row in fold_records])),
            'std_cv_mae': float(np.std([row['mae'] for row in fold_records], ddof=1)) if len(fold_records) > 1 else 0.0,
            'mean_cv_rmse': float(np.mean([row['rmse'] for row in fold_records])),
            'mean_cv_r2': float(np.mean([row['r2'] for row in fold_records])),
        })
    results = pd.DataFrame(records).sort_values('mean_cv_mae').reset_index(drop=True)
    best = {key: results.iloc[0][key] for key in (parameter_grid or DEFAULT_GRID)}
    for key in ['n_estimators', 'max_depth', 'min_child_weight']:
        if key in best:
            best[key] = int(best[key])
    return best, results


def nested_grouped_cv_predictions(
    frame: pd.DataFrame,
    group_col: str,
    target_col: str = 'weight_kg',
    outer_splits: int = 5,
    inner_splits: int = 4,
    parameter_grid: dict | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    data = frame.dropna(subset=FEATURES + [target_col, group_col]).copy().reset_index(drop=True)
    groups = data[group_col].astype(str).to_numpy()
    outer_splits = min(outer_splits, len(np.unique(groups)))
    if outer_splits < 2:
        raise ValueError('Need at least two groups for nested grouped cross-validation.')
    outer = GroupKFold(n_splits=outer_splits)
    predictions = np.full(len(data), np.nan)
    fold_ids = np.full(len(data), -1)
    fold_rows = []
    parameter_rows = []
    for fold, (train_idx, val_idx) in enumerate(outer.split(data, groups=groups)):
        train = data.iloc[train_idx].copy()
        validation = data.iloc[val_idx].copy()
        usable_inner = min(inner_splits, train[group_col].astype(str).nunique())
        best_params, search = grouped_cv_search(
            train, group_col, target_col, usable_inner, parameter_grid, random_state + fold * 100,
        )
        model = _make_model(best_params, random_state + fold)
        model.fit(train[FEATURES], train[target_col], verbose=False)
        prediction = model.predict(validation[FEATURES])
        predictions[val_idx] = prediction
        fold_ids[val_idx] = fold
        metrics = regression_metrics(validation[target_col], prediction)
        fold_rows.append({'fold': fold, 'n': len(validation), **metrics})
        parameter_rows.append({'fold': fold, **best_params, 'inner_best_mae': float(search.iloc[0]['mean_cv_mae'])})
    output = data.copy()
    output['prediction'] = predictions
    output['fold'] = fold_ids
    fold_metrics = pd.DataFrame(fold_rows)
    parameter_choices = pd.DataFrame(parameter_rows)
    overall = regression_metrics(output[target_col], output['prediction'])
    overall.update({
        'fold_mae_mean': float(fold_metrics['mae'].mean()),
        'fold_mae_std': float(fold_metrics['mae'].std(ddof=1)) if len(fold_metrics) > 1 else 0.0,
        'fold_rmse_mean': float(fold_metrics['rmse'].mean()),
        'fold_r2_mean': float(fold_metrics['r2'].mean()),
    })
    return output, fold_metrics, overall


def grouped_oof_predictions(
    frame: pd.DataFrame,
    params: dict,
    group_col: str,
    target_col: str = 'weight_kg',
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict]:
    data = frame.dropna(subset=FEATURES + [target_col, group_col]).copy().reset_index(drop=True)
    groups = data[group_col].astype(str).to_numpy()
    n_splits = min(n_splits, len(np.unique(groups)))
    splitter = GroupKFold(n_splits=n_splits)
    predictions = np.full(len(data), np.nan)
    fold_ids = np.full(len(data), -1)
    for fold, (train_idx, val_idx) in enumerate(splitter.split(data, groups=groups)):
        model = _make_model(params, random_state + fold)
        model.fit(data.iloc[train_idx][FEATURES], data.iloc[train_idx][target_col], verbose=False)
        predictions[val_idx] = model.predict(data.iloc[val_idx][FEATURES])
        fold_ids[val_idx] = fold
    output = data.copy()
    output['prediction'] = predictions
    output['fold'] = fold_ids
    return output, regression_metrics(output[target_col], output['prediction'])


def train_final_model(frame: pd.DataFrame, params: dict, output_path: str | Path, target_col: str = 'weight_kg') -> XGBRegressor:
    data = frame.dropna(subset=FEATURES + [target_col]).copy()
    model = _make_model(params, 42)
    model.fit(data[FEATURES], data[target_col], verbose=False)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(target))
    target.with_suffix('.metadata.json').write_text(json.dumps({'features': FEATURES, 'params': params, 'target': target_col}, indent=2), encoding='utf-8')
    return model
