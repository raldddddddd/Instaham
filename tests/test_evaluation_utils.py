import numpy as np
import pandas as pd

from src.evaluation import classifier_safety_metrics, threshold_safety_table, regression_fold_metrics
from src.yolo_evaluation import union_iou


def test_safety_metrics():
    frame = pd.DataFrame({
        'true_label': ['dorsal_valid', 'health_only', 'reject'],
        'pred_label': ['dorsal_valid', 'dorsal_valid', 'reject'],
        'confidence': [0.9, 0.8, 0.7],
    })
    metrics = classifier_safety_metrics(frame)
    assert metrics['false_weight_accept_count'] == 1
    assert metrics['false_weight_accept_rate'] == 0.5
    assert len(threshold_safety_table(frame, [0.5, 0.85])) == 2


def test_union_iou():
    a = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    b = np.array([[1, 0], [0, 0]], dtype=np.uint8)
    assert union_iou(a, b) == 0.5


def test_fold_metrics():
    frame = pd.DataFrame({'fold': [0, 0, 1, 1], 'weight_kg': [10, 20, 30, 40], 'prediction': [11, 19, 31, 39]})
    output = regression_fold_metrics(frame)
    assert len(output) == 2
    assert np.isclose(output['mae'].mean(), 1.0)
