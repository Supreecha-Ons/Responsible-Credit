from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


def _safe_rate(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def _manual_group_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, sensitive_values: pd.Series
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for group in sorted(sensitive_values.astype(str).unique()):
        mask = sensitive_values.astype(str) == group
        yt = y_true[mask.to_numpy()]
        yp = y_pred[mask.to_numpy()]
        tp = float(((yt == 1) & (yp == 1)).sum())
        tn = float(((yt == 0) & (yp == 0)).sum())
        fp = float(((yt == 0) & (yp == 1)).sum())
        fn = float(((yt == 1) & (yp == 0)).sum())
        rows[group] = {
            "count": int(mask.sum()),
            "selection_rate": float(yp.mean()) if len(yp) else 0.0,
            "accuracy": float(accuracy_score(yt, yp)) if len(yp) else 0.0,
            "true_positive_rate": _safe_rate(tp, tp + fn),
            "false_positive_rate": _safe_rate(fp, fp + tn),
            "false_negative_rate": _safe_rate(fn, fn + tp),
        }
    return rows


def _disparities(group_rows: dict[str, Any]) -> dict[str, float]:
    tracked = [
        "selection_rate",
        "accuracy",
        "true_positive_rate",
        "false_positive_rate",
        "false_negative_rate",
    ]
    result = {}
    for metric in tracked:
        values = [float(row[metric]) for row in group_rows.values()]
        result[f"{metric}_max_difference"] = float(max(values) - min(values)) if values else 0.0
    return result


def compute_fairness_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    sensitive_frame: pd.DataFrame,
) -> dict[str, Any]:
    y_true_array = np.asarray(y_true).astype(int)
    y_pred_array = np.asarray(y_pred).astype(int)

    report: dict[str, Any] = {
        "positive_label_meaning": "predicted bad credit / decline risk flag",
        "sensitive_features": {},
    }

    for column in sensitive_frame.columns:
        group_rows = _manual_group_metrics(y_true_array, y_pred_array, sensitive_frame[column])
        report["sensitive_features"][column] = {
            "groups": group_rows,
            "disparities": _disparities(group_rows),
        }

    try:
        from fairlearn.metrics import MetricFrame, false_negative_rate, false_positive_rate, selection_rate

        for column in sensitive_frame.columns:
            metric_frame = MetricFrame(
                metrics={
                    "selection_rate": selection_rate,
                    "false_positive_rate": false_positive_rate,
                    "false_negative_rate": false_negative_rate,
                    "accuracy": accuracy_score,
                },
                y_true=y_true_array,
                y_pred=y_pred_array,
                sensitive_features=sensitive_frame[column],
            )
            report["sensitive_features"][column]["fairlearn_available"] = True
            report["sensitive_features"][column]["fairlearn_overall"] = {
                key: float(value) for key, value in metric_frame.overall.items()
            }
    except Exception as exc:
        report["fairlearn_fallback_reason"] = str(exc)

    return report
