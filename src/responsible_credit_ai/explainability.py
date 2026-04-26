from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from .dataset import FEATURE_COLUMNS, FEATURE_LABELS


def _raw_feature_name(transformed_name: str, feature_columns: list[str]) -> str:
    stripped = transformed_name.split("__", 1)[-1]
    for feature in sorted(feature_columns, key=len, reverse=True):
        if stripped == feature or stripped.startswith(f"{feature}_"):
            return feature
    return stripped


def _aggregate_contributions(
    transformed_names: list[str],
    contributions: np.ndarray,
    applicant: dict[str, Any],
    top_n: int,
    method: str,
    feature_columns: list[str],
) -> dict[str, Any]:
    grouped: dict[str, float] = defaultdict(float)
    for name, contribution in zip(transformed_names, contributions):
        grouped[_raw_feature_name(name, feature_columns)] += float(contribution)

    rows = []
    for feature, contribution in sorted(grouped.items(), key=lambda item: abs(item[1]), reverse=True)[:top_n]:
        rows.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS.get(feature, feature),
                "current_value": applicant.get(feature),
                "contribution": contribution,
                "direction": "increases_bad_credit_risk" if contribution >= 0 else "decreases_bad_credit_risk",
            }
        )
    return {"method": method, "top_contributions": rows}


def explain_prediction(
    model_package: dict[str, Any],
    applicant: dict[str, Any],
    top_n: int = 8,
) -> dict[str, Any]:
    pipeline = model_package["pipeline"]
    feature_columns = model_package.get("feature_columns", FEATURE_COLUMNS)
    X = pd.DataFrame([applicant])[feature_columns]
    preprocess = pipeline.named_steps["preprocess"]
    estimator = pipeline.named_steps["model"]
    transformed = preprocess.transform(X)
    transformed_names = list(preprocess.get_feature_names_out())

    try:
        import shap

        background = model_package.get("preprocessed_background")
        if hasattr(estimator, "feature_importances_"):
            explainer = shap.TreeExplainer(estimator)
            raw_values = explainer.shap_values(transformed)
        else:
            explainer = shap.LinearExplainer(estimator, background)
            raw_values = explainer.shap_values(transformed)

        if isinstance(raw_values, list):
            values = raw_values[1][0]
        else:
            values_array = np.asarray(raw_values)
            if values_array.ndim == 3:
                values = values_array[0, :, -1]
            elif values_array.ndim == 2:
                values = values_array[0]
            else:
                values = values_array.reshape(-1)
        return _aggregate_contributions(transformed_names, values, applicant, top_n, "shap", feature_columns)
    except Exception as exc:
        fallback = fallback_explanation(model_package, applicant, top_n)
        fallback["fallback_reason"] = str(exc)
        return fallback


def fallback_explanation(
    model_package: dict[str, Any],
    applicant: dict[str, Any],
    top_n: int = 8,
) -> dict[str, Any]:
    pipeline = model_package["pipeline"]
    feature_columns = model_package.get("feature_columns", FEATURE_COLUMNS)
    baseline_values = model_package.get("baseline_values") or _baseline_from_records(model_package)
    original_probability = float(
        pipeline.predict_proba(pd.DataFrame([applicant])[feature_columns])[:, 1][0]
    )

    rows = []
    for feature in feature_columns:
        baseline_value = baseline_values.get(feature)
        if baseline_value is None or applicant.get(feature) == baseline_value:
            contribution = 0.0
        else:
            counterfactual = dict(applicant)
            counterfactual[feature] = baseline_value
            counterfactual_probability = float(
                pipeline.predict_proba(pd.DataFrame([counterfactual])[feature_columns])[:, 1][0]
            )
            contribution = original_probability - counterfactual_probability

        rows.append(
            {
                "feature": feature,
                "label": FEATURE_LABELS.get(feature, feature),
                "current_value": applicant.get(feature),
                "baseline_value": baseline_value,
                "contribution": contribution,
                "direction": "increases_bad_credit_risk" if contribution >= 0 else "decreases_bad_credit_risk",
            }
        )

    rows = sorted(rows, key=lambda row: abs(row["contribution"]), reverse=True)[:top_n]
    return {"method": "baseline_sensitivity_fallback", "top_contributions": rows}


def _baseline_from_records(model_package: dict[str, Any]) -> dict[str, Any]:
    records = model_package.get("background_records") or []
    if not records:
        return {}
    frame = pd.DataFrame(records)
    baseline = {}
    for feature in model_package.get("feature_columns", FEATURE_COLUMNS):
        if pd.api.types.is_numeric_dtype(frame[feature]):
            baseline[feature] = float(frame[feature].median())
        else:
            baseline[feature] = frame[feature].mode(dropna=True).iloc[0]
    return baseline
