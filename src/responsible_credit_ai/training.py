from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ARTIFACT_DIR, DEFAULT_DECLINE_CUTOFF, FEATURE_SCHEMA_PATH, METRICS_PATH, MODEL_PATH, RANDOM_STATE
from .dataset import (
    CATEGORICAL_FEATURES,
    FAIRNESS_COLUMNS,
    FEATURE_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    get_feature_schema,
    load_credit_data,
    sample_applicants,
)
from .fairness import compute_fairness_metrics
from .storage import monitoring_baseline


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _one_hot_encoder()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0.0,
    )


def _candidate_models() -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=160,
            l2_regularization=0.05,
            random_state=RANDOM_STATE,
        ),
    }


def _classification_metrics(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "confusion_matrix": {
            "true_good_pred_good": int(cm[0, 0]),
            "true_good_pred_bad": int(cm[0, 1]),
            "true_bad_pred_good": int(cm[1, 0]),
            "true_bad_pred_bad": int(cm[1, 1]),
        },
    }


def _threshold_table(y_true: pd.Series, y_prob: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for threshold in [0.25, 0.35, 0.5, 0.65, 0.75]:
        y_pred = (y_prob >= threshold).astype(int)
        rows.append(
            {
                "threshold": threshold,
                "flagged_rate": float(y_pred.mean()),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            }
        )
    return rows


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def train_model_package(
    artifact_dir: Path = ARTIFACT_DIR,
    persist: bool = True,
) -> dict[str, Any]:
    data, dataset_metadata = load_credit_data()
    X = data[MODEL_FEATURE_COLUMNS].copy()
    y = data["bad_credit"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    model_results: dict[str, Any] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    for model_name, estimator in _candidate_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocess", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        model_results[model_name] = _classification_metrics(y_test, probabilities)
        fitted_pipelines[model_name] = pipeline

    best_model_name = max(model_results, key=lambda name: model_results[name]["roc_auc"])
    best_pipeline = fitted_pipelines[best_model_name]
    best_probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    default_predictions = (best_probabilities >= 0.5).astype(int)

    fairness_frame = data.loc[X_test.index, FAIRNESS_COLUMNS].copy()
    fairness_report = compute_fairness_metrics(y_test, default_predictions, fairness_frame)
    preprocessed_background = best_pipeline.named_steps["preprocess"].transform(
        X_train.sample(min(100, len(X_train)), random_state=RANDOM_STATE)
    )
    baseline_values = {}
    for column in MODEL_FEATURE_COLUMNS:
        if column in NUMERIC_FEATURES:
            baseline_values[column] = float(X_train[column].median())
        else:
            baseline_values[column] = int(X_train[column].mode(dropna=True).iloc[0])

    package = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "model_version": "0.1.0",
        "dataset": dataset_metadata,
        "input_feature_columns": FEATURE_COLUMNS,
        "feature_columns": MODEL_FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "sensitive_review_columns_excluded_from_model": dataset_metadata[
            "sensitive_review_columns_excluded_from_model"
        ],
        "feature_schema": get_feature_schema(),
        "model_name": best_model_name,
        "pipeline": best_pipeline,
        "model_results": model_results,
        "best_metrics": model_results[best_model_name],
        "threshold_table": _threshold_table(y_test, best_probabilities),
        "monitoring_baseline": monitoring_baseline(
            X_test.to_dict(orient="records"),
            best_probabilities.tolist(),
        ),
        "decline_threshold": DEFAULT_DECLINE_CUTOFF,
        "fairness": fairness_report,
        "sample_applicants": sample_applicants(),
        "background_records": X_train.sample(min(100, len(X_train)), random_state=RANDOM_STATE).to_dict(
            orient="records"
        ),
        "preprocessed_background": preprocessed_background,
        "baseline_values": baseline_values,
    }

    if persist:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(package, artifact_dir / MODEL_PATH.name)
        (artifact_dir / METRICS_PATH.name).write_text(
            json.dumps(_to_jsonable({k: v for k, v in package.items() if k != "pipeline"}), indent=2),
            encoding="utf-8",
        )
        (artifact_dir / FEATURE_SCHEMA_PATH.name).write_text(
            json.dumps(get_feature_schema(), indent=2),
            encoding="utf-8",
        )

    return package


def main() -> None:
    package = train_model_package()
    print(
        f"Trained {package['model_name']} with ROC-AUC "
        f"{package['best_metrics']['roc_auc']:.3f}; artifacts written to {ARTIFACT_DIR}"
    )


if __name__ == "__main__":
    main()
