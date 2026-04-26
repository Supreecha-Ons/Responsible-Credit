from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import pandas as pd

from .config import DEFAULT_APPROVE_CUTOFF, DEFAULT_DECLINE_CUTOFF, MODEL_PATH
from .explainability import explain_prediction, fallback_explanation
from .training import train_model_package


class CreditRiskModelService:
    def __init__(self) -> None:
        self.model_package = self._load_or_train()

    def _load_or_train(self) -> dict[str, Any]:
        if MODEL_PATH.exists():
            return joblib.load(MODEL_PATH)
        return train_model_package()

    @property
    def pipeline(self) -> Any:
        return self.model_package["pipeline"]

    def metadata(self) -> dict[str, Any]:
        return {
            "model_version": self.model_package["model_version"],
            "trained_at": self.model_package["trained_at"],
            "model_name": self.model_package["model_name"],
            "dataset": self.model_package["dataset"],
            "feature_schema": self.model_package["feature_schema"],
            "model_feature_columns": self.model_package["feature_columns"],
            "sensitive_review_columns_excluded_from_model": self.model_package.get(
                "sensitive_review_columns_excluded_from_model", []
            ),
            "default_approve_cutoff": DEFAULT_APPROVE_CUTOFF,
            "default_decline_cutoff": DEFAULT_DECLINE_CUTOFF,
            "sample_applicants": self.model_package["sample_applicants"],
        }

    def metrics(self) -> dict[str, Any]:
        return {
            "model_name": self.model_package["model_name"],
            "best_metrics": self.model_package["best_metrics"],
            "model_results": self.model_package["model_results"],
            "threshold_table": self.model_package["threshold_table"],
            "fairness": self.model_package["fairness"],
            "monitoring_baseline": self.model_package.get("monitoring_baseline", {}),
        }

    def predict(self, applicant: dict[str, Any], decline_threshold: float = DEFAULT_DECLINE_CUTOFF) -> dict[str, Any]:
        X = pd.DataFrame([applicant])[self.model_package["feature_columns"]]
        probability = float(self.pipeline.predict_proba(X)[:, 1][0])
        if probability < DEFAULT_APPROVE_CUTOFF:
            risk_band = "low"
            decision = "approve"
        elif probability <= decline_threshold:
            risk_band = "medium"
            decision = "manual_review"
        else:
            risk_band = "high"
            decision = "decline"

        reasons = fallback_explanation(self.model_package, applicant, top_n=3)["top_contributions"]
        return {
            "probability_bad_credit": probability,
            "risk_band": risk_band,
            "decision": decision,
            "threshold_used": decline_threshold,
            "top_reason_codes": reasons,
        }

    def batch_predict(
        self, applicants: list[dict[str, Any]], decline_threshold: float = DEFAULT_DECLINE_CUTOFF
    ) -> list[dict[str, Any]]:
        return [self.predict(applicant, decline_threshold) for applicant in applicants]

    def explain(self, applicant: dict[str, Any], top_n: int = 8) -> dict[str, Any]:
        explanation = explain_prediction(self.model_package, applicant, top_n=top_n)
        prediction = self.predict(applicant)
        return {"prediction": prediction, **explanation}


@lru_cache(maxsize=1)
def get_model_service() -> CreditRiskModelService:
    return CreditRiskModelService()
