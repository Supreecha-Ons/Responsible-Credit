from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DB_PATH


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def age_group(age: int) -> str:
    if age < 25:
        return "under_25"
    if age < 45:
        return "25_to_44"
    if age < 65:
        return "45_to_64"
    return "65_plus"


def amount_bucket(amount: int) -> str:
    if amount < 1000:
        return "under_1000"
    if amount < 2500:
        return "1000_to_2499"
    if amount < 5000:
        return "2500_to_4999"
    if amount < 10000:
        return "5000_to_9999"
    return "10000_plus"


def duration_bucket(duration_months: int) -> str:
    if duration_months <= 12:
        return "up_to_12"
    if duration_months <= 24:
        return "13_to_24"
    if duration_months <= 36:
        return "25_to_36"
    return "37_plus"


def probability_bucket(probability: float) -> str:
    if probability < 0.2:
        return "0.00_to_0.19"
    if probability < 0.4:
        return "0.20_to_0.39"
    if probability < 0.6:
        return "0.40_to_0.59"
    if probability < 0.8:
        return "0.60_to_0.79"
    return "0.80_to_1.00"


def risk_decision_from_probability(probability: float, decline_threshold: float) -> tuple[str, str]:
    if probability < 0.35:
        return "low", "approve"
    if probability <= decline_threshold:
        return "medium", "manual_review"
    return "high", "decline"


def distribution(values: list[str]) -> dict[str, Any]:
    counts = Counter(values)
    total = sum(counts.values())
    return {
        "counts": dict(sorted(counts.items())),
        "rates": {key: (value / total if total else 0.0) for key, value in sorted(counts.items())},
    }


def compare_rates(current: dict[str, float], baseline: dict[str, float]) -> dict[str, float]:
    keys = sorted(set(current) | set(baseline))
    return {key: current.get(key, 0.0) - baseline.get(key, 0.0) for key in keys}


def monitoring_baseline(records: list[dict[str, Any]], probabilities: list[float]) -> dict[str, Any]:
    decisions: list[str] = []
    risk_bands: list[str] = []
    probability_buckets: list[str] = []
    amount_buckets: list[str] = []
    duration_buckets: list[str] = []

    for record, probability in zip(records, probabilities):
        risk_band, decision = risk_decision_from_probability(float(probability), 0.65)
        decisions.append(decision)
        risk_bands.append(risk_band)
        probability_buckets.append(probability_bucket(float(probability)))
        amount_buckets.append(amount_bucket(int(record["amount"])))
        duration_buckets.append(duration_bucket(int(record["duration_months"])))

    return {
        "count": len(records),
        "decision_mix": distribution(decisions),
        "risk_band_mix": distribution(risk_bands),
        "probability_buckets": distribution(probability_buckets),
        "amount_buckets": distribution(amount_buckets),
        "duration_buckets": distribution(duration_buckets),
    }


class CreditAIStorage:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def init_db(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS prediction_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    probability_bad_credit REAL NOT NULL,
                    decision TEXT NOT NULL,
                    risk_band TEXT NOT NULL,
                    threshold_used REAL NOT NULL,
                    age_group TEXT NOT NULL,
                    foreign_worker_group TEXT NOT NULL,
                    amount_bucket TEXT NOT NULL,
                    duration_bucket TEXT NOT NULL,
                    purpose INTEGER NOT NULL,
                    reason_codes_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    roc_auc REAL,
                    metrics_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS review_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    prediction_id INTEGER,
                    reviewer TEXT NOT NULL,
                    status TEXT NOT NULL,
                    note TEXT NOT NULL,
                    FOREIGN KEY(prediction_id) REFERENCES prediction_events(id)
                );
                """
            )

    def log_model_run(self, metrics: dict[str, Any]) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO model_runs (
                    created_at, model_name, model_version, roc_auc, metrics_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    utc_now(),
                    metrics["model_name"],
                    metrics.get("model_version", "0.1.0"),
                    metrics.get("best_metrics", {}).get("roc_auc"),
                    json.dumps(metrics, sort_keys=True),
                ),
            )
            return int(cursor.lastrowid)

    def log_prediction(
        self,
        applicant: dict[str, Any],
        prediction: dict[str, Any],
        model_name: str,
        model_version: str,
    ) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO prediction_events (
                    created_at, model_name, model_version, probability_bad_credit,
                    decision, risk_band, threshold_used, age_group, foreign_worker_group,
                    amount_bucket, duration_bucket, purpose, reason_codes_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utc_now(),
                    model_name,
                    model_version,
                    prediction["probability_bad_credit"],
                    prediction["decision"],
                    prediction["risk_band"],
                    prediction["threshold_used"],
                    age_group(int(applicant["age"])),
                    f"foreign_worker_code_{int(applicant['foreign_worker'])}",
                    amount_bucket(int(applicant["amount"])),
                    duration_bucket(int(applicant["duration_months"])),
                    int(applicant["purpose"]),
                    json.dumps(prediction["top_reason_codes"], sort_keys=True),
                ),
            )
            return int(cursor.lastrowid)

    def list_predictions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM prediction_events
                ORDER BY datetime(created_at) DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._prediction_row_to_dict(row) for row in rows]

    def add_review_note(
        self,
        prediction_id: int | None,
        reviewer: str,
        status: str,
        note: str,
    ) -> dict[str, Any]:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO review_notes (created_at, prediction_id, reviewer, status, note)
                VALUES (?, ?, ?, ?, ?)
                """,
                (utc_now(), prediction_id, reviewer, status, note),
            )
            row = connection.execute(
                "SELECT * FROM review_notes WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return dict(row)

    def list_reviews(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM review_notes
                ORDER BY datetime(created_at) DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def monitoring_summary(self, baseline: dict[str, Any]) -> dict[str, Any]:
        predictions = self.list_predictions(limit=1000)
        reviews = self.list_reviews(limit=1000)
        if not predictions:
            return {
                "total_predictions": 0,
                "average_probability": None,
                "review_note_count": len(reviews),
                "recent_predictions": [],
                "logged": {
                    "decision_mix": distribution([]),
                    "risk_band_mix": distribution([]),
                    "probability_buckets": distribution([]),
                    "amount_buckets": distribution([]),
                    "duration_buckets": distribution([]),
                    "age_group_mix": distribution([]),
                    "foreign_worker_group_mix": distribution([]),
                },
                "baseline": baseline,
                "decision_rate_delta_vs_baseline": {},
                "empty_state": True,
            }

        logged = {
            "decision_mix": distribution([row["decision"] for row in predictions]),
            "risk_band_mix": distribution([row["risk_band"] for row in predictions]),
            "probability_buckets": distribution([probability_bucket(row["probability_bad_credit"]) for row in predictions]),
            "amount_buckets": distribution([row["amount_bucket"] for row in predictions]),
            "duration_buckets": distribution([row["duration_bucket"] for row in predictions]),
            "age_group_mix": distribution([row["age_group"] for row in predictions]),
            "foreign_worker_group_mix": distribution([row["foreign_worker_group"] for row in predictions]),
        }
        baseline_decision_rates = baseline.get("decision_mix", {}).get("rates", {})
        return {
            "total_predictions": len(predictions),
            "average_probability": sum(row["probability_bad_credit"] for row in predictions) / len(predictions),
            "review_note_count": len(reviews),
            "recent_predictions": predictions[:25],
            "logged": logged,
            "baseline": baseline,
            "decision_rate_delta_vs_baseline": compare_rates(
                logged["decision_mix"]["rates"],
                baseline_decision_rates,
            ),
            "empty_state": False,
        }

    def _prediction_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        payload = dict(row)
        payload["reason_codes"] = json.loads(payload.pop("reason_codes_json"))
        return payload
