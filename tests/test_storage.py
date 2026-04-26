from responsible_credit_ai.storage import (
    CreditAIStorage,
    amount_bucket,
    duration_bucket,
    monitoring_baseline,
    probability_bucket,
)


def test_storage_initializes_tables_and_logs_prediction(tmp_path):
    storage = CreditAIStorage(tmp_path / "app.db")
    prediction_id = storage.log_prediction(
        applicant={
            "age": 31,
            "foreign_worker": 1,
            "amount": 3500,
            "duration_months": 24,
            "purpose": 3,
        },
        prediction={
            "probability_bad_credit": 0.42,
            "decision": "manual_review",
            "risk_band": "medium",
            "threshold_used": 0.65,
            "top_reason_codes": [{"feature": "checking_status", "contribution": 0.12}],
        },
        model_name="random_forest",
        model_version="0.1.0",
    )

    rows = storage.list_predictions()
    assert prediction_id == 1
    assert rows[0]["id"] == 1
    assert rows[0]["age_group"] == "25_to_44"
    assert rows[0]["foreign_worker_group"] == "foreign_worker_code_1"
    assert rows[0]["amount_bucket"] == "2500_to_4999"
    assert rows[0]["duration_bucket"] == "13_to_24"
    assert rows[0]["reason_codes"][0]["feature"] == "checking_status"


def test_monitoring_baseline_and_empty_summary(tmp_path):
    storage = CreditAIStorage(tmp_path / "app.db")
    baseline = monitoring_baseline(
        records=[
            {"amount": 800, "duration_months": 12},
            {"amount": 3500, "duration_months": 24},
        ],
        probabilities=[0.1, 0.7],
    )
    summary = storage.monitoring_summary(baseline)

    assert summary["empty_state"] is True
    assert summary["total_predictions"] == 0
    assert baseline["count"] == 2
    assert amount_bucket(12000) == "10000_plus"
    assert duration_bucket(48) == "37_plus"
    assert probability_bucket(0.81) == "0.80_to_1.00"
