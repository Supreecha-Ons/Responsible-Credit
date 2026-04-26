from fastapi.testclient import TestClient
import pytest

from responsible_credit_ai import api as api_module
from responsible_credit_ai.api import app
from responsible_credit_ai.dataset import sample_applicants
from responsible_credit_ai.storage import CreditAIStorage


client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    storage = CreditAIStorage(tmp_path / "test.db")
    monkeypatch.setattr(api_module, "get_storage", lambda: storage)
    yield storage


def test_health_metadata_and_prediction():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    metadata = client.get("/metadata")
    assert metadata.status_code == 200
    assert "feature_schema" in metadata.json()

    response = client.post("/predict", json=sample_applicants()["manual_review"])
    assert response.status_code == 200
    payload = response.json()
    assert payload["prediction_id"] >= 1
    assert 0 <= payload["probability_bad_credit"] <= 1
    assert payload["decision"] in {"approve", "manual_review", "decline"}
    assert payload["top_reason_codes"]


def test_explain_metrics_and_governance():
    explanation = client.post("/explain", json=sample_applicants()["manual_review"])
    assert explanation.status_code == 200
    assert explanation.json()["top_contributions"]

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "fairness" in metrics.json()

    prometheus_metrics = client.get("/metrics/prometheus")
    assert prometheus_metrics.status_code == 200
    assert "responsible_credit_ai_model_info" in prometheus_metrics.text
    assert "responsible_credit_ai_http_requests_total" in prometheus_metrics.text

    report = client.get("/governance/report")
    assert report.status_code == 200
    assert report.json()["retrieval_chunks"] > 0

    answer = client.post("/governance/ask", json={"question": "What are the dataset limitations?"})
    assert answer.status_code == 200
    assert "sources" in answer.json()


def test_prediction_logs_monitoring_and_reviews():
    empty_summary = client.get("/monitoring/summary")
    assert empty_summary.status_code == 200
    assert empty_summary.json()["empty_state"] is True

    applicant = sample_applicants()["manual_review"]
    batch = client.post("/batch-predict", json={"records": [applicant, applicant]})
    assert batch.status_code == 200
    batch_payload = batch.json()
    assert batch_payload["count"] == 2
    assert all(row["prediction_id"] for row in batch_payload["predictions"])

    logs = client.get("/logs/predictions")
    assert logs.status_code == 200
    assert logs.json()["count"] == 2
    first_prediction = logs.json()["predictions"][0]
    assert "personal_status_sex" not in first_prediction
    assert "foreign_worker_group" in first_prediction

    summary = client.get("/monitoring/summary")
    assert summary.status_code == 200
    assert summary.json()["empty_state"] is False
    assert summary.json()["total_predictions"] == 2
    assert "baseline" in summary.json()

    review = client.post(
        "/reviews",
        json={
            "prediction_id": first_prediction["id"],
            "reviewer": "tester",
            "status": "manual_review",
            "note": "Verify applicant documentation before action.",
        },
    )
    assert review.status_code == 200
    assert review.json()["status"] == "manual_review"

    reviews = client.get("/reviews")
    assert reviews.status_code == 200
    assert reviews.json()["count"] == 1
