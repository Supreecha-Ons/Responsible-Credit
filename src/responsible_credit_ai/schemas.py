from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Applicant(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checking_status: int = Field(..., ge=1, le=4)
    duration_months: int = Field(..., ge=1, le=84)
    credit_history: int = Field(..., ge=0, le=4)
    purpose: int = Field(..., ge=0, le=10)
    amount: int = Field(..., ge=1, le=50000)
    savings: int = Field(..., ge=1, le=5)
    employment_duration: int = Field(..., ge=1, le=5)
    installment_rate: int = Field(..., ge=1, le=4)
    personal_status_sex: int = Field(..., ge=1, le=4)
    other_debtors: int = Field(..., ge=1, le=3)
    present_residence: int = Field(..., ge=1, le=4)
    property: int = Field(..., ge=1, le=4)
    age: int = Field(..., ge=18, le=100)
    other_installment_plans: int = Field(..., ge=1, le=3)
    housing: int = Field(..., ge=1, le=3)
    number_credits: int = Field(..., ge=1, le=4)
    job: int = Field(..., ge=1, le=4)
    people_liable: int = Field(..., ge=1, le=2)
    telephone: int = Field(..., ge=1, le=2)
    foreign_worker: int = Field(..., ge=1, le=2)


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[Applicant] = Field(..., min_length=1, max_length=500)
    decline_threshold: float = Field(0.65, ge=0.01, le=0.99)


class GovernanceQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(4, ge=1, le=8)


class ReviewNoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediction_id: int | None = Field(None, ge=1)
    reviewer: str = Field("portfolio_reviewer", min_length=2, max_length=80)
    status: str = Field("manual_review", min_length=2, max_length=40)
    note: str = Field(..., min_length=3, max_length=1000)


class PredictionResponse(BaseModel):
    prediction_id: int | None = None
    probability_bad_credit: float
    risk_band: str
    decision: str
    threshold_used: float
    top_reason_codes: list[dict[str, Any]]
