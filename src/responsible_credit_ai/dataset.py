from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from .config import RAW_DATA_DIR


UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/573/south+german+credit+update.zip"
RAW_DATA_FILE = "SouthGermanCredit.asc"

GERMAN_TO_ENGLISH = {
    "laufkont": "checking_status",
    "laufzeit": "duration_months",
    "moral": "credit_history",
    "verw": "purpose",
    "hoehe": "amount",
    "sparkont": "savings",
    "beszeit": "employment_duration",
    "rate": "installment_rate",
    "famges": "personal_status_sex",
    "buerge": "other_debtors",
    "wohnzeit": "present_residence",
    "verm": "property",
    "alter": "age",
    "weitkred": "other_installment_plans",
    "wohn": "housing",
    "bishkred": "number_credits",
    "beruf": "job",
    "pers": "people_liable",
    "telef": "telephone",
    "gastarb": "foreign_worker",
    "kredit": "credit_risk",
}

FEATURE_COLUMNS = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "amount",
    "savings",
    "employment_duration",
    "installment_rate",
    "personal_status_sex",
    "other_debtors",
    "present_residence",
    "property",
    "age",
    "other_installment_plans",
    "housing",
    "number_credits",
    "job",
    "people_liable",
    "telephone",
    "foreign_worker",
]

SENSITIVE_REVIEW_COLUMNS = ["personal_status_sex", "foreign_worker"]
MODEL_FEATURE_COLUMNS = [col for col in FEATURE_COLUMNS if col not in SENSITIVE_REVIEW_COLUMNS]
NUMERIC_FEATURES = ["duration_months", "amount", "age"]
CATEGORICAL_FEATURES = [col for col in MODEL_FEATURE_COLUMNS if col not in NUMERIC_FEATURES]
FAIRNESS_COLUMNS = ["age_group", "foreign_worker_group"]

FEATURE_LABELS = {
    "checking_status": "Checking account status",
    "duration_months": "Credit duration in months",
    "credit_history": "Credit history",
    "purpose": "Loan purpose",
    "amount": "Credit amount",
    "savings": "Savings status",
    "employment_duration": "Employment duration",
    "installment_rate": "Installment rate band",
    "personal_status_sex": "Combined personal status and sex code",
    "other_debtors": "Other debtor or guarantor",
    "present_residence": "Present residence duration",
    "property": "Most valuable property code",
    "age": "Applicant age",
    "other_installment_plans": "Other installment plans",
    "housing": "Housing type",
    "number_credits": "Number of existing bank credits",
    "job": "Job category",
    "people_liable": "People financially liable",
    "telephone": "Telephone registration code",
    "foreign_worker": "Foreign worker code",
}

FEATURE_OPTIONS = {
    "checking_status": {
        1: "no checking account",
        2: "negative balance",
        3: "0 to 200 DM",
        4: "200+ DM or salary account",
    },
    "credit_history": {
        0: "payment delay in past",
        1: "critical account or other credits",
        2: "no credits or all paid duly",
        3: "existing credits paid duly",
        4: "all bank credits paid duly",
    },
    "purpose": {
        0: "other",
        1: "new car",
        2: "used car",
        3: "furniture/equipment",
        4: "radio/television",
        5: "domestic appliances",
        6: "repairs",
        7: "education",
        8: "vacation",
        9: "retraining",
        10: "business",
    },
    "savings": {
        1: "unknown or no savings",
        2: "under 100 DM",
        3: "100 to 500 DM",
        4: "500 to 1000 DM",
        5: "1000+ DM",
    },
    "employment_duration": {
        1: "unemployed",
        2: "under 1 year",
        3: "1 to 4 years",
        4: "4 to 7 years",
        5: "7+ years",
    },
    "installment_rate": {
        1: "35%+",
        2: "25% to 35%",
        3: "20% to 25%",
        4: "under 20%",
    },
    "personal_status_sex": {
        1: "male divorced/separated",
        2: "female non-single or male single",
        3: "male married/widowed",
        4: "female single",
    },
    "other_debtors": {1: "none", 2: "co-applicant", 3: "guarantor"},
    "present_residence": {
        1: "under 1 year",
        2: "1 to 4 years",
        3: "4 to 7 years",
        4: "7+ years",
    },
    "property": {
        1: "unknown/no property",
        2: "car or other property",
        3: "building society/life insurance",
        4: "real estate",
    },
    "other_installment_plans": {1: "bank", 2: "stores", 3: "none"},
    "housing": {1: "rent", 2: "own", 3: "free"},
    "number_credits": {1: "one", 2: "two or three", 3: "four or five", 4: "six or more"},
    "job": {
        1: "unemployed/unskilled non-resident",
        2: "unskilled resident",
        3: "skilled employee/official",
        4: "manager/self-employed/highly qualified",
    },
    "people_liable": {1: "3 or more", 2: "0 to 2"},
    "telephone": {1: "none", 2: "yes"},
    "foreign_worker": {1: "yes", 2: "no"},
}

FEATURE_RANGES = {
    "duration_months": {"min": 1, "max": 84, "default": 24},
    "amount": {"min": 250, "max": 20000, "default": 2500},
    "age": {"min": 18, "max": 80, "default": 35},
}


def _download_raw_dataset(raw_dir: Path = RAW_DATA_DIR) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    data_path = raw_dir / RAW_DATA_FILE
    if data_path.exists():
        return data_path

    with urllib.request.urlopen(UCI_DATASET_URL, timeout=60) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        for filename in [RAW_DATA_FILE, "codetable.txt"]:
            with archive.open(filename) as src:
                (raw_dir / filename).write_bytes(src.read())

    return data_path


def load_credit_data(raw_dir: Path = RAW_DATA_DIR) -> tuple[pd.DataFrame, dict[str, Any]]:
    data_path = _download_raw_dataset(raw_dir)
    raw = pd.read_csv(data_path, sep=r"\s+")
    data = raw.rename(columns=GERMAN_TO_ENGLISH)

    majority_credit_label = int(data["credit_risk"].mode(dropna=True).iloc[0])
    data["bad_credit"] = (data["credit_risk"] != majority_credit_label).astype(int)
    data["age_group"] = pd.cut(
        data["age"],
        bins=[0, 25, 45, 65, 200],
        labels=["under_25", "25_to_44", "45_to_64", "65_plus"],
        right=False,
    ).astype(str)
    data["foreign_worker_group"] = data["foreign_worker"].map(
        lambda value: f"foreign_worker_code_{int(value)}"
    )

    metadata = {
        "source": "UCI South German Credit dataset",
        "source_url": UCI_DATASET_URL,
        "rows": int(len(data)),
        "features": len(FEATURE_COLUMNS),
        "model_features": len(MODEL_FEATURE_COLUMNS),
        "target": "bad_credit",
        "original_target": "credit_risk",
        "majority_credit_label_treated_as_good": majority_credit_label,
        "bad_credit_rate": float(data["bad_credit"].mean()),
        "fairness_columns": FAIRNESS_COLUMNS,
        "sensitive_review_columns_excluded_from_model": SENSITIVE_REVIEW_COLUMNS,
    }
    return data, metadata


def get_feature_schema() -> dict[str, Any]:
    schema: dict[str, Any] = {}
    for feature in FEATURE_COLUMNS:
        if feature in FEATURE_RANGES:
            schema[feature] = {
                "type": "number",
                "label": FEATURE_LABELS[feature],
                **FEATURE_RANGES[feature],
            }
        else:
            schema[feature] = {
                "type": "category",
                "label": FEATURE_LABELS[feature],
                "options": FEATURE_OPTIONS[feature],
                "default": next(iter(FEATURE_OPTIONS[feature])),
            }
    return schema


def sample_applicants() -> dict[str, dict[str, int]]:
    return {
        "low_risk": {
            "checking_status": 4,
            "duration_months": 12,
            "credit_history": 4,
            "purpose": 2,
            "amount": 1800,
            "savings": 4,
            "employment_duration": 5,
            "installment_rate": 4,
            "personal_status_sex": 3,
            "other_debtors": 1,
            "present_residence": 4,
            "property": 4,
            "age": 42,
            "other_installment_plans": 3,
            "housing": 2,
            "number_credits": 1,
            "job": 3,
            "people_liable": 2,
            "telephone": 2,
            "foreign_worker": 2,
        },
        "manual_review": {
            "checking_status": 2,
            "duration_months": 24,
            "credit_history": 2,
            "purpose": 3,
            "amount": 3500,
            "savings": 2,
            "employment_duration": 3,
            "installment_rate": 2,
            "personal_status_sex": 2,
            "other_debtors": 1,
            "present_residence": 2,
            "property": 2,
            "age": 31,
            "other_installment_plans": 3,
            "housing": 2,
            "number_credits": 2,
            "job": 3,
            "people_liable": 2,
            "telephone": 1,
            "foreign_worker": 1,
        },
        "high_risk": {
            "checking_status": 1,
            "duration_months": 48,
            "credit_history": 0,
            "purpose": 10,
            "amount": 9000,
            "savings": 1,
            "employment_duration": 1,
            "installment_rate": 1,
            "personal_status_sex": 1,
            "other_debtors": 1,
            "present_residence": 1,
            "property": 1,
            "age": 22,
            "other_installment_plans": 1,
            "housing": 1,
            "number_credits": 3,
            "job": 1,
            "people_liable": 1,
            "telephone": 1,
            "foreign_worker": 1,
        },
    }
