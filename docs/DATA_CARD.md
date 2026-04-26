# Data Card: South German Credit

## Dataset Purpose
This project uses the UCI South German Credit dataset to demonstrate a responsible-AI workflow for a lending-like classification problem. The model predicts whether an applicant is at elevated risk of bad credit outcomes.

## Source
The dataset is the corrected South German Credit dataset from the UCI Machine Learning Repository. It contains 1,000 credit records, 20 applicant and credit attributes, and a binary credit-risk target.

## Target Definition
The original target column is `credit_risk`. The training pipeline treats the majority class as the good-credit label and maps the minority class to `bad_credit = 1`. This keeps the pipeline robust to the dataset's original coding while preserving the documented 700 good and 300 bad credit split.

## Feature Notes
The public data is coded with numeric categories from historical German credit records from 1973 to 1975. The project exposes English feature names in the API while preserving original code values in metadata.

The `personal_status_sex` field combines personal status and sex. Sex cannot be cleanly recovered from this field because one code combines male single and female non-single applicants. This project does not claim sex-based fairness analysis.

## Fairness Groups
The project measures group metrics for `age_group` and `foreign_worker_group`. These are used to show responsible-AI assessment patterns, not to assert legal compliance or production fairness.

## Data Governance Controls
The dataset is cached locally under `data/raw` after download. Raw data is not edited manually. The training pipeline records feature schema, target mapping, model version, metrics, and fairness groups in machine-readable artifacts.

## Limitations
The dataset is small, historical, geographically specific, and not suitable for real lending decisions. It contains no modern credit bureau data, income verification, macroeconomic context, or current regulatory controls.
