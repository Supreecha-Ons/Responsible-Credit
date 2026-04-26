# Risk Register

## Risk: Dataset Is Historical And Small
The dataset has only 1,000 records from historical German credit data. Model performance may not generalize to current applicants, markets, or lending policies. Mitigation: label the system as an educational demo, document dataset limits, and avoid production claims.

## Risk: Protected Attribute Ambiguity
The `personal_status_sex` field mixes personal status and sex codes. Mitigation: do not use this field for sex-based fairness claims; use age groups and foreign-worker code groups only as demonstrative fairness slices.

## Risk: Sensitive Feature Use
Fields such as `personal_status_sex` and `foreign_worker` can create governance and discrimination concerns. Mitigation: the model excludes both fields from predictive training and uses them only for documentation, monitoring, and fairness slicing.

## Risk: False Declines
False positives may incorrectly flag good-credit applicants as high risk. Mitigation: use a manual-review band, report threshold tradeoffs, and require human review for borderline cases.

## Risk: False Approvals
False negatives may miss bad-credit risk. Mitigation: report recall, confusion matrix values, and threshold sensitivity so stakeholders can tune risk appetite.

## Risk: Explanation Misuse
SHAP-style reason codes explain model behavior, not causal truth. Mitigation: the dashboard labels explanations as feature contributions and the model card states that explanations should support review rather than replace policy judgment.

## Risk: Privacy And Security
Real credit systems may contain personal and financial data. Mitigation: this demo uses public coded data, does not store prediction requests, and documents that production use would require encryption, access controls, audit logs, and data retention policies.

## Risk: Model Drift
Applicant populations and economic conditions can change. Mitigation: document retraining triggers, compare future distributions against training distributions, and monitor score distributions and error rates by group.

## Risk: Governance Gaps
Technical metrics alone do not prove fairness or compliance. Mitigation: include model card, data card, risk register, human review controls, and a governance assistant that returns cited evidence from project documentation.
