# Model Card: Responsible Credit Risk Classifier

## Intended Use
The model is an educational portfolio system for explaining credit-risk prediction, model evaluation, explainability, fairness assessment, and governance documentation. It is not intended for real loan approval or denial.

## Model Selection
The training script compares Logistic Regression, Random Forest, and Histogram Gradient Boosting. The production model is selected by validation ROC-AUC. The API exposes the selected model name, model version, training timestamp, and validation metrics.

## Inputs And Outputs
The API accepts 20 coded applicant and loan attributes from the South German Credit dataset. The model excludes `personal_status_sex` and `foreign_worker` from predictive features because they are sensitive or ambiguous review attributes. The model outputs a probability of bad credit risk. The API converts this probability into three decision bands: approve below 0.35, manual review from 0.35 through 0.65, and decline above 0.65.

## Evaluation
The project reports ROC-AUC, accuracy, balanced accuracy, precision, recall, F1, confusion matrix values, and threshold tradeoffs. Threshold analysis is included because business decisions usually require balancing false positives, false negatives, review workload, and customer impact.

## Explainability
The API exposes top feature contributions for individual predictions using SHAP when available, with a deterministic feature-importance fallback. The dashboard displays the reason codes to support stakeholder review and error analysis.

## Responsible AI Controls
The project aligns to NIST AI RMF-style govern, map, measure, and manage activities. Governance is represented by documented ownership assumptions, use context, technical measurements, and mitigation controls.

## Human Oversight
The `manual_review` band is intentionally broad. A human reviewer should inspect model reasons, applicant context, and policy constraints before taking action on borderline cases.

## Known Risks
The model may encode historical bias, be unstable because of limited data, and be unsuitable under distribution shift. It should not be deployed without legal review, monitoring, privacy controls, independent validation, and a clearly defined appeals process.
