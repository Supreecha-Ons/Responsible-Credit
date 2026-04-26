# Responsible Credit AI

Responsible Credit AI is an end-to-end portfolio project for an AI Engineer role: credit-risk prediction, FastAPI serving, Streamlit analytics, SQLite operational logging, model explainability, fairness monitoring, and governance evidence.

It is built to demonstrate more than a notebook. The project shows how a model moves from data and training into an API, dashboard, monitoring layer, and responsible-AI documentation.

![Overview dashboard](assets/screenshots/overview.png)

## Demo

Local app:

- API: `http://localhost:8000`
- Dashboard: `http://localhost:8501`

Deployment target:

- Render Blueprint via `render.yaml`
- The API and dashboard are configured as separate Docker web services

## Why This Fits An AI Engineer Role

| Job Signal | Project Evidence |
|---|---|
| Artificial Intelligence | Trains and serves supervised ML classifiers |
| Predictive Analytics | Credit-risk probability, decision bands, and threshold tradeoffs |
| Data Visualization | Streamlit + Plotly dashboard |
| Explainability | Per-applicant feature contribution reason codes |
| Responsible AI | Fairness slices, model card, data card, risk register |
| Data Governance | Dataset documentation, feature schema, reproducible artifacts |
| SQL/Data Fluency | SQLite prediction logs, monitoring summaries, review notes |
| Engineering Delivery | FastAPI, Docker Compose, CI workflow, Render deployment config |
| GenAI/RAG Literacy | Cited governance assistant over project documentation |

## Architecture

```mermaid
flowchart LR
    A[UCI South German Credit Dataset] --> B[Training Pipeline]
    B --> C[Model Artifact + Metrics]
    C --> D[FastAPI Service]
    D --> E[Streamlit Dashboard]
    D --> F[SQLite Logs]
    D --> G[Governance Retrieval]
    H[MODEL_CARD / DATA_CARD / RISK_REGISTER] --> G
    F --> I[Monitoring & Drift Page]
```

## Screenshots

| Overview | Predict Applicant |
|---|---|
| ![Overview](assets/screenshots/overview.png) | ![Predict Applicant](assets/screenshots/predict-applicant.png) |

| Model Performance | Explainability & Fairness |
|---|---|
| ![Model Performance](assets/screenshots/model-performance.png) | ![Explainability and Fairness](assets/screenshots/explainability-fairness.png) |

| Monitoring & Drift | Governance Assistant |
|---|---|
| ![Monitoring and Drift](assets/screenshots/monitoring-drift.png) | ![Governance Assistant](assets/screenshots/governance-assistant.png) |

## Features

- FastAPI backend with prediction, explanation, metrics, governance, logging, monitoring, and review endpoints.
- Three-model training pipeline: Logistic Regression, Random Forest, and Histogram Gradient Boosting.
- Model selection by validation ROC-AUC.
- Streamlit dashboard with Overview, Predict Applicant, Model Performance, Explainability & Fairness, Monitoring & Drift, and Governance Assistant pages.
- SQLite prediction logging with portfolio-safe fields only.
- Monitoring page with live prediction mix, drift-style comparisons, and review-note workflow.
- SHAP explanations when supported, with deterministic fallback reason codes.
- Fairness metrics for age group and foreign-worker code group.
- Governance docs: model card, data card, and risk register.
- Dashboard theme and bordered layout adapted from Streamlit's Apache-2.0 `demo-stockpeers` example.

## Run Locally

```powershell
cd C:\Users\oat36\Desktop\project\responsible-credit-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python -m responsible_credit_ai.training
uvicorn responsible_credit_ai.api:app --reload
```

In another terminal:

```powershell
cd C:\Users\oat36\Desktop\project\responsible-credit-ai
.\.venv\Scripts\Activate.ps1
streamlit run dashboard/app.py
```

## Run With Docker

```powershell
cd C:\Users\oat36\Desktop\project\responsible-credit-ai
docker compose up --build
```

The API trains and caches the model artifact automatically if `artifacts/model.joblib` is missing.

## Run On Local Kubernetes

This repo also includes a local Kubernetes MLOps platform built for `kind`, Helm, Gateway API, Traefik, Metrics Server, and kube-prometheus-stack.

Prerequisites:

- Docker
- `kind`
- `kubectl`
- Helm
- `make` from Git Bash, WSL, or another shell with Make support

Deploy everything:

```bash
make deploy
```

This creates a local `kind` cluster, builds both Docker images, loads them into the cluster, installs Gateway API + Traefik, installs Metrics Server, installs kube-prometheus-stack, deploys the app Helm chart, and waits for the API, dashboard, and training job.

Local routes:

- API: `http://api.127.0.0.1.nip.io:8080`
- Dashboard: `http://dashboard.127.0.0.1.nip.io:8080`

Smoke test:

```bash
make smoke-test
```

PowerShell smoke test:

```powershell
.\scripts\k8s\smoke-test.ps1
```

Scaling demo:

```bash
make load-test
kubectl get hpa -n responsible-credit-ai
```

Grafana:

```bash
kubectl port-forward -n monitoring svc/monitoring-grafana 3000:80
```

Then open `http://localhost:3000` with username `admin` and password `admin`. The dashboard named **Responsible Credit AI MLOps** is loaded from the Helm chart.

Destroy the local cluster:

```bash
make destroy
```

Kubernetes components included:

- API Deployment, Service, probes, resource requests/limits, and HPA.
- Streamlit dashboard Deployment and Service.
- Training Job and optional retraining CronJob.
- PVCs for model artifacts and SQLite operational data.
- Gateway API `HTTPRoute` objects for API and dashboard routing through Traefik.
- Prometheus scrape endpoint at `/metrics/prometheus`.
- `ServiceMonitor` and Grafana dashboard for app and cluster observability.

Why Gateway API instead of Ingress NGINX: Kubernetes announced Ingress NGINX retirement for March 2026 and recommends migration to Gateway API or other maintained alternatives.

## API Examples

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/metrics
Invoke-RestMethod http://localhost:8000/metrics/prometheus
Invoke-RestMethod http://localhost:8000/monitoring/summary
```

```powershell
$body = @{
  checking_status = 2
  duration_months = 24
  credit_history = 2
  purpose = 3
  amount = 3500
  savings = 2
  employment_duration = 3
  installment_rate = 2
  personal_status_sex = 2
  other_debtors = 1
  present_residence = 2
  property = 2
  age = 31
  other_installment_plans = 3
  housing = 2
  number_credits = 2
  job = 3
  people_liable = 2
  telephone = 1
  foreign_worker = 1
} | ConvertTo-Json

Invoke-RestMethod http://localhost:8000/predict -Method Post -Body $body -ContentType "application/json"
```

## Render Deployment

This repo includes a Render Blueprint at `render.yaml`.

1. Push this project to GitHub.
2. In Render, create a new Blueprint and select the GitHub repository.
3. Render creates two Docker web services: `responsible-credit-ai-api` and `responsible-credit-ai-dashboard`.
4. The dashboard receives `API_HOSTPORT` from the API service private network address.
5. The API health check path is `/health`.

Environment variables:

- `RESPONSIBLE_CREDIT_AI_ROOT=/app`
- `API_HOSTPORT` is injected from the API service into the dashboard service.
- `RESPONSIBLE_CREDIT_AI_DB_PATH=/app/data/app.db` can override the SQLite path.

Official references: [Render Blueprint YAML](https://render.com/docs/blueprint-spec), [Render environment variables](https://render.com/docs/configure-environment-variables), and [Docker on Render](https://render.com/docs/docker).

## Tests

```powershell
pytest
python -m py_compile dashboard/app.py
docker compose config
helm lint charts/responsible-credit-ai
helm template responsible-credit-ai charts/responsible-credit-ai --namespace responsible-credit-ai
```

The GitHub Actions workflow runs tests, compiles the dashboard, trains model artifacts, validates Docker Compose, builds Docker images, lints/renders the Helm chart, and validates rendered Kubernetes manifests with kubeconform.

## Reports

- [English Word report](output/doc/Responsible_Credit_AI_Report.docx)
- [Thai Word report](output/doc/Responsible_Credit_AI_Report_TH.docx)

## Dataset

The project uses the public UCI South German Credit dataset. It contains 1,000 historical credit records and 20 input fields. The API accepts all 20 fields, but the model excludes `personal_status_sex` and `foreign_worker` from predictive training and uses them only for governance/fairness review.

This is a portfolio-grade responsible-AI demo, not a production lending system.

## Resume Bullets

Built a Dockerized Responsible AI credit-risk platform using Python, FastAPI, scikit-learn, SHAP, Fairlearn, Streamlit, and SQLite, with model comparison, explainability, fairness analysis, monitoring, threshold tuning, and governance documentation.

Developed a responsible-AI credit-risk prediction system with FastAPI and Docker, comparing three ML models and exposing feature-contribution explanations, group fairness metrics, SQL-backed monitoring, business threshold analysis, and a cited governance assistant for model review.

Built a local Kubernetes MLOps platform for an AI credit-risk application using kind, Helm, Gateway API, Traefik, Metrics Server, HPA, persistent volumes, training Jobs, Prometheus metrics, ServiceMonitor, Grafana dashboards, and CI manifest validation.

## Third-Party Attribution

The dashboard visual theme and layout pattern are adapted from Streamlit's Apache-2.0 licensed `demo-stockpeers` example. See `THIRD_PARTY_NOTICES.md`.
