#!/usr/bin/env sh
set -eu

API_URL="${API_URL:-http://api.127.0.0.1.nip.io:8080}"
DASHBOARD_URL="${DASHBOARD_URL:-http://dashboard.127.0.0.1.nip.io:8080}"

curl -fsS "$API_URL/health" >/dev/null

curl -fsS -X POST "$API_URL/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
    "foreign_worker": 1
  }' >/dev/null

curl -fsS "$API_URL/metrics/prometheus" | grep -q "responsible_credit_ai_predictions_total"
curl -fsSI "$DASHBOARD_URL" >/dev/null

printf "Smoke test passed\nAPI: %s\nDashboard: %s\n" "$API_URL" "$DASHBOARD_URL"
