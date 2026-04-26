#!/usr/bin/env sh
set -eu

API_URL="${API_URL:-http://api.127.0.0.1.nip.io:8080}"
REQUESTS="${REQUESTS:-120}"

i=0
while [ "$i" -lt "$REQUESTS" ]; do
  curl -fsS -X POST "$API_URL/predict" \
    -H "Content-Type: application/json" \
    -d '{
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
      "foreign_worker": 1
    }' >/dev/null &
  i=$((i + 1))
  if [ $((i % 20)) -eq 0 ]; then
    wait
  fi
done

wait
kubectl get hpa -n "${NAMESPACE:-responsible-credit-ai}"
