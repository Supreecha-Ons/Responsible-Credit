$ErrorActionPreference = "Stop"

$ApiUrl = $env:API_URL
if (-not $ApiUrl) {
  $ApiUrl = "http://api.127.0.0.1.nip.io:8080"
}

$DashboardUrl = $env:DASHBOARD_URL
if (-not $DashboardUrl) {
  $DashboardUrl = "http://dashboard.127.0.0.1.nip.io:8080"
}

$health = Invoke-RestMethod -Uri "$ApiUrl/health" -Method Get -TimeoutSec 120
if ($health.status -ne "ok") {
  throw "API health check returned status '$($health.status)'"
}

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

$prediction = Invoke-RestMethod -Uri "$ApiUrl/predict" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 120
if (-not $prediction.prediction_id) {
  throw "Prediction response did not include prediction_id"
}

$prometheus = Invoke-WebRequest -Uri "$ApiUrl/metrics/prometheus" -UseBasicParsing -TimeoutSec 120
if ($prometheus.Content -notmatch "responsible_credit_ai_predictions_total") {
  throw "Prometheus endpoint did not include prediction metrics"
}

$dashboard = Invoke-WebRequest -Uri $DashboardUrl -UseBasicParsing -TimeoutSec 120
if ($dashboard.StatusCode -lt 200 -or $dashboard.StatusCode -ge 400) {
  throw "Dashboard returned HTTP $($dashboard.StatusCode)"
}

Write-Host "Smoke test passed"
Write-Host "API: $ApiUrl"
Write-Host "Dashboard: $DashboardUrl"
