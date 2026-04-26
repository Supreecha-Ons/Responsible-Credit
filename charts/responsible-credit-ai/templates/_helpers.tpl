{{- define "responsible-credit-ai.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "responsible-credit-ai.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- $name := default .Chart.Name .Values.nameOverride -}}
{{- if contains $name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "responsible-credit-ai.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" }}
app.kubernetes.io/name: {{ include "responsible-credit-ai.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}

{{- define "responsible-credit-ai.selectorLabels" -}}
app.kubernetes.io/name: {{ include "responsible-credit-ai.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "responsible-credit-ai.apiName" -}}
{{- printf "%s-api" (include "responsible-credit-ai.fullname" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "responsible-credit-ai.dashboardName" -}}
{{- printf "%s-dashboard" (include "responsible-credit-ai.fullname" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "responsible-credit-ai.trainingJobName" -}}
{{- printf "%s-train" (include "responsible-credit-ai.fullname" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "responsible-credit-ai.artifactsPvcName" -}}
{{- printf "%s-artifacts" (include "responsible-credit-ai.fullname" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "responsible-credit-ai.dataPvcName" -}}
{{- printf "%s-data" (include "responsible-credit-ai.fullname" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}
