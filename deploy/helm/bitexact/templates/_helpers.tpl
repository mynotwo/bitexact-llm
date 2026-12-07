{{- define "bitexact.fullname" -}}
{{- printf "%s-bitexact" .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "bitexact.labels" -}}
app.kubernetes.io/name: bitexact
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}
