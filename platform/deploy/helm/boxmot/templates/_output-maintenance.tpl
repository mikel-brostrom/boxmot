{{- define "boxmot.outputMaintenance" -}}
---
apiVersion: batch/v1
kind: CronJob
metadata:
  name: {{ .cameraName }}-out-gc
  labels:
    {{- include "boxmot.labels" .outputCtx | nindent 4 }}
spec:
  schedule: {{ .settings.outputSchedule | quote }}
  suspend: {{ .settings.suspend }}
  concurrencyPolicy: Forbid
  successfulJobsHistoryLimit: 1
  failedJobsHistoryLimit: 2
  jobTemplate:
    metadata:
      labels:
        {{- include "boxmot.labels" .outputCtx | nindent 8 }}
    spec:
      activeDeadlineSeconds: {{ .settings.activeDeadlineSeconds }}
      backoffLimit: 1
      template:
        {{- include "boxmot.maintenancePod" .outputCtx | nindent 8 }}
{{- end -}}
