#!/usr/bin/env bash
set -euo pipefail

# Validate MCP restart CronJob by creating an ad hoc Job and waiting for success.
#
# Usage:
#   ./tmp/validate_mcp_restart_cronjob.sh [namespace] [cronjob-name] [deployment-name]

NAMESPACE="${1:-ihv-cenic}"
CRONJOB_NAME="${2:-ihv-mcp-restart}"
DEPLOYMENT_NAME="${3:-ihv-mcp}"
RUN_ID="$(date +%Y%m%d-%H%M%S)"
JOB_NAME="${CRONJOB_NAME}-manual-${RUN_ID}"

require_cmd() {
  local cmd="$1"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Missing required command: ${cmd}" >&2
    exit 2
  fi
}

require_cmd kubectl

echo "== Precheck =="
kubectl -n "${NAMESPACE}" get cronjob "${CRONJOB_NAME}" >/dev/null
SCHEDULE="$(kubectl -n "${NAMESPACE}" get cronjob "${CRONJOB_NAME}" -o jsonpath='{.spec.schedule}')"
RESOURCE_TUPLE="$(kubectl -n "${NAMESPACE}" get cronjob "${CRONJOB_NAME}" -o jsonpath='{.spec.jobTemplate.spec.template.spec.containers[0].resources.requests.cpu} {.spec.jobTemplate.spec.template.spec.containers[0].resources.requests.memory} {.spec.jobTemplate.spec.template.spec.containers[0].resources.limits.cpu} {.spec.jobTemplate.spec.template.spec.containers[0].resources.limits.memory}')"
echo "CronJob: ${CRONJOB_NAME}"
echo "Schedule: ${SCHEDULE}"
echo "rollout-restart resources (reqCpu reqMem limCpu limMem): ${RESOURCE_TUPLE}"
echo "Target deployment: ${DEPLOYMENT_NAME}"

echo "== Trigger manual restart job =="
kubectl -n "${NAMESPACE}" create job --from=cronjob/${CRONJOB_NAME} "${JOB_NAME}" >/dev/null
echo "Created job: ${JOB_NAME}"

echo "== Wait for restart job completion =="
kubectl -n "${NAMESPACE}" wait --for=condition=complete --timeout=240s "job/${JOB_NAME}" >/dev/null

echo "== Validate rollout completed =="
kubectl -n "${NAMESPACE}" rollout status "deployment/${DEPLOYMENT_NAME}" --timeout=240s >/dev/null

echo "== Restart job logs (tail) =="
kubectl -n "${NAMESPACE}" logs "job/${JOB_NAME}" --tail=100 || true

echo "OK: MCP restart CronJob manual trigger validated"
