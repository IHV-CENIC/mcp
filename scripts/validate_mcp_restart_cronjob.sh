#!/usr/bin/env bash
set -euo pipefail

# Validate the MCP restart CronJob by cloning it into one ad hoc Job and checking the rollout.
#
# Usage:
#   ./mcp/scripts/validate_mcp_restart_cronjob.sh [namespace] [cronjob-name] [deployment-name]
#
# Args:
#   namespace: Kubernetes namespace containing the CronJob and Deployment (default: ihv-cenic).
#   cronjob-name: Restart CronJob to clone for the validation run (default: ihv-mcp-restart).
#   deployment-name: Deployment expected to roll out after the restart Job succeeds
#     (default: ihv-mcp).
#
# Exit codes:
#   1: kubectl validation, Job completion, or rollout checks failed.
#   2: A required local command is missing.
#
# This is an operator-facing smoke test: it confirms the CronJob exists, captures the configured
# restart resource requests/limits for visibility, creates one manual Job from the CronJob
# template, waits for that Job to succeed, and then verifies that the target Deployment rollout
# completes.

NAMESPACE="${1:-ihv-cenic}"
CRONJOB_NAME="${2:-ihv-mcp-restart}"
DEPLOYMENT_NAME="${3:-ihv-mcp}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
persist_logs_helper="${PERSIST_K8S_LOGS_HELPER:-${HERE}/../../scripts/persist_k8s_failure_logs.sh}"
# shellcheck source=scripts/cronjob_manual_trigger_common.sh
source "${HERE}/../../scripts/cronjob_manual_trigger_common.sh"
# shellcheck source=scripts/job_failure_logging_common.sh
source "${HERE}/../../scripts/job_failure_logging_common.sh"
# Stamp the manual validation job so repeated runs preserve earlier evidence for inspection.
RUN_ID="$(date +%Y%m%d-%H%M%S)"
JOB_NAME="$(manual_cronjob_job_name "${CRONJOB_NAME}" "${RUN_ID}")"

failure_log_require_command kubectl || exit 2

echo "== Precheck =="
kubectl -n "${NAMESPACE}" get cronjob "${CRONJOB_NAME}" >/dev/null
# Surface the live schedule and resource tuple up front so validation output captures the exact
# restart settings in effect during this run.
SCHEDULE="$(kubectl -n "${NAMESPACE}" get cronjob "${CRONJOB_NAME}" -o jsonpath='{.spec.schedule}')"
RESOURCE_TUPLE="$(kubectl -n "${NAMESPACE}" get cronjob "${CRONJOB_NAME}" -o jsonpath='{.spec.jobTemplate.spec.template.spec.containers[0].resources.requests.cpu} {.spec.jobTemplate.spec.template.spec.containers[0].resources.requests.memory} {.spec.jobTemplate.spec.template.spec.containers[0].resources.limits.cpu} {.spec.jobTemplate.spec.template.spec.containers[0].resources.limits.memory}')"
echo "CronJob: ${CRONJOB_NAME}"
echo "Schedule: ${SCHEDULE}"
echo "rollout-restart resources (reqCpu reqMem limCpu limMem): ${RESOURCE_TUPLE}"
echo "Target deployment: ${DEPLOYMENT_NAME}"

echo "== Trigger manual restart job =="
# Reuse the CronJob template instead of duplicating restart spec or env in this script.
create_manual_cronjob_job "${NAMESPACE}" "${CRONJOB_NAME}" "${JOB_NAME}" >/dev/null
echo "Created job: ${JOB_NAME}"

echo "== Wait for restart job completion =="
if ! kubectl -n "${NAMESPACE}" wait --for=condition=complete --timeout=240s "job/${JOB_NAME}" >/dev/null; then
  persist_k8s_failure_logs_if_enabled \
    "${persist_logs_helper}" \
    "job" \
    "${JOB_NAME}" \
    "${NAMESPACE}" \
    "manual restart job did not complete"
  exit 1
fi

echo "== Validate rollout completed =="
# The restart Job can succeed before the new Deployment pod is Ready, so check rollout status
# separately to catch broken restarts that only fail after the Job exits.
if ! kubectl -n "${NAMESPACE}" rollout status "deployment/${DEPLOYMENT_NAME}" --timeout=240s >/dev/null; then
  persist_k8s_failure_logs_if_enabled \
    "${persist_logs_helper}" \
    "deployment" \
    "${DEPLOYMENT_NAME}" \
    "${NAMESPACE}" \
    "deployment rollout failed after restart validation"
  exit 1
fi

echo "== Restart job logs (tail) =="
kubectl -n "${NAMESPACE}" logs "job/${JOB_NAME}" --tail=100 || true

echo "OK: MCP restart CronJob manual trigger validated"
