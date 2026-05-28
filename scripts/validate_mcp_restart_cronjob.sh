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
# Stamp the manual validation job so repeated runs preserve earlier evidence for inspection.
RUN_ID="$(date +%Y%m%d-%H%M%S)"
JOB_NAME="${CRONJOB_NAME}-manual-${RUN_ID}"

# require_cmd fails fast when a required local CLI dependency is unavailable.
#
# Args:
#   $1: Command name to look up on PATH.
#
# Returns:
#   0: Command exists.
#   2: Command is missing.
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
kubectl -n "${NAMESPACE}" create job --from=cronjob/${CRONJOB_NAME} "${JOB_NAME}" >/dev/null
echo "Created job: ${JOB_NAME}"

echo "== Wait for restart job completion =="
kubectl -n "${NAMESPACE}" wait --for=condition=complete --timeout=240s "job/${JOB_NAME}" >/dev/null

echo "== Validate rollout completed =="
# The restart Job can succeed before the new Deployment pod is Ready, so check rollout status
# separately to catch broken restarts that only fail after the Job exits.
kubectl -n "${NAMESPACE}" rollout status "deployment/${DEPLOYMENT_NAME}" --timeout=240s >/dev/null

echo "== Restart job logs (tail) =="
kubectl -n "${NAMESPACE}" logs "job/${JOB_NAME}" --tail=100 || true

echo "OK: MCP restart CronJob manual trigger validated"
