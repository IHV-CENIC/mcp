#!/usr/bin/env bash

# Install or update the nightly in-cluster unsorted-media sorter CronJob.
#
# This renders the checked-in CronJob template, packages the sorter entrypoint plus the
# helper-package files into a ConfigMap, and applies the resulting manifest in the target
# namespace.
#
# Common env vars:
#   NAMESPACE, CRONJOB_NAME, ASSET_CONFIGMAP
#   S3_BUCKET, CEPHFS_SOURCE_PATH, S3_OUTPUT_PREFIX, S3_KMZ_PREFIX
#   CRON_SCHEDULE, CRON_TIME_ZONE, SORTER_IMAGE, S3_SECRET_NAME

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=./sort_unsorted_common.sh
source "${REPO_ROOT}/mcp/scripts/sort_unsorted_common.sh"

NAMESPACE="${NAMESPACE:-ihv-cenic}"
CRONJOB_NAME="${CRONJOB_NAME:-ihv-sort-unsorted-nightly}"
ASSET_CONFIGMAP="${ASSET_CONFIGMAP:-ihv-sort-unsorted-assets}"
S3_BUCKET="${S3_BUCKET:-ihv-cenic}"
CEPHFS_SOURCE_PATH="${CEPHFS_SOURCE_PATH:-IHV_UPLOAD/_unsorted}"
S3_OUTPUT_PREFIX="${S3_OUTPUT_PREFIX:-_test}"
SAMPLE_DENSITY="${SAMPLE_DENSITY:-10}"
FOLDER_DENSITY="${FOLDER_DENSITY:-10}"
NO_EXIFTOOL="${NO_EXIFTOOL:-0}"
S3_SECRET_NAME="${S3_SECRET_NAME:-s3-credentials}"
CRON_SCHEDULE="${CRON_SCHEDULE:-0 1 * * *}"
CRON_TIME_ZONE="${CRON_TIME_ZONE:-America/Los_Angeles}"
SORTER_IMAGE="${SORTER_IMAGE:-ihv-sort-unsorted:latest}"
S3_KMZ_PREFIX="${S3_KMZ_PREFIX:-IHV_UPLOAD/GIS/IHV}"

TEMPLATE="${REPO_ROOT}/mcp/k8s/sort-unsorted-cronjob.yaml"
SORTER="${REPO_ROOT}/scripts/ihv_sorter/sort_unsorted_media_by_block.py"
SORTER_HELPER_DIR="${REPO_ROOT}/scripts/ihv_sorter"

sort_unsorted_validate_inputs "CronJob" "${TEMPLATE}" "${SORTER}" "${SORTER_HELPER_DIR}" || exit 1

if ! command -v kubectl >/dev/null 2>&1; then
  echo "kubectl is required" >&2
  exit 1
fi

# Bundle the current sorter script plus helper modules into a ConfigMap so the scheduled pod
# executes the same checked-in code that this repo currently ships.
sort_unsorted_build_configmap_args "${SORTER}" "${SORTER_HELPER_DIR}" || exit 1
configmap_args=("${SORT_UNSORTED_CONFIGMAP_ARGS[@]}")

# Use `create --dry-run=client -o yaml | apply` so repeated installs stay idempotent while still
# packaging the latest checked-in sorter assets into the ConfigMap payload.
kubectl -n "${NAMESPACE}" create configmap "${ASSET_CONFIGMAP}" \
  "${configmap_args[@]}" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null

rendered_yaml="$(mktemp)"
cleanup_rendered() {
  rm -f "${rendered_yaml}"
}
trap cleanup_rendered EXIT

# Render the CronJob template into a temp file rather than mutating the checked-in manifest.
# The substituted YAML is only an apply artifact, which keeps the repo template reviewable and
# lets operators inspect the exact resolved schedule/image/paths for one installation run.
sed \
  -e "s/__CRONJOB_NAME__/${CRONJOB_NAME}/g" \
  -e "s/__NAMESPACE__/${NAMESPACE}/g" \
  -e "s/__ASSET_CONFIGMAP__/${ASSET_CONFIGMAP}/g" \
  -e "s|__S3_BUCKET__|${S3_BUCKET}|g" \
  -e "s|__CEPHFS_SOURCE_PATH__|${CEPHFS_SOURCE_PATH}|g" \
  -e "s|__S3_OUTPUT_PREFIX__|${S3_OUTPUT_PREFIX}|g" \
  -e "s|__S3_KMZ_PREFIX__|${S3_KMZ_PREFIX}|g" \
  -e "s|__SORTER_IMAGE__|${SORTER_IMAGE}|g" \
  -e "s|__SAMPLE_DENSITY__|${SAMPLE_DENSITY}|g" \
  -e "s|__FOLDER_DENSITY__|${FOLDER_DENSITY}|g" \
  -e "s|__NO_EXIFTOOL__|${NO_EXIFTOOL}|g" \
  -e "s|__S3_SECRET_NAME__|${S3_SECRET_NAME}|g" \
  -e "s|__CRON_SCHEDULE__|${CRON_SCHEDULE}|g" \
  -e "s|__CRON_TIME_ZONE__|${CRON_TIME_ZONE}|g" \
  "${TEMPLATE}" > "${rendered_yaml}"

kubectl -n "${NAMESPACE}" apply -f "${rendered_yaml}" >/dev/null

echo "Installed CronJob: ${CRONJOB_NAME}"
echo "Schedule: ${CRON_SCHEDULE} (${CRON_TIME_ZONE})"
echo "Asset ConfigMap: ${ASSET_CONFIGMAP}"
echo "Namespace: ${NAMESPACE}"