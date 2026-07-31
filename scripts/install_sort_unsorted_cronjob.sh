#!/usr/bin/env bash

# Install or update the nightly in-cluster unsorted-media sorter CronJob.
#
# This renders the checked-in CronJob template with an immutable sorter image and applies the
# resulting manifest in the target namespace.
#
# Common env vars:
#   NAMESPACE, CRONJOB_NAME
#   S3_BUCKET, CEPHFS_SOURCE_PATH, S3_OUTPUT_PREFIX
#   POSTGRES_HOST, POSTGRES_PORT, POSTGIS_SCHEMA, POSTGIS_BOUNDARY_TYPE
#   CRON_SCHEDULE, CRON_TIME_ZONE, SORTER_IMAGE, S3_SECRET_NAME

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=mcp/scripts/sort_unsorted_common.sh
source "${HERE}/sort_unsorted_common.sh"
# shellcheck source=mcp/scripts/sort_unsorted_manifest.sh
source "${HERE}/sort_unsorted_manifest.sh"

sort_unsorted_load_common_env_defaults
: "${CRONJOB_NAME:=ihv-sort-unsorted-nightly}"
: "${S3_SECRET_NAME:=s3-credentials}"
: "${CRON_SCHEDULE:=0 1 * * *}"
: "${CRON_TIME_ZONE:=America/Los_Angeles}"

sort_unsorted_require_cmd kubectl || exit 1

sort_unsorted_resolve_repo_paths "mcp/k8s/sort-unsorted-cronjob.yaml"

sort_unsorted_build_template_args

# Render the CronJob template through the manifest owner instead of maintaining a local sed
# pipeline for placeholder substitution or node-avoidance patching.
sort_unsorted_apply_rendered_manifest \
	"${NAMESPACE}" \
	"${SORT_UNSORTED_TEMPLATE_PATH}" \
	"CRONJOB_NAME" "${CRONJOB_NAME}" \
	"${SORT_UNSORTED_TEMPLATE_ARGS[@]}" \
	"S3_SECRET_NAME" "${S3_SECRET_NAME}" \
	"CRON_SCHEDULE" "${CRON_SCHEDULE}" \
	"CRON_TIME_ZONE" "${CRON_TIME_ZONE}" || exit 1

echo "Installed CronJob: ${CRONJOB_NAME}"
echo "Schedule: ${CRON_SCHEDULE} (${CRON_TIME_ZONE})"
echo "Image: ${SORTER_IMAGE}"
echo "Namespace: ${NAMESPACE}"
