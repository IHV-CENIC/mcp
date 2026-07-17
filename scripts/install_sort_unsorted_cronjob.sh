#!/usr/bin/env bash

# Install or update the nightly in-cluster unsorted-media sorter CronJob.
#
# This renders the checked-in CronJob template, packages the sorter entrypoint plus the
# helper-package files into a ConfigMap, and applies the resulting manifest in the target
# namespace.
#
# Common env vars:
#   NAMESPACE, CRONJOB_NAME, ASSET_CONFIGMAP
#   S3_BUCKET, CEPHFS_SOURCE_PATH, S3_OUTPUT_PREFIX
#   POSTGRES_HOST, POSTGRES_PORT, POSTGIS_SCHEMA, POSTGIS_BOUNDARY_TYPE
#   CRON_SCHEDULE, CRON_TIME_ZONE, SORTER_IMAGE, S3_SECRET_NAME

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=mcp/scripts/sort_unsorted_common.sh
source "${HERE}/sort_unsorted_common.sh"
# shellcheck source=mcp/scripts/sort_unsorted_asset_configmap.sh
source "${HERE}/sort_unsorted_asset_configmap.sh"
# shellcheck source=mcp/scripts/sort_unsorted_manifest.sh
source "${HERE}/sort_unsorted_manifest.sh"

sort_unsorted_load_common_env_defaults
: "${CRONJOB_NAME:=ihv-sort-unsorted-nightly}"
: "${ASSET_CONFIGMAP:=ihv-sort-unsorted-assets}"
: "${S3_SECRET_NAME:=s3-credentials}"
: "${CRON_SCHEDULE:=0 1 * * *}"
: "${CRON_TIME_ZONE:=America/Los_Angeles}"

sort_unsorted_require_cmd kubectl || exit 1

sort_unsorted_resolve_repo_paths "mcp/k8s/sort-unsorted-cronjob.yaml"

# Validate and stage checked-in sorter assets before building the manifest argument bundle.
sort_unsorted_stage_assets \
	"CronJob" \
	"${SORT_UNSORTED_TEMPLATE_PATH}" \
	"${SORT_UNSORTED_SORTER_PATH}" \
	"${SORT_UNSORTED_HELPER_DIR}" \
	"${SORT_UNSORTED_IHV_HELPER_DIR}" \
	"${SORT_UNSORTED_GIS_HELPER_DIR}" \
	"${SORT_UNSORTED_MAP_INGESTION_DIR}" \
	"${SORT_UNSORTED_GIS_KML_DIR}" \
	"${NAMESPACE}" \
	"${ASSET_CONFIGMAP}" \
	"apply" || exit 1
sort_unsorted_build_template_args "${ASSET_CONFIGMAP}"

# Render the CronJob template through the manifest owner instead of maintaining a local sed
# pipeline for placeholder substitution or node-avoidance patching.
sort_unsorted_apply_rendered_manifest \
	"${NAMESPACE}" \
	"${SORT_UNSORTED_TEMPLATE_PATH}" \
	"CRONJOB_NAME" "${CRONJOB_NAME}" \
	"${SORT_UNSORTED_TEMPLATE_ARGS[@]}" \
	"S3_SECRET_NAME" "${S3_SECRET_NAME}" \
	"CRON_SCHEDULE" "${CRON_SCHEDULE}" \
	"CRON_TIME_ZONE" "${CRON_TIME_ZONE}"

echo "Installed CronJob: ${CRONJOB_NAME}"
echo "Schedule: ${CRON_SCHEDULE} (${CRON_TIME_ZONE})"
echo "Asset ConfigMap: ${ASSET_CONFIGMAP}"
echo "Namespace: ${NAMESPACE}"
