#!/usr/bin/env bash

# Purpose: Supply shared environment defaults and checked-in paths for sorter launchers.
# Usage: Source before sort_unsorted_asset_configmap.sh and sort_unsorted_manifest.sh.
# Outputs: Exports resolved template and staged-package paths for a selected Job or CronJob.

SORT_UNSORTED_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SORT_UNSORTED_REPO_ROOT="$(cd "${SORT_UNSORTED_COMMON_DIR}/../.." && pwd)"

# shellcheck source=splat/scripts/common_manifest_jobs.sh
source "${SORT_UNSORTED_REPO_ROOT}/splat/scripts/common_manifest_jobs.sh"

# sort_unsorted_require_cmd fails fast when one required local CLI dependency is unavailable.
# Args:
#   $1: Command name to look up on PATH.
# Returns:
#   0: The command is available.
#   1: The command is not available.
sort_unsorted_require_cmd() {
	local cmd="$1"
	if ! command -v "$cmd" >/dev/null 2>&1; then
		echo "Missing required command: ${cmd}" >&2
		return 1
	fi
}

# sort_unsorted_load_common_env_defaults populates the runtime defaults shared by the manual Job
# trigger and nightly CronJob installer.
sort_unsorted_load_common_env_defaults() {
	: "${NAMESPACE:=ihv-cenic}"
	: "${S3_BUCKET:=ihv-cenic}"
	: "${CEPHFS_SOURCE_PATH:=IHV_UPLOAD/_unsorted}"
	: "${S3_OUTPUT_PREFIX:=_test}"
	: "${SAMPLE_DENSITY:=10}"
	: "${FOLDER_DENSITY:=10}"
	: "${NO_EXIFTOOL:=0}"
	: "${SORTER_IMAGE:=gitlab-registry.nrp-nautilus.io/ihv-cenic1/ihv/ihv-sort-unsorted:20260616-rclone2}"
	: "${POSTGRES_HOST:=map-postgis}"
	: "${POSTGRES_PORT:=5432}"
	: "${POSTGIS_SCHEMA:=gis}"
	: "${POSTGIS_BOUNDARY_TYPE:=vineyard_block}"
}

# sort_unsorted_resolve_repo_paths populates checked-in template and sorter paths.
# Args:
#   $1: Manifest path relative to the repository root.
sort_unsorted_resolve_repo_paths() {
	local manifest_relpath="$1"
	SORT_UNSORTED_TEMPLATE_PATH="${SORT_UNSORTED_REPO_ROOT}/${manifest_relpath}"
	SORT_UNSORTED_SORTER_PATH="${SORT_UNSORTED_REPO_ROOT}/scripts/ihv_sorter/sort_unsorted_media_by_block.py"
	SORT_UNSORTED_HELPER_DIR="${SORT_UNSORTED_REPO_ROOT}/scripts/ihv_sorter"
	SORT_UNSORTED_IHV_HELPER_DIR="${SORT_UNSORTED_REPO_ROOT}/mcp/src/ihv"
	SORT_UNSORTED_GIS_HELPER_DIR="${SORT_UNSORTED_REPO_ROOT}/GIS/scripts"
	SORT_UNSORTED_MAP_INGESTION_DIR="${SORT_UNSORTED_REPO_ROOT}/map/ingestion"
	SORT_UNSORTED_GIS_KML_DIR="${SORT_UNSORTED_REPO_ROOT}/GIS/kmz"
}
