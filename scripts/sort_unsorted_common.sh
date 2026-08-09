#!/usr/bin/env bash

# Purpose: Supply shared environment defaults and checked-in paths for sorter launchers.
# Usage: Source before sort_unsorted_manifest.sh.
# Outputs: Exports shared defaults and the resolved template path for a Job or CronJob.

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
	: "${SORTER_IMAGE:=gitlab-registry.nrp-nautilus.io/ihv-cenic1/ihv/ihv-sort-unsorted@sha256:ae801fc2b2b02f6ea923c78e0cfd17f77748ec57423fca8aa2fdb7a6d1cde5b7}"
	: "${POSTGRES_HOST:=map-postgis}"
	: "${POSTGRES_PORT:=5432}"
	: "${POSTGIS_SCHEMA:=gis}"
}

# sort_unsorted_resolve_repo_paths populates the checked-in manifest template path.
# Args:
#   $1: Manifest path relative to the repository root.
sort_unsorted_resolve_repo_paths() {
	local manifest_relpath="$1"
	# This is a deliberate shared output read by each sourcing launcher after the call.
	# shellcheck disable=SC2034
	SORT_UNSORTED_TEMPLATE_PATH="${SORT_UNSORTED_REPO_ROOT}/${manifest_relpath}"
}
