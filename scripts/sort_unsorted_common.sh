#!/usr/bin/env bash

# Shared shell helpers for the sorter launch scripts.
#
# These helpers keep the ad hoc sorter wrappers aligned on two sensitive behaviors: validating
# that the local sorter sources still exist before submission, and constructing the ConfigMap
# `--from-file` arguments that stage both the main entrypoint and the helper package into the
# in-cluster Job.

SORT_UNSORTED_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SORT_UNSORTED_REPO_ROOT="$(cd "${SORT_UNSORTED_COMMON_DIR}/../.." && pwd)"

# shellcheck source=../../splat/scripts/common.sh
source "${SORT_UNSORTED_REPO_ROOT}/splat/scripts/common.sh"

# sort_unsorted_require_cmd fails fast when one required local CLI dependency is unavailable.
# Args:
#   $1: Command name to look up on PATH.
sort_unsorted_require_cmd() {
	local cmd="$1"
	if ! command -v "$cmd" >/dev/null 2>&1; then
		echo "Missing required command: ${cmd}" >&2
		return 1
	fi
}

# sort_unsorted_load_common_env_defaults populates the shared runtime defaults used by both the
# manual Job trigger and the nightly CronJob installer.
sort_unsorted_load_common_env_defaults() {
	: "${NAMESPACE:=ihv-cenic}"
	: "${S3_BUCKET:=ihv-cenic}"
	: "${CEPHFS_SOURCE_PATH:=IHV_UPLOAD/_unsorted}"
	: "${S3_OUTPUT_PREFIX:=_test}"
	: "${SAMPLE_DENSITY:=10}"
	: "${FOLDER_DENSITY:=10}"
	: "${NO_EXIFTOOL:=0}"
	: "${SORTER_IMAGE:=ihv-sort-unsorted:latest}"
	: "${S3_KMZ_PREFIX:=IHV_UPLOAD/GIS/IHV}"
}

# sort_unsorted_resolve_repo_paths populates the shared checked-in template and sorter paths.
# Args:
#   $1: manifest path relative to the repo root
sort_unsorted_resolve_repo_paths() {
	local manifest_relpath="$1"
	SORT_UNSORTED_TEMPLATE_PATH="${SORT_UNSORTED_REPO_ROOT}/${manifest_relpath}"
	SORT_UNSORTED_SORTER_PATH="${SORT_UNSORTED_REPO_ROOT}/scripts/ihv_sorter/sort_unsorted_media_by_block.py"
	SORT_UNSORTED_HELPER_DIR="${SORT_UNSORTED_REPO_ROOT}/scripts/ihv_sorter"
}

# sort_unsorted_validate_inputs checks that the required template file, sorter entrypoint,
# and helper package directory all exist.
#
# Args:
#   $1: Human-readable template label used in error messages.
#   $2: Template file path.
#   $3: Sorter entrypoint path.
#   $4: Helper package directory path.
#
# Returns:
#   0: All required sorter assets exist.
#   1: At least one required file or directory is missing.
sort_unsorted_validate_inputs() {
	local template_label="$1"
	local template_path="$2"
	local sorter_path="$3"
	local helper_dir="$4"

	if [[ ! -f "${template_path}" ]]; then
		echo "Missing ${template_label} template: ${template_path}" >&2
		return 1
	fi
	if [[ ! -f "${sorter_path}" ]]; then
		echo "Missing sorter script: ${sorter_path}" >&2
		return 1
	fi
	if [[ ! -d "${helper_dir}" ]]; then
		echo "Missing sorter helper package: ${helper_dir}" >&2
		return 1
	fi
}

# sort_unsorted_build_configmap_args populates SORT_UNSORTED_CONFIGMAP_ARGS with the
# --from-file entries needed to create a kubectl ConfigMap for the sorter job.
#
# Args:
#   $1: Sorter entrypoint path.
#   $2: Helper package directory containing Python modules to stage into the Job.
#
# Returns:
#   0: ConfigMap arguments were assembled successfully.
#   1: No helper Python modules were found to stage alongside the sorter entrypoint.
sort_unsorted_build_configmap_args() {
	local sorter_path="$1"
	local helper_dir="$2"
	local helper_py
	local base_name
	local -a helper_py_files=()

	SORT_UNSORTED_CONFIGMAP_ARGS=()

	shopt -s nullglob
	helper_py_files=("${helper_dir}"/*.py)
	shopt -u nullglob

	if [[ ${#helper_py_files[@]} -eq 0 ]]; then
		echo "No sorter helper Python files found in ${helper_dir}" >&2
		return 1
	fi

	SORT_UNSORTED_CONFIGMAP_ARGS=(
		--from-file="sort_unsorted_media_by_block.py=${sorter_path}"
	)
	# Prefix helper module keys with `ihv_sorter__` so the Job-side bootstrap can reconstruct the
	# package layout deterministically without relying on the original local directory structure.
	for helper_py in "${helper_py_files[@]}"; do
		base_name="$(basename "${helper_py}")"
		SORT_UNSORTED_CONFIGMAP_ARGS+=("--from-file=ihv_sorter__${base_name}=${helper_py}")
	done
}

# sort_unsorted_stage_configmap creates or idempotently applies one sorter asset ConfigMap.
# Args:
#   $1: namespace
#   $2: ConfigMap name
#   $3: staging mode (create|apply)
#   $@: kubectl --from-file args after the first 3 args
sort_unsorted_stage_configmap() {
	local namespace="$1"
	local configmap_name="$2"
	local mode="$3"
	shift 3

	case "${mode}" in
		create)
			kubectl -n "${namespace}" create configmap "${configmap_name}" "$@" >/dev/null
			;;
		apply)
			kubectl -n "${namespace}" create configmap "${configmap_name}" \
				"$@" \
				--dry-run=client -o yaml | kubectl apply -f - >/dev/null
			;;
		*)
			echo "Unsupported sorter ConfigMap staging mode: ${mode}" >&2
			return 2
			;;
	esac
}

# sort_unsorted_build_common_template_args populates SORT_UNSORTED_TEMPLATE_ARGS with the
# placeholder/value pairs shared by the manual Job and nightly CronJob manifests.
# Args:
#   $1: asset ConfigMap name
sort_unsorted_build_common_template_args() {
	local asset_configmap="$1"

	SORT_UNSORTED_TEMPLATE_ARGS=(
		"NAMESPACE" "${NAMESPACE}"
		"ASSET_CONFIGMAP" "${asset_configmap}"
		"S3_BUCKET" "${S3_BUCKET}"
		"CEPHFS_SOURCE_PATH" "${CEPHFS_SOURCE_PATH}"
		"S3_OUTPUT_PREFIX" "${S3_OUTPUT_PREFIX}"
		"S3_KMZ_PREFIX" "${S3_KMZ_PREFIX}"
		"SORTER_IMAGE" "${SORTER_IMAGE}"
		"SAMPLE_DENSITY" "${SAMPLE_DENSITY}"
		"FOLDER_DENSITY" "${FOLDER_DENSITY}"
		"NO_EXIFTOOL" "${NO_EXIFTOOL}"
	)
}

# sort_unsorted_prepare_manifest_assets validates the local sorter assets, stages the requested
# ConfigMap, and populates the shared manifest placeholder bundle for the caller.
# Args:
#   $1: human-readable template label
#   $2: template path
#   $3: sorter entrypoint path
#   $4: sorter helper directory path
#   $5: namespace
#   $6: ConfigMap name
#   $7: ConfigMap staging mode (create|apply)
sort_unsorted_prepare_manifest_assets() {
	local template_label="$1"
	local template_path="$2"
	local sorter_path="$3"
	local helper_dir="$4"
	local namespace="$5"
	local configmap_name="$6"
	local configmap_mode="$7"

	sort_unsorted_validate_inputs \
		"${template_label}" \
		"${template_path}" \
		"${sorter_path}" \
		"${helper_dir}" || return 1
	sort_unsorted_build_configmap_args "${sorter_path}" "${helper_dir}" || return 1
	sort_unsorted_stage_configmap \
		"${namespace}" \
		"${configmap_name}" \
		"${configmap_mode}" \
		"${SORT_UNSORTED_CONFIGMAP_ARGS[@]}" || return 1
	sort_unsorted_build_common_template_args "${configmap_name}"
}

# sort_unsorted_apply_rendered_manifest renders one sorter Job/CronJob template to a temp file
# and applies it into the requested namespace.
# Args:
#   $1: namespace
#   $2: template path
#   $@: placeholder/value pairs after the first 2 args
sort_unsorted_apply_rendered_manifest() {
	local namespace="$1"
	local template_path="$2"
	local rendered_yaml exit_code=0
	shift 2

	rendered_yaml="$(mktemp)"
	if render_placeholder_template "${template_path}" "$@" >"${rendered_yaml}"; then
		kubectl -n "${namespace}" apply -f "${rendered_yaml}" >/dev/null || exit_code=$?
	else
		exit_code=$?
	fi
	rm -f "${rendered_yaml}"
	return "${exit_code}"
}