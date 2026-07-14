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
	: "${SORTER_IMAGE:=gitlab-registry.nrp-nautilus.io/ihv-cenic1/ihv/ihv-sort-unsorted:20260616-rclone2}"
	: "${POSTGRES_HOST:=map-postgis}"
	: "${POSTGRES_PORT:=5432}"
	: "${POSTGIS_SCHEMA:=gis}"
	: "${POSTGIS_BOUNDARY_TYPE:=vineyard_block}"
}

# sort_unsorted_resolve_repo_paths populates the shared checked-in template and sorter paths.
# Args:
#   $1: manifest path relative to the repo root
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

# sort_unsorted_validate_inputs checks that the required template file, sorter entrypoint,
# helper package directory, shared ihv helper package directory, and GIS helper package
# directories all exist.
#
# Args:
#   $1: Human-readable template label used in error messages.
#   $2: Template file path.
#   $3: Sorter entrypoint path.
#   $4: Helper package directory path.
#   $5: Shared ihv helper package directory path.
#   $6: Shared GIS helper package directory path.
#   $7: Shared map ingestion helper directory path.
#   $8: Shared GIS KML helper directory path.
#
# Returns:
#   0: All required sorter assets exist.
#   1: At least one required file or directory is missing.
sort_unsorted_validate_inputs() {
	local template_label="$1"
	local template_path="$2"
	local sorter_path="$3"
	local helper_dir="$4"
	local ihv_helper_dir="$5"
	local gis_helper_dir="$6"
	local map_ingestion_dir="$7"
	local gis_kml_dir="$8"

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
	if [[ ! -d "${ihv_helper_dir}" ]]; then
		echo "Missing shared ihv helper package: ${ihv_helper_dir}" >&2
		return 1
	fi
	if [[ ! -d "${gis_helper_dir}" ]]; then
		echo "Missing shared GIS helper package: ${gis_helper_dir}" >&2
		return 1
	fi
	if [[ ! -d "${map_ingestion_dir}" ]]; then
		echo "Missing shared map ingestion helper package: ${map_ingestion_dir}" >&2
		return 1
	fi
	if [[ ! -d "${gis_kml_dir}" ]]; then
		echo "Missing shared GIS KML helper package: ${gis_kml_dir}" >&2
		return 1
	fi
	if [[ ! -f "${gis_helper_dir}/coordinate_parsing.py" ]]; then
		echo "Missing shared GIS coordinate parser: ${gis_helper_dir}/coordinate_parsing.py" >&2
		return 1
	fi
	if [[ ! -f "${gis_helper_dir}/text_normalization.py" ]]; then
		echo "Missing shared GIS text normalizer: ${gis_helper_dir}/text_normalization.py" >&2
		return 1
	fi
	if [[ ! -f "${map_ingestion_dir}/__init__.py" ]]; then
		echo "Missing shared map ingestion package initializer: ${map_ingestion_dir}/__init__.py" >&2
		return 1
	fi
	if [[ ! -f "${map_ingestion_dir}/spatial_kml.py" ]]; then
		echo "Missing shared map ingestion KML helper: ${map_ingestion_dir}/spatial_kml.py" >&2
		return 1
	fi
	if [[ ! -f "${gis_kml_dir}/kml_tree_helpers.py" ]]; then
		echo "Missing shared GIS KML tree helper: ${gis_kml_dir}/kml_tree_helpers.py" >&2
		return 1
	fi
}

# sort_unsorted_build_configmap_args populates SORT_UNSORTED_CONFIGMAP_ARGS with the
# --from-file entries needed to create a kubectl ConfigMap for the sorter job.
#
# Args:
#   $1: Sorter entrypoint path.
#   $2: Helper package directory containing Python modules to stage into the Job.
#   $3: Shared ihv helper package directory containing Python modules to stage into the Job.
#   $4: Shared GIS helper package directory containing Python modules to stage into the Job.
#   $5: Shared map ingestion helper directory containing Python modules to stage into the Job.
#   $6: Shared GIS KML helper directory containing Python modules to stage into the Job.
#
# Returns:
#   0: ConfigMap arguments were assembled successfully.
#   1: No helper Python modules were found to stage alongside the sorter entrypoint.
sort_unsorted_build_configmap_args() {
	local sorter_path="$1"
	local helper_dir="$2"
	local ihv_helper_dir="$3"
	local gis_helper_dir="$4"
	local map_ingestion_dir="$5"
	local gis_kml_dir="$6"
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
		if [[ "${base_name}" == "kmz_source.py" ]]; then
			continue
		fi
		SORT_UNSORTED_CONFIGMAP_ARGS+=("--from-file=ihv_sorter__${base_name}=${helper_py}")
	done
	SORT_UNSORTED_CONFIGMAP_ARGS+=(
		--from-file="ihv____init__.py=${ihv_helper_dir}/__init__.py"
		--from-file="ihv__subprocess_helpers.py=${ihv_helper_dir}/subprocess_helpers.py"
		--from-file="GIS_scripts__coordinate_parsing.py=${gis_helper_dir}/coordinate_parsing.py"
		--from-file="GIS_scripts__text_normalization.py=${gis_helper_dir}/text_normalization.py"
		--from-file="map_ingestion____init__.py=${map_ingestion_dir}/__init__.py"
		--from-file="map_ingestion__dji_capture_keys.py=${map_ingestion_dir}/dji_capture_keys.py"
		--from-file="map_ingestion__spatial_kml.py=${map_ingestion_dir}/spatial_kml.py"
		--from-file="GIS_kmz__kml_tree_helpers.py=${gis_kml_dir}/kml_tree_helpers.py"
	)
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
			local rendered_configmap
			rendered_configmap="$(mktemp)"
			kubectl -n "${namespace}" create configmap "${configmap_name}" \
				"$@" \
				--dry-run=client -o yaml >"${rendered_configmap}"
			if ! kubectl -n "${namespace}" replace -f "${rendered_configmap}" >/dev/null 2>&1; then
				kubectl -n "${namespace}" create -f "${rendered_configmap}" >/dev/null
			fi
			rm -f "${rendered_configmap}"
			;;
		*)
			echo "Unsupported sorter ConfigMap staging mode: ${mode}" >&2
			return 2
			;;
	esac
}

# sort_unsorted_patch_rendered_manifest optionally adds node-affinity exclusions to a rendered
# sorter Job/CronJob manifest. Set SORT_UNSORTED_AVOID_NODES to a comma/space separated hostname
# list when a manual retry needs to avoid nodes with known image-pull or S3 connectivity issues.
# Args:
#   $1: rendered manifest path to patch in place
sort_unsorted_patch_rendered_manifest() {
	local rendered_yaml="$1"
	local avoid_nodes_raw="${SORT_UNSORTED_AVOID_NODES:-}"

	if [[ -z "${avoid_nodes_raw//[[:space:],]/}" ]]; then
		return 0
	fi
	sort_unsorted_require_cmd python3 || return 1

	python3 - "${rendered_yaml}" "${avoid_nodes_raw}" <<'PY'
from __future__ import annotations

import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
raw_nodes = sys.argv[2]
nodes: list[str] = []
for token in re.split(r"[\s,]+", raw_nodes.strip()):
    if not token:
        continue
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", token):
        raise SystemExit(f"Invalid Kubernetes node hostname in SORT_UNSORTED_AVOID_NODES: {token}")
    if token not in nodes:
        nodes.append(token)

if not nodes:
    raise SystemExit(0)

text = path.read_text(encoding="utf-8")
pattern = re.compile(
    r"(?m)^(?P<indent> *)nodeSelector:\n(?P=indent)  kubernetes\.io/arch: amd64\n"
)
match = pattern.search(text)
if match is None:
    raise SystemExit("Could not find sorter nodeSelector block to patch")

indent = match.group("indent")
values = "".join(f"{indent}                  - {node}\n" for node in nodes)
affinity = (
    f"{indent}affinity:\n"
    f"{indent}  nodeAffinity:\n"
    f"{indent}    requiredDuringSchedulingIgnoredDuringExecution:\n"
    f"{indent}      nodeSelectorTerms:\n"
    f"{indent}        - matchExpressions:\n"
    f"{indent}            - key: kubernetes.io/hostname\n"
    f"{indent}              operator: NotIn\n"
    f"{indent}              values:\n"
    f"{values}"
)
text = text[: match.end()] + affinity + text[match.end() :]
path.write_text(text, encoding="utf-8")
PY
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
		"POSTGRES_HOST" "${POSTGRES_HOST}"
		"POSTGRES_PORT" "${POSTGRES_PORT}"
		"POSTGIS_SCHEMA" "${POSTGIS_SCHEMA}"
		"POSTGIS_BOUNDARY_TYPE" "${POSTGIS_BOUNDARY_TYPE}"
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
#   $5: shared ihv helper directory path
#   $6: shared GIS helper directory path
#   $7: shared map ingestion helper directory path
#   $8: shared GIS KML helper directory path
#   $9: namespace
#   $10: ConfigMap name
#   $11: ConfigMap staging mode (create|apply)
sort_unsorted_prepare_manifest_assets() {
	local template_label="$1"
	local template_path="$2"
	local sorter_path="$3"
	local helper_dir="$4"
	local ihv_helper_dir="$5"
	local gis_helper_dir="$6"
	local map_ingestion_dir="$7"
	local gis_kml_dir="$8"
	local namespace="$9"
	local configmap_name="${10}"
	local configmap_mode="${11}"

	sort_unsorted_validate_inputs \
		"${template_label}" \
		"${template_path}" \
		"${sorter_path}" \
		"${helper_dir}" \
		"${ihv_helper_dir}" \
		"${gis_helper_dir}" \
		"${map_ingestion_dir}" \
		"${gis_kml_dir}" || return 1
	sort_unsorted_build_configmap_args \
		"${sorter_path}" \
		"${helper_dir}" \
		"${ihv_helper_dir}" \
		"${gis_helper_dir}" \
		"${map_ingestion_dir}" \
		"${gis_kml_dir}" || return 1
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
		sort_unsorted_patch_rendered_manifest "${rendered_yaml}" || exit_code=$?
		if [[ "${exit_code}" -eq 0 ]]; then
			kubectl -n "${namespace}" apply -f "${rendered_yaml}" >/dev/null || exit_code=$?
		fi
	else
		exit_code=$?
	fi
	rm -f "${rendered_yaml}"
	return "${exit_code}"
}
