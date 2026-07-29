#!/usr/bin/env bash

# Purpose: Validate local sorter assets and stage them in a Kubernetes ConfigMap.
# Usage: Source after sort_unsorted_common.sh, then call sort_unsorted_stage_assets.
# Inputs: The caller supplies the checked-in template and all staged sorter-package paths.
# Side effects: Creates or updates the requested ConfigMap through kubectl.

# sort_unsorted_validate_assets checks that the template, sorter entrypoint, and every staged
# helper package still exist before the caller sends an incomplete ConfigMap to the cluster.
# Args:
#   $1: Human-readable template label used in error messages.
#   $2: Template file path.
#   $3: Sorter entrypoint path.
#   $4: Sorter helper package directory path.
#   $5: Shared ihv helper package directory path.
#   $6: Shared GIS helper package directory path.
#   $7: Shared map-ingestion helper directory path.
#   $8: Shared GIS KML helper directory path.
# Returns:
#   0: All required sorter assets exist.
#   1: At least one required file or directory is missing.
sort_unsorted_validate_assets() {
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
	if [[ ! -f "$(dirname "${helper_dir}")/s3_object_metadata.py" ]]; then
		echo "Missing shared S3 object metadata helper: $(dirname "${helper_dir}")/s3_object_metadata.py" >&2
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
# Args:
#   $1: Sorter entrypoint path.
#   $2: Helper package directory containing Python modules to stage into the Job.
#   $3: Shared ihv helper package directory containing Python modules to stage into the Job.
#   $4: Shared GIS helper package directory containing Python modules to stage into the Job.
#   $5: Shared map-ingestion helper directory containing Python modules to stage into the Job.
#   $6: Shared GIS KML helper directory containing Python modules to stage into the Job.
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
	local scripts_package_init
	local scripts_s3_object_metadata
	local -a helper_py_files=()

	SORT_UNSORTED_CONFIGMAP_ARGS=()

	shopt -s nullglob
	helper_py_files=("${helper_dir}"/*.py)
	shopt -u nullglob

	if [[ ${#helper_py_files[@]} -eq 0 ]]; then
		echo "No sorter helper Python files found in ${helper_dir}" >&2
		return 1
	fi
	# The Job imports the sorter through the repository's canonical ``scripts`` package.
	scripts_package_init="$(dirname "${helper_dir}")/__init__.py"
	scripts_s3_object_metadata="$(dirname "${helper_dir}")/s3_object_metadata.py"

	SORT_UNSORTED_CONFIGMAP_ARGS=(
		--from-file="sort_unsorted_media_by_block.py=${sorter_path}"
	)
	# Prefix helper module keys with `ihv_sorter__` so the Job can reconstruct the package layout
	# deterministically without relying on the original local directory structure.
	for helper_py in "${helper_py_files[@]}"; do
		base_name="$(basename "${helper_py}")"
		if [[ "${base_name}" == "kmz_source.py" ]]; then
			continue
		fi
		SORT_UNSORTED_CONFIGMAP_ARGS+=("--from-file=ihv_sorter__${base_name}=${helper_py}")
	done
	SORT_UNSORTED_CONFIGMAP_ARGS+=(
		--from-file="scripts____init__.py=${scripts_package_init}"
		--from-file="scripts__s3_object_metadata.py=${scripts_s3_object_metadata}"
		--from-file="ihv____init__.py=${ihv_helper_dir}/__init__.py"
		--from-file="ihv__subprocess_helpers.py=${ihv_helper_dir}/subprocess_helpers.py"
		--from-file="GIS_scripts__coordinate_parsing.py=${gis_helper_dir}/coordinate_parsing.py"
		--from-file="GIS_scripts__text_normalization.py=${gis_helper_dir}/text_normalization.py"
		--from-file="map_ingestion____init__.py=${map_ingestion_dir}/__init__.py"
		--from-file="map_ingestion__spatial_kml.py=${map_ingestion_dir}/spatial_kml.py"
		--from-file="GIS_kmz__kml_tree_helpers.py=${gis_kml_dir}/kml_tree_helpers.py"
	)
}

# sort_unsorted_stage_configmap creates or idempotently applies one sorter asset ConfigMap.
# Args:
#   $1: Namespace.
#   $2: ConfigMap name.
#   $3: Staging mode (create|apply).
#   $@: kubectl --from-file arguments after the first three arguments.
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

# sort_unsorted_stage_assets validates local sorter sources and stages their ConfigMap payload.
# Args:
#   $1: Human-readable template label.
#   $2: Template file path.
#   $3: Sorter entrypoint path.
#   $4: Sorter helper directory path.
#   $5: Shared ihv helper directory path.
#   $6: Shared GIS helper directory path.
#   $7: Shared map-ingestion helper directory path.
#   $8: Shared GIS KML helper directory path.
#   $9: Namespace.
#   $10: ConfigMap name.
#   $11: ConfigMap staging mode (create|apply).
# Returns:
#   0: The validated source bundle was staged.
#   1: Validation, ConfigMap argument construction, or staging failed.
sort_unsorted_stage_assets() {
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

	sort_unsorted_validate_assets \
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
		"${SORT_UNSORTED_CONFIGMAP_ARGS[@]}"
}
