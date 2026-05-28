#!/usr/bin/env bash

# Shared shell helpers for the sorter launch scripts.
#
# These helpers keep the ad hoc sorter wrappers aligned on two sensitive behaviors: validating
# that the local sorter sources still exist before submission, and constructing the ConfigMap
# `--from-file` arguments that stage both the main entrypoint and the helper package into the
# in-cluster Job.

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