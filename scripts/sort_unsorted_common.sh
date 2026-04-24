#!/usr/bin/env bash

# Shared shell helpers for the sorter launch scripts.

# sort_unsorted_validate_inputs checks that the required template file, sorter entrypoint,
# and helper package directory all exist; exits with a message on the first missing item.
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
	for helper_py in "${helper_py_files[@]}"; do
		base_name="$(basename "${helper_py}")"
		SORT_UNSORTED_CONFIGMAP_ARGS+=("--from-file=ihv_sorter__${base_name}=${helper_py}")
	done
}