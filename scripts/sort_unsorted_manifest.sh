#!/usr/bin/env bash

# Purpose: Render, patch, and apply sort-unsorted Job or CronJob manifests.
# Usage: Source after sort_unsorted_common.sh, then build template args and apply a manifest.
# Inputs: A checked-in manifest template plus the placeholder/value pairs supplied by the caller.
# Side effects: Writes a temporary rendered manifest and applies it through kubectl.

# sort_unsorted_patch_rendered_manifest optionally adds node-affinity exclusions to a rendered
# sorter Job/CronJob manifest. Set SORT_UNSORTED_AVOID_NODES to a comma/space separated hostname
# list when a manual retry needs to avoid nodes with known image-pull or S3 connectivity issues.
# Args:
#   $1: Rendered manifest path to patch in place.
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
node_affinity_header = f"{indent}affinity:\n{indent}  nodeAffinity:\n"
existing_affinity = text[match.end() :].startswith(node_affinity_header)
required = (
    f"{indent}    requiredDuringSchedulingIgnoredDuringExecution:\n"
    f"{indent}      nodeSelectorTerms:\n"
    f"{indent}        - matchExpressions:\n"
    f"{indent}            - key: kubernetes.io/hostname\n"
    f"{indent}              operator: NotIn\n"
    f"{indent}              values:\n"
    f"{values}"
)
if existing_affinity:
    insert_at = match.end() + len(node_affinity_header)
    text = text[:insert_at] + required + text[insert_at:]
else:
    text = text[: match.end()] + node_affinity_header + required + text[match.end() :]
path.write_text(text, encoding="utf-8")
PY
}

# sort_unsorted_build_template_args populates SORT_UNSORTED_TEMPLATE_ARGS with the placeholder
# pairs shared by manual Job and nightly CronJob manifests.
sort_unsorted_build_template_args() {
	# This is a deliberate shared array read by each sourcing launcher after the call.
	# shellcheck disable=SC2034
	SORT_UNSORTED_TEMPLATE_ARGS=(
		"NAMESPACE" "${NAMESPACE}"
		"S3_BUCKET" "${S3_BUCKET}"
		"CEPHFS_SOURCE_PATH" "${CEPHFS_SOURCE_PATH}"
		"S3_OUTPUT_PREFIX" "${S3_OUTPUT_PREFIX}"
		"POSTGRES_HOST" "${POSTGRES_HOST}"
		"POSTGRES_PORT" "${POSTGRES_PORT}"
		"POSTGIS_SCHEMA" "${POSTGIS_SCHEMA}"
		"SORTER_IMAGE" "${SORTER_IMAGE}"
		"SAMPLE_DENSITY" "${SAMPLE_DENSITY}"
		"FOLDER_DENSITY" "${FOLDER_DENSITY}"
		"NO_EXIFTOOL" "${NO_EXIFTOOL}"
	)
}

# sort_unsorted_apply_rendered_manifest renders one sorter Job/CronJob template to a temporary
# file, applies any requested node exclusion, and submits it into the requested namespace.
# Args:
#   $1: Namespace.
#   $2: Template path.
#   $@: Placeholder/value pairs after the first two arguments.
# Returns:
#   0: The rendered manifest was applied successfully.
#   Non-zero: Template rendering, manifest patching, or kubectl apply failed.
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
