#!/usr/bin/env bash
set -euo pipefail

# Build and push an MCP-family image inside Kubernetes from a minimal repo context.
#
# Usage:
#   TAG=20260609-mcp-gpu bash mcp/scripts/build_mcp_image_in_k8s.sh
#
# Sorter runtime image example:
#   IMAGE_NAME=ihv-sort-unsorted TAG=20260616-rclone2 \
#     DOCKERFILE=mcp/Dockerfile.sort-unsorted bash mcp/scripts/build_mcp_image_in_k8s.sh
#
# Optional environment:
#   K8S_NAMESPACE            Namespace for upload/build Jobs (default: ihv-cenic)
#   REGISTRY_REPO            Destination registry repo prefix
#   IMAGE_NAME               Destination image name (default: ihv-mcp-gpu)
#   TAG                      Published image tag (default: yyyymmdd-hhmmss)
#   DOCKERFILE               Dockerfile path in the build context (default: mcp/Dockerfile.gpu)
#   S3_SECRET_NAME           Secret used for S3 build-context upload
#   S3_CONTEXT_BUCKET        Bucket for the temporary build-context tarball
#   S3_CONTEXT_KEY_PREFIX    S3 key prefix for the uploaded build-context tarball
#   REGISTRY_SECRET_NAME     Registry Secret for image publication auth
#   KANIKO_IMAGE             Kaniko executor image
#   IMAGE_ARCHIVE_PUBLISHER_IMAGE  Canonical image-archive publisher image
#   SKIP_CONTEXT_UPLOAD      Set to 1 to reuse an existing S3 context object
#   WAIT_FOR_COMPLETION      Set to 0 to submit the build and return immediately

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "${here}/../.." && pwd)"

# shellcheck source=../../splat/scripts/manifest_rendering.sh
source "${root}/splat/scripts/manifest_rendering.sh"
# shellcheck source=../../scripts/k8s_runtime_images.sh
source "${root}/scripts/k8s_runtime_images.sh"
# shellcheck source=../../scripts/k8s_image_build_common.sh
source "${root}/scripts/k8s_image_build_common.sh"

: "${K8S_NAMESPACE:=ihv-cenic}"
: "${REGISTRY_REPO:=gitlab-registry.nrp-nautilus.io/ihv-cenic1/ihv}"
: "${IMAGE_NAME:=ihv-mcp-gpu}"
: "${TAG:=$(date +%Y%m%d-%H%M%S)}"
: "${DOCKERFILE:=mcp/Dockerfile.gpu}"
: "${S3_SECRET_NAME:=s3-credentials}"
: "${S3_CONTEXT_BUCKET:=ihv-cenic}"
: "${S3_CONTEXT_KEY_PREFIX:=buildctx}"
: "${REGISTRY_SECRET_NAME:=gitlab-registry-push}"
: "${KANIKO_IMAGE:=gcr.io/kaniko-project/executor:v1.24.0-slim}"
: "${IMAGE_ARCHIVE_PUBLISHER_IMAGE:=$(image_archive_publisher_default_image)}"
: "${SKIP_CONTEXT_UPLOAD:=0}"
: "${WAIT_FOR_COMPLETION:=1}"

k8s_image_require_cmd kubectl
k8s_image_require_cmd python3
k8s_image_require_cmd tar

[[ -f "${root}/${DOCKERFILE}" ]] || {
	echo "Missing Dockerfile: ${root}/${DOCKERFILE}" >&2
	exit 2
}
[[ -f "${root}/requirements.txt" ]] || {
	echo "Missing requirements.txt" >&2
	exit 2
}
[[ -d "${root}/mcp" ]] || {
	echo "Missing mcp directory" >&2
	exit 2
}
[[ -f "${root}/mcp/k8s/build-mcp-image.kaniko.job.yaml" ]] || {
	echo "Missing Kaniko Job template" >&2
	exit 2
}
[[ -f "${root}/splat/scripts/upload_buildctx_from_archive.sh" ]] || {
	echo "Missing upload helper: ${root}/splat/scripts/upload_buildctx_from_archive.sh" >&2
	exit 2
}

TAG="$(k8s_image_sanitize_tag "${TAG}")"
[[ -n "${TAG}" ]] || {
	echo "Resolved empty tag after sanitization." >&2
	exit 2
}

destination_image="${REGISTRY_REPO}/${IMAGE_NAME}:${TAG}"
job_name="$(k8s_image_sanitize_k8s_name "build-${IMAGE_NAME}-${TAG}-$(date +%H%M%S)")"
s3_context_key="${S3_CONTEXT_KEY_PREFIX%/}/${IMAGE_NAME}-${TAG}.tgz"

tmpdir="$(mktemp -d)"
trap 'rm -rf "${tmpdir}"' EXIT

mkdir -p "${tmpdir}/context"
cp "${root}/requirements.txt" "${tmpdir}/context/requirements.txt"
mkdir -p "${tmpdir}/context/mcp"
cp "${root}/mcp/Dockerfile" "${tmpdir}/context/mcp/Dockerfile"
cp "${root}/mcp/Dockerfile.gpu" "${tmpdir}/context/mcp/Dockerfile.gpu"
mkdir -p "${tmpdir}/context/$(dirname "${DOCKERFILE}")"
cp "${root}/${DOCKERFILE}" "${tmpdir}/context/${DOCKERFILE}"
cp -R "${root}/mcp/src" "${tmpdir}/context/mcp/src"
cp -R "${root}/mcp/scripts" "${tmpdir}/context/mcp/scripts"
mkdir -p "${tmpdir}/context/scripts"
cp "${root}/scripts/__init__.py" "${tmpdir}/context/scripts/__init__.py"
cp "${root}/scripts/environment.py" "${tmpdir}/context/scripts/environment.py"
cp "${root}/scripts/numeric_values.py" "${tmpdir}/context/scripts/numeric_values.py"
cp "${root}/scripts/time_helpers.py" "${tmpdir}/context/scripts/time_helpers.py"
if [[ "${DOCKERFILE}" == "scripts/k8s/Dockerfile.image-archive-publisher" ]]; then
	mkdir -p "${tmpdir}/context/scripts/k8s"
	cp "${root}/scripts/k8s/publish_image_archive.sh" \
		"${tmpdir}/context/scripts/k8s/publish_image_archive.sh"
	cp "${root}/scripts/k8s/publish_image_directory_chunks.sh" \
		"${tmpdir}/context/scripts/k8s/publish_image_directory_chunks.sh"
fi
if [[ "${DOCKERFILE}" == "mcp/Dockerfile.sort-unsorted" ]]; then
	# shellcheck source=../../scripts/failure_logging_asset_paths.sh
	source "${root}/scripts/failure_logging_asset_paths.sh"
	mkdir -p \
		"${tmpdir}/context/GIS" \
		"${tmpdir}/context/map"
	cp -R "${root}/GIS/kmz" "${tmpdir}/context/GIS/kmz"
	cp -R "${root}/GIS/scripts" "${tmpdir}/context/GIS/scripts"
	cp "${root}/map/__init__.py" "${tmpdir}/context/map/__init__.py"
	cp "${root}/map/postgres_json.py" "${tmpdir}/context/map/postgres_json.py"
	cp -R "${root}/map/ingestion" "${tmpdir}/context/map/ingestion"
	cp "${root}/scripts/install_aws_cli.sh" "${tmpdir}/context/scripts/install_aws_cli.sh"
	cp "${root}/scripts/install_exiftool.sh" "${tmpdir}/context/scripts/install_exiftool.sh"
	cp "${root}/scripts/install_rclone.sh" "${tmpdir}/context/scripts/install_rclone.sh"
	cp "${root}/scripts/numeric_values.py" "${tmpdir}/context/scripts/numeric_values.py"
	cp "${root}/scripts/s3_cli.py" "${tmpdir}/context/scripts/s3_cli.py"
	cp "${root}/scripts/s3_object_metadata.py" "${tmpdir}/context/scripts/s3_object_metadata.py"
	cp "${root}/scripts/s3_uri.py" "${tmpdir}/context/scripts/s3_uri.py"
	cp "${root}/scripts/text_values.py" "${tmpdir}/context/scripts/text_values.py"
	cp -R "${root}/scripts/ihv_sorter" "${tmpdir}/context/scripts/ihv_sorter"
	while IFS= read -r relative_path; do
		case "${relative_path}" in
		*.py)
			mkdir -p "${tmpdir}/context/$(dirname "${relative_path}")"
			cp "${root}/${relative_path}" "${tmpdir}/context/${relative_path}"
			;;
		esac
	done < <(failure_logging_asset_paths)
fi
find "${tmpdir}/context" -type d -name __pycache__ -prune -exec rm -rf {} +
find "${tmpdir}/context" -type f -name '*.pyc' -delete
tar -czf "${tmpdir}/mcp-context.tgz" -C "${tmpdir}/context" .

if [[ "${SKIP_CONTEXT_UPLOAD}" != "1" ]]; then
	ARCHIVE_PATH="${tmpdir}/mcp-context.tgz" \
		K8S_NAMESPACE="${K8S_NAMESPACE}" \
		S3_SECRET_NAME="${S3_SECRET_NAME}" \
		S3_CONTEXT_BUCKET="${S3_CONTEXT_BUCKET}" \
		S3_CONTEXT_KEY="${s3_context_key}" \
		bash "${root}/splat/scripts/upload_buildctx_from_archive.sh"
else
	echo "Reusing existing S3 build context: s3://${S3_CONTEXT_BUCKET}/${s3_context_key}" >&2
fi

job_yaml="${tmpdir}/build-mcp-image.yaml"
render_placeholder_template \
	"${root}/mcp/k8s/build-mcp-image.kaniko.job.yaml" \
	JOB_NAME "${job_name}" \
	DESTINATION_IMAGE "${destination_image}" \
	DOCKERFILE "${DOCKERFILE}" \
	REGISTRY_SECRET_NAME "${REGISTRY_SECRET_NAME}" \
	S3_SECRET_NAME "${S3_SECRET_NAME}" \
	S3_CONTEXT_BUCKET "${S3_CONTEXT_BUCKET}" \
	S3_CONTEXT_KEY "${s3_context_key}" \
	KANIKO_IMAGE "${KANIKO_IMAGE}" \
	IMAGE_ARCHIVE_PUBLISHER_IMAGE "${IMAGE_ARCHIVE_PUBLISHER_IMAGE}" >"${job_yaml}"

kubectl -n "${K8S_NAMESPACE}" apply -f "${job_yaml}"

published_image="${destination_image}"
if [[ "${WAIT_FOR_COMPLETION}" == "1" ]]; then
	[[ -x "${root}/scripts/wait_job.sh" ]] || {
		echo "Missing wait helper: ${root}/scripts/wait_job.sh" >&2
		exit 2
	}
	WAIT_TIMEOUT=2h "${root}/scripts/wait_job.sh" "${job_name}" "${K8S_NAMESPACE}"
	registry_repo="${REGISTRY_REPO#*/}"
	probe_output="$(
		PYTHONPATH="${root}:${root}/mcp/src${PYTHONPATH:+:${PYTHONPATH}}" python3 -m scripts.dev.gitlab_registry_v2_probe \
			--registry-host "${REGISTRY_REPO%%/*}" \
			--registry-repo "${registry_repo}/${IMAGE_NAME}" \
			--tag "${TAG}" \
			--secret-namespace "${K8S_NAMESPACE}" \
			--secret-name "${REGISTRY_SECRET_NAME}" \
			--layer-limit 0
	)"
	image_digest="$(awk '$1 == "MANIFEST_GET" && $3 ~ /^sha256:[0-9a-f]+$/ && length($3) == 71 { print $3; exit }' <<<"${probe_output}")"
	if [[ -z "${image_digest}" ]]; then
		echo "Registry probe did not return a manifest digest for ${destination_image}." >&2
		echo "${probe_output}" >&2
		exit 1
	fi
	published_image="${REGISTRY_REPO}/${IMAGE_NAME}@${image_digest}"
	echo "Built and pushed immutable image: ${published_image}" >&2
else
	echo "Submitted in-cluster MCP image build: ${job_name}" >&2
	echo "Track it with: kubectl -n ${K8S_NAMESPACE} logs -l job-name=${job_name} --all-containers --tail=200" >&2
fi

echo "export MCP_IMAGE=${published_image}"
echo "export MCP_IMAGE_TAG=${destination_image}"
echo "export MCP_IMAGE_BUILD_JOB=${job_name}"
