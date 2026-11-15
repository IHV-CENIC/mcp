#!/usr/bin/env bash
set -euo pipefail

# Set BUILD_CONTEXT_INPUT to use a prepared archive. Keep it unchanged until this command
# returns. The caller owns the archive. Do not also set BUILD_CONTEXT_OUTPUT.

# Build and push an MCP-family image inside Kubernetes from a minimal repo context.
#
# Usage:
#   TAG=20260609-mcp-gpu bash mcp/scripts/build_mcp_image_in_k8s.sh
#
# Sorter runtime image example:
#   IMAGE_NAME=ihv-sort-unsorted TAG=20260616-rclone2 \
#     DOCKERFILE=mcp/Dockerfile.sort-unsorted bash mcp/scripts/build_mcp_image_in_k8s.sh
#
# Set BUILD_CONTEXT_OUTPUT to a new path to export the context without upload or publication.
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
# shellcheck source=../../k8s/k8s_runtime_images.sh
source "${root}/k8s/k8s_runtime_images.sh"
# shellcheck source=../../k8s/k8s_image_build_common.sh
source "${root}/k8s/k8s_image_build_common.sh"

: "${K8S_NAMESPACE:=ihv-cenic}"
: "${REGISTRY_REPO:=gitlab-registry.nrp-nautilus.io/ihv-cenic1/ihv}"
: "${IMAGE_NAME:=ihv-mcp-gpu}"
: "${TAG:=$(date +%Y%m%d-%H%M%S)}"
: "${DOCKERFILE:=mcp/Dockerfile.gpu}"
: "${S3_SECRET_NAME:=s3-credentials}"
: "${S3_CONTEXT_BUCKET:=ihv-cenic}"
: "${S3_CONTEXT_KEY_PREFIX:=buildctx}"
: "${REGISTRY_SECRET_NAME:=gitlab-registry-push}"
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
job_name="$(k8s_image_build_job_name "${job_name}")"
s3_context_key="${S3_CONTEXT_KEY_PREFIX%/}/${IMAGE_NAME}-${TAG}.tgz"

tmpdir="$(mktemp -d)"
trap 'k8s_image_cleanup_context "${tmpdir}"' EXIT

if [[ -n "${BUILD_CONTEXT_INPUT:-}" ]]; then
    k8s_image_require_build_context_input
    archive_path="${BUILD_CONTEXT_INPUT}"
else
    archive_path="${tmpdir}/mcp-context.tgz"
    mkdir -p "${tmpdir}/context"
    cp "${root}/requirements.txt" "${tmpdir}/context/requirements.txt"
    mkdir -p "${tmpdir}/context/mcp"
    cp "${root}/mcp/Dockerfile" "${tmpdir}/context/mcp/Dockerfile"
    cp "${root}/mcp/Dockerfile.gpu" "${tmpdir}/context/mcp/Dockerfile.gpu"
    mkdir -p "${tmpdir}/context/$(dirname "${DOCKERFILE}")"
    cp "${root}/${DOCKERFILE}" "${tmpdir}/context/${DOCKERFILE}"
    cp -R "${root}/mcp/src" "${tmpdir}/context/mcp/src"
    cp -R "${root}/mcp/scripts" "${tmpdir}/context/mcp/scripts"
    if [[ "${DOCKERFILE}" == "mcp/Dockerfile.combined" ]]; then
        cp "${root}/mcp/supervisord.conf" "${tmpdir}/context/mcp/supervisord.conf"
    fi
    mkdir -p "${tmpdir}/context/common" "${tmpdir}/context/storage" "${tmpdir}/context/dev"
    cp "${root}/common/__init__.py" "${tmpdir}/context/common/__init__.py"
    cp "${root}/common/environment.py" "${tmpdir}/context/common/environment.py"
    cp "${root}/common/numeric_values.py" "${tmpdir}/context/common/numeric_values.py"
    cp "${root}/common/time_helpers.py" "${tmpdir}/context/common/time_helpers.py"
    cp "${root}/common/subprocess_helpers.py" "${tmpdir}/context/common/subprocess_helpers.py"
    if [[ "${DOCKERFILE}" == "k8s/images/Dockerfile.image-archive-publisher" ]]; then
        mkdir -p "${tmpdir}/context/k8s/images"
        cp "${root}/k8s/images/publish_image_archive.sh" \
            "${tmpdir}/context/k8s/images/publish_image_archive.sh"
        cp "${root}/k8s/images/publish_image_directory_chunks.sh" \
            "${tmpdir}/context/k8s/images/publish_image_directory_chunks.sh"
    fi
    if [[ "${DOCKERFILE}" == "mcp/Dockerfile.sort-unsorted" ]]; then
        # shellcheck source=../../k8s/failure_logging_asset_paths.sh
        source "${root}/k8s/failure_logging_asset_paths.sh"
        mkdir -p \
            "${tmpdir}/context/GIS" \
            "${tmpdir}/context/map"
        cp -R "${root}/GIS/kmz" "${tmpdir}/context/GIS/kmz"
        cp -R "${root}/GIS/scripts" "${tmpdir}/context/GIS/scripts"
        cp "${root}/map/__init__.py" "${tmpdir}/context/map/__init__.py"
        cp "${root}/map/postgres_json.py" "${tmpdir}/context/map/postgres_json.py"
        cp -R "${root}/ingestion" "${tmpdir}/context/ingestion"
        cp "${root}/dev/install_aws_cli.sh" "${tmpdir}/context/dev/install_aws_cli.sh"
        cp "${root}/dev/install_exiftool.sh" "${tmpdir}/context/dev/install_exiftool.sh"
        cp "${root}/dev/install_rclone.sh" "${tmpdir}/context/dev/install_rclone.sh"
        cp "${root}/common/numeric_values.py" "${tmpdir}/context/common/numeric_values.py"
        cp "${root}/storage/s3_cli.py" "${tmpdir}/context/storage/s3_cli.py"
        cp "${root}/storage/s3_object_metadata.py" "${tmpdir}/context/storage/s3_object_metadata.py"
        cp "${root}/storage/s3_uri.py" "${tmpdir}/context/storage/s3_uri.py"
        cp "${root}/common/text_values.py" "${tmpdir}/context/common/text_values.py"
        cp "${root}/common/geographic_distance.py" "${tmpdir}/context/common/geographic_distance.py"
        cp "${root}/common/summary_values.py" "${tmpdir}/context/common/summary_values.py"
        mkdir -p "${tmpdir}/context/k8s"
        cp "${root}/k8s/incluster_runtime.py" "${tmpdir}/context/k8s/incluster_runtime.py"
            while IFS= read -r relative_path; do
            case "${relative_path}" in
            *.py)
                k8s_image_stage_source_file "${root}" "${tmpdir}/context" "${relative_path}"
                ;;
            esac
        done < <(failure_logging_asset_paths)
    fi
    find "${tmpdir}/context" -type d -name __pycache__ -prune -exec rm -rf {} +
    find "${tmpdir}/context" -type f -name '*.pyc' -delete
    tar -czf "${archive_path}" -C "${tmpdir}/context" .
fi

if [[ -n "${BUILD_CONTEXT_OUTPUT:-}" ]]; then
    k8s_image_export_build_context "${archive_path}" "${BUILD_CONTEXT_OUTPUT}"
    exit 0
fi

if [[ "${SKIP_CONTEXT_UPLOAD}" != "1" ]]; then
	ARCHIVE_PATH="${archive_path}" \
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
	[[ -x "${root}/k8s/wait_job.sh" ]] || {
		echo "Missing wait helper: ${root}/k8s/wait_job.sh" >&2
		exit 2
	}
	WAIT_TIMEOUT=2h "${root}/k8s/wait_job.sh" "${job_name}" "${K8S_NAMESPACE}"
	image_digest="$(k8s_image_registry_digest "${root}" "${destination_image}" \
	    "${K8S_NAMESPACE}" "${REGISTRY_SECRET_NAME}")"
	published_image="${REGISTRY_REPO}/${IMAGE_NAME}@${image_digest}"
	echo "Built and pushed immutable image: ${published_image}" >&2
else
	echo "Submitted in-cluster MCP image build: ${job_name}" >&2
	echo "Track it with: kubectl -n ${K8S_NAMESPACE} logs -l job-name=${job_name} --all-containers --tail=200" >&2
fi

echo "export MCP_IMAGE=${published_image}"
echo "export MCP_IMAGE_TAG=${destination_image}"
echo "export MCP_IMAGE_BUILD_JOB=${job_name}"
