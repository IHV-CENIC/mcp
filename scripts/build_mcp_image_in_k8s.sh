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
#   REGISTRY_SECRET_NAME     Registry Secret for BuildKit push auth
#   BUILDKIT_IMAGE           Rootless BuildKit image
#   SKOPEO_IMAGE             skopeo image used by the retrying push container
#   SKIP_CONTEXT_UPLOAD      Set to 1 to reuse an existing S3 context object
#   WAIT_FOR_COMPLETION      Set to 0 to submit the build and return immediately

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "${here}/../.." && pwd)"

# shellcheck source=../../splat/scripts/common_manifest_jobs.sh
source "${root}/splat/scripts/common_manifest_jobs.sh"

: "${K8S_NAMESPACE:=ihv-cenic}"
: "${REGISTRY_REPO:=gitlab-registry.nrp-nautilus.io/ihv-cenic1/ihv}"
: "${IMAGE_NAME:=ihv-mcp-gpu}"
: "${TAG:=$(date +%Y%m%d-%H%M%S)}"
: "${DOCKERFILE:=mcp/Dockerfile.gpu}"
: "${S3_SECRET_NAME:=s3-credentials}"
: "${S3_CONTEXT_BUCKET:=ihv-cenic}"
: "${S3_CONTEXT_KEY_PREFIX:=buildctx}"
: "${REGISTRY_SECRET_NAME:=gitlab-registry-push}"
: "${BUILDKIT_IMAGE:=moby/buildkit:rootless}"
: "${SKOPEO_IMAGE:=quay.io/skopeo/stable:v1.21.0}"
: "${SKIP_CONTEXT_UPLOAD:=0}"
: "${WAIT_FOR_COMPLETION:=1}"
: "${UPLOAD_BUILDCTX_HELPER:=${root}/splat/scripts/upload_buildctx_from_archive.sh}"
: "${WAIT_JOB_HELPER:=${root}/scripts/wait_job.sh}"

require_cmd() {
	local name="$1"
	if ! command -v "${name}" >/dev/null 2>&1; then
		echo "Missing required command: ${name}" >&2
		exit 2
	fi
}

sanitize_tag() {
	local raw="$1"
	raw="${raw//\//-}"
	raw="${raw//:/-}"
	raw="${raw//@/-}"
	raw="${raw// /-}"
	printf '%s\n' "${raw}" | tr -cd 'A-Za-z0-9_.-'
}

sanitize_k8s_name() {
	local raw="$1"
	raw="${raw,,}"
	raw="${raw//[^a-z0-9-]/-}"
	raw="${raw#-}"
	raw="${raw%-}"
	printf '%s\n' "${raw}"
}

require_cmd kubectl
require_cmd python3
require_cmd tar

[[ -f "${root}/${DOCKERFILE}" ]] || { echo "Missing Dockerfile: ${root}/${DOCKERFILE}" >&2; exit 2; }
[[ -f "${root}/requirements.txt" ]] || { echo "Missing requirements.txt" >&2; exit 2; }
[[ -d "${root}/mcp" ]] || { echo "Missing mcp directory" >&2; exit 2; }
[[ -f "${root}/mcp/k8s/build-mcp-image.buildkit.job.yaml" ]] || { echo "Missing BuildKit Job template" >&2; exit 2; }
[[ -f "${UPLOAD_BUILDCTX_HELPER}" ]] || { echo "Missing upload helper: ${UPLOAD_BUILDCTX_HELPER}" >&2; exit 2; }

TAG="$(sanitize_tag "${TAG}")"
[[ -n "${TAG}" ]] || { echo "Resolved empty tag after sanitization." >&2; exit 2; }

destination_image="${REGISTRY_REPO}/${IMAGE_NAME}:${TAG}"
job_name="$(sanitize_k8s_name "build-${IMAGE_NAME}-${TAG}-$(date +%H%M%S)")"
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
find "${tmpdir}/context" -type d -name __pycache__ -prune -exec rm -rf {} +
find "${tmpdir}/context" -type f -name '*.pyc' -delete
tar -czf "${tmpdir}/mcp-context.tgz" -C "${tmpdir}/context" .

if [[ "${SKIP_CONTEXT_UPLOAD}" != "1" ]]; then
	ARCHIVE_PATH="${tmpdir}/mcp-context.tgz" \
	K8S_NAMESPACE="${K8S_NAMESPACE}" \
	S3_SECRET_NAME="${S3_SECRET_NAME}" \
	S3_CONTEXT_BUCKET="${S3_CONTEXT_BUCKET}" \
	S3_CONTEXT_KEY="${s3_context_key}" \
	bash "${UPLOAD_BUILDCTX_HELPER}"
else
	echo "Reusing existing S3 build context: s3://${S3_CONTEXT_BUCKET}/${s3_context_key}" >&2
fi

job_yaml="${tmpdir}/build-mcp-image.yaml"
render_placeholder_template \
	"${root}/mcp/k8s/build-mcp-image.buildkit.job.yaml" \
	JOB_NAME "${job_name}" \
	DESTINATION_IMAGE "${destination_image}" \
	DOCKERFILE "${DOCKERFILE}" \
	REGISTRY_SECRET_NAME "${REGISTRY_SECRET_NAME}" \
	S3_SECRET_NAME "${S3_SECRET_NAME}" \
	S3_CONTEXT_BUCKET "${S3_CONTEXT_BUCKET}" \
	S3_CONTEXT_KEY "${s3_context_key}" \
	BUILDKIT_IMAGE "${BUILDKIT_IMAGE}" \
	SKOPEO_IMAGE "${SKOPEO_IMAGE}" >"${job_yaml}"

kubectl -n "${K8S_NAMESPACE}" apply -f "${job_yaml}"

if [[ "${WAIT_FOR_COMPLETION}" == "1" ]]; then
	[[ -x "${WAIT_JOB_HELPER}" ]] || { echo "Missing wait helper: ${WAIT_JOB_HELPER}" >&2; exit 2; }
	"${WAIT_JOB_HELPER}" "${job_name}" "${K8S_NAMESPACE}"
	echo "Built & pushed in-cluster with BuildKit: ${destination_image}" >&2
else
	echo "Submitted in-cluster MCP image build: ${job_name}" >&2
	echo "Track it with: kubectl -n ${K8S_NAMESPACE} logs -l job-name=${job_name} --all-containers --tail=200" >&2
fi

echo "export MCP_IMAGE=${destination_image}"
echo "export MCP_IMAGE_BUILD_JOB=${job_name}"
