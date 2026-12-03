#!/usr/bin/env bash
# Export MCP inputs, then use core IHV's native Kubernetes publisher.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "${here}/.." && pwd)"
: "${IHV_DIR:=${root}/../ihv}"
: "${DOCKERFILE:=Dockerfile.gpu}"
: "${IMAGE_NAME:=ihv-mcp-gpu}"
export DOCKERFILE IMAGE_NAME
: "${PYTHON:=python3}"
export IHV_DIR
case "${DOCKERFILE}" in
    Dockerfile | Dockerfile.gpu | Dockerfile.combined) ;;
    *)
        echo "Unknown MCP recipe: ${DOCKERFILE}" >&2
        exit 2
        ;;
esac
if [[ -n "${BUILD_CONTEXT_INPUT:-}" && -n "${BUILD_CONTEXT_OUTPUT:-}" ]]; then
    echo 'Choose either a prepared input or an exported output.' >&2
    exit 2
fi
if [[ -n "${BUILD_CONTEXT_OUTPUT:-}" ]]; then
    "${PYTHON}" "${here}/prepare_context.py" --recipe "${DOCKERFILE}" --output "${BUILD_CONTEXT_OUTPUT}"
    exit 0
fi
if [[ -n "${BUILD_CONTEXT_INPUT:-}" ]]; then
    bash "${IHV_DIR}/k8s/images/build_support_image_in_k8s.sh"
    exit 0
fi
mkdir -p "${root}/tmp"
archive="$(mktemp "${root}/tmp/mcp-context.XXXXXX")"
trap 'rm -f "${archive}"' EXIT
"${PYTHON}" "${here}/prepare_context.py" --recipe "${DOCKERFILE}" --output "${archive}"
BUILD_CONTEXT_INPUT="${archive}" bash "${IHV_DIR}/k8s/images/build_support_image_in_k8s.sh"
