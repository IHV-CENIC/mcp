#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

NAMESPACE="${NAMESPACE:-ihv-cenic}"
CRONJOB_NAME="${CRONJOB_NAME:-ihv-sort-unsorted-nightly}"
ASSET_CONFIGMAP="${ASSET_CONFIGMAP:-ihv-sort-unsorted-assets}"
S3_BUCKET="${S3_BUCKET:-ihv-cenic}"
S3_SOURCE_PREFIX="${S3_SOURCE_PREFIX:-IHV_UPLOAD/_unsorted}"
S3_OUTPUT_PREFIX="${S3_OUTPUT_PREFIX:-_test}"
SAMPLE_DENSITY="${SAMPLE_DENSITY:-10}"
FOLDER_DENSITY="${FOLDER_DENSITY:-10}"
NO_EXIFTOOL="${NO_EXIFTOOL:-0}"
S3_SECRET_NAME="${S3_SECRET_NAME:-s3-credentials}"
CRON_SCHEDULE="${CRON_SCHEDULE:-0 1 * * *}"
CRON_TIME_ZONE="${CRON_TIME_ZONE:-America/Los_Angeles}"

TEMPLATE="${REPO_ROOT}/mcp/k8s/sort-unsorted-cronjob.yaml"
SORTER="${REPO_ROOT}/scripts/sort_unsorted_media_by_block.py"
KML_DIR="${REPO_ROOT}/GIS/BLOCKS"
KML_KMZ="${REPO_ROOT}/GIS/IHV.kmz"

if [[ ! -f "${TEMPLATE}" ]]; then
  echo "Missing CronJob template: ${TEMPLATE}" >&2
  exit 1
fi
if [[ ! -f "${SORTER}" ]]; then
  echo "Missing sorter script: ${SORTER}" >&2
  exit 1
fi
if [[ ! -f "${KML_KMZ}" && ! -d "${KML_DIR}" ]]; then
  echo "Missing KML source: expected ${KML_KMZ} or ${KML_DIR}" >&2
  exit 1
fi

if ! command -v kubectl >/dev/null 2>&1; then
  echo "kubectl is required" >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required" >&2
  exit 1
fi

asset_kml_dir="${KML_DIR}"
temp_kml_dir=""

cleanup_tmp() {
  if [[ -n "${temp_kml_dir}" ]]; then
    rm -rf "${temp_kml_dir}"
  fi
}
trap cleanup_tmp EXIT

if [[ -f "${KML_KMZ}" ]]; then
  temp_kml_dir="$(mktemp -d)"
  if ! python3 - "${KML_KMZ}" "${temp_kml_dir}" <<'PY'
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

kmz_path = Path(sys.argv[1])
output_dir = Path(sys.argv[2])

with zipfile.ZipFile(kmz_path) as archive:
    root = ET.fromstring(archive.read("doc.kml"))

name_counts: dict[str, int] = {}
written = 0

for placemark in root.iter():
    if not placemark.tag.lower().endswith("placemark"):
        continue

    raw_name = None
    polygon_points = 0
    for child in placemark.iter():
        tag = child.tag.lower()
        if tag.endswith("name") and raw_name is None:
            text = (child.text or "").strip()
            if text:
                raw_name = text
        elif tag.endswith("coordinates"):
            text = (child.text or "").strip()
            if text:
                polygon_points = max(
                    polygon_points,
                    len([chunk for chunk in text.replace("\n", " ").split() if chunk]),
                )

    if polygon_points < 3:
        continue

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name or "placemark")
    safe_name = safe_name.strip("._-") or "placemark"
    name_counts[safe_name] = name_counts.get(safe_name, 0) + 1
    if name_counts[safe_name] > 1:
        safe_name = f"{safe_name}_{name_counts[safe_name]}"

    kml_root = ET.Element("kml", xmlns="http://www.opengis.net/kml/2.2")
    document = ET.SubElement(kml_root, "Document")
    document.append(placemark)
    ET.ElementTree(kml_root).write(
        output_dir / f"{safe_name}.kml",
        encoding="utf-8",
        xml_declaration=True,
    )
    written += 1

if written == 0:
    raise SystemExit(f"No polygon placemarks found in {kmz_path}")

print(written)
PY
  then
    echo "Failed to extract block polygons from ${KML_KMZ}" >&2
    exit 1
  fi

  asset_kml_dir="${temp_kml_dir}"
fi

shopt -s nullglob
kml_files=("${asset_kml_dir}"/*.kml)
if [[ ${#kml_files[@]} -eq 0 ]]; then
  echo "No KML files found in ${asset_kml_dir}" >&2
  exit 1
fi

configmap_args=(
  --from-file="sort_unsorted_media_by_block.py=${SORTER}"
)
for kml in "${kml_files[@]}"; do
  base_name="$(basename "${kml}")"
  key_name="$(printf '%s' "${base_name}" | tr ' ' '_' | tr -c 'A-Za-z0-9._-' '_')"
  configmap_args+=("--from-file=${key_name}=${kml}")
done

kubectl -n "${NAMESPACE}" create configmap "${ASSET_CONFIGMAP}" \
  "${configmap_args[@]}" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null

rendered_yaml="$(mktemp)"
cleanup_rendered() {
  rm -f "${rendered_yaml}"
}
trap 'cleanup_rendered; cleanup_tmp' EXIT

sed \
  -e "s/__CRONJOB_NAME__/${CRONJOB_NAME}/g" \
  -e "s/__NAMESPACE__/${NAMESPACE}/g" \
  -e "s/__ASSET_CONFIGMAP__/${ASSET_CONFIGMAP}/g" \
  -e "s|__S3_BUCKET__|${S3_BUCKET}|g" \
  -e "s|__S3_SOURCE_PREFIX__|${S3_SOURCE_PREFIX}|g" \
  -e "s|__S3_OUTPUT_PREFIX__|${S3_OUTPUT_PREFIX}|g" \
  -e "s|__SAMPLE_DENSITY__|${SAMPLE_DENSITY}|g" \
  -e "s|__FOLDER_DENSITY__|${FOLDER_DENSITY}|g" \
  -e "s|__NO_EXIFTOOL__|${NO_EXIFTOOL}|g" \
  -e "s|__S3_SECRET_NAME__|${S3_SECRET_NAME}|g" \
  -e "s|__CRON_SCHEDULE__|${CRON_SCHEDULE}|g" \
  -e "s|__CRON_TIME_ZONE__|${CRON_TIME_ZONE}|g" \
  "${TEMPLATE}" > "${rendered_yaml}"

kubectl -n "${NAMESPACE}" apply -f "${rendered_yaml}" >/dev/null

echo "Installed CronJob: ${CRONJOB_NAME}"
echo "Schedule: ${CRON_SCHEDULE} (${CRON_TIME_ZONE})"
echo "Asset ConfigMap: ${ASSET_CONFIGMAP}"
echo "Namespace: ${NAMESPACE}"