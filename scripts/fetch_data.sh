#!/usr/bin/env bash
# Fetch ApisTox raw sources + reference outputs into git-ignored data/.
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLONE_DIR="${ROOT}/data/_apistox_clone"
RAW_DIR="${ROOT}/data/raw"
REF_DIR="${ROOT}/data/reference"
SPLITS_DIR="${REF_DIR}/splits"
REPO_URL="https://github.com/j-adamczyk/ApisTox_dataset.git"

mkdir -p "${RAW_DIR}" "${SPLITS_DIR}"

if [[ ! -d "${CLONE_DIR}/.git" ]]; then
  echo "[fetch] Cloning ApisTox_dataset into ${CLONE_DIR}"
  git clone --depth 1 "${REPO_URL}" "${CLONE_DIR}"
else
  echo "[fetch] Updating existing clone at ${CLONE_DIR}"
  git -C "${CLONE_DIR}" pull --ff-only || true
fi

# Confirm expected layout
for f in raw_data/ecotox.csv raw_data/ppdb.csv raw_data/bpdb.csv outputs/dataset_final.csv; do
  if [[ ! -f "${CLONE_DIR}/${f}" ]]; then
    echo "[fetch] ERROR: expected file missing: ${CLONE_DIR}/${f}" >&2
    echo "[fetch] Listing clone top-level:" >&2
    ls -la "${CLONE_DIR}" >&2
    exit 1
  fi
done

cp -f "${CLONE_DIR}/raw_data/ecotox.csv" "${RAW_DIR}/ecotox.csv"
cp -f "${CLONE_DIR}/raw_data/ppdb.csv" "${RAW_DIR}/ppdb.csv"
cp -f "${CLONE_DIR}/raw_data/bpdb.csv" "${RAW_DIR}/bpdb.csv"
cp -f "${CLONE_DIR}/outputs/dataset_final.csv" "${REF_DIR}/dataset_final.csv"

if [[ -f "${CLONE_DIR}/outputs/ecotox_cleaned_data.csv" ]]; then
  # Offline CAS→SMILES map (PubChem resolutions). Labels still derived from raw LD50.
  cp -f "${CLONE_DIR}/outputs/ecotox_cleaned_data.csv" "${REF_DIR}/ecotox_cleaned_data.csv"
else
  echo "[fetch] ERROR: missing outputs/ecotox_cleaned_data.csv" >&2
  exit 1
fi

if [[ -d "${CLONE_DIR}/outputs/splits" ]]; then
  cp -rf "${CLONE_DIR}/outputs/splits/." "${SPLITS_DIR}/"
else
  echo "[fetch] ERROR: missing outputs/splits/" >&2
  exit 1
fi

echo "[fetch] Done."
echo "[fetch] Raw:       ${RAW_DIR}"
ls -la "${RAW_DIR}"
echo "[fetch] Reference: ${REF_DIR}"
ls -la "${REF_DIR}"
echo "[fetch] Splits:    ${SPLITS_DIR}"
ls -la "${SPLITS_DIR}"
