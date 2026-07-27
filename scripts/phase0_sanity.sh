#!/usr/bin/env bash
set -eo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate beesafe
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
cd /mnt/c/mnt/00-beesafe
python scripts/inspect_schemas.py
python - <<'PY'
import rdkit
from ucimlrepo import fetch_ucirepo
print("rdkit", rdkit.__version__)
print("ucimlrepo ok")
PY
