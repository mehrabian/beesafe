#!/usr/bin/env bash
set -eo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate beesafe
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
cd /mnt/c/mnt/00-beesafe
python -c "from src.curate import standardize_smiles; print(standardize_smiles('CCO'))"
python run_pipeline.py
