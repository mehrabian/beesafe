#!/usr/bin/env python
"""Resume pipeline from Phase 4 using cached curated/features/model artifacts."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("config", ROOT / "00-config.py")
assert spec is not None and spec.loader is not None
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

from run_pipeline import (
    step_ad_interpret,
    step_chemspace,
    step_temporal,
)
from src.curate import standardize_smiles
from src.load_data import load_reference_final
from src.splits import indices_for_smiles, load_apistox_split


def main() -> None:
    reference = load_reference_final(config.REFERENCE_FINAL_CSV)
    reference = reference.copy()
    reference["SMILES"] = reference["SMILES"].map(standardize_smiles)
    reference = reference.dropna(subset=["SMILES"]).drop_duplicates("SMILES")

    X_desc = np.load(config.DESCRIPTOR_CACHE)["X"]
    X_morgan = np.load(config.MORGAN_CACHE)["X"]
    y = np.load(config.Y_CACHE)
    smiles = np.load(config.SMILES_CACHE, allow_pickle=True).tolist()
    assert len(smiles) == len(y) == X_morgan.shape[0]

    train_df, test_df = load_apistox_split(config.SPLITS_DIR, "maxmin")
    train_idx, test_idx = indices_for_smiles(
        smiles,
        train_df["SMILES"].astype(str).tolist(),
        test_df["SMILES"].astype(str).tolist(),
    )
    step_ad_interpret(X_morgan, X_desc, y, smiles, train_idx, test_idx)
    step_chemspace(smiles, y)
    step_temporal(X_morgan, y, smiles)
    print("=== RESUME DONE ===")


if __name__ == "__main__":
    main()
