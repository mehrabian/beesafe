#!/usr/bin/env python
"""Phase 7 helper: screen a SMILES list CSV for bee-toxicity risk."""
from __future__ import annotations

import argparse
import importlib.util
import pickle
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("config", ROOT / "00-config.py")
assert spec is not None and spec.loader is not None
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

from src.applicability import in_domain, nearest_analogs
from src.curate import standardize_smiles
from src.features import featurize_one


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen SMILES for bee toxicity")
    parser.add_argument("input_csv", type=Path, help="CSV with a SMILES column")
    parser.add_argument("--smiles-col", default="SMILES")
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR / "screen_hits.csv")
    parser.add_argument("--min-prob", type=float, default=0.7)
    args = parser.parse_args()

    if not args.input_csv.is_file():
        raise FileNotFoundError(f"Missing input CSV: {args.input_csv}")
    df = pd.read_csv(args.input_csv)
    if args.smiles_col not in df.columns:
        raise KeyError(f"Missing column {args.smiles_col!r} in {args.input_csv}")

    bundle = joblib.load(config.MODEL_BUNDLE_PATH)
    with open(config.TRAIN_FPS_PATH, "rb") as f:
        train_fps = pickle.load(f)
    ref = pd.read_csv(config.TRAIN_REF_PATH)

    rows = []
    for smi in df[args.smiles_col].astype(str):
        std = standardize_smiles(smi)
        if std is None:
            continue
        X = featurize_one(std, kind=bundle["feature_kind"]).reshape(1, -1)
        scaler = bundle.get("scaler")
        if scaler is not None:
            X = scaler.transform(X)
        prob = float(bundle["model"].predict_proba(X)[0, 1])
        is_in, sim = in_domain(std, train_fps, config.AD_TANIMOTO_THRESHOLD)
        if prob < args.min_prob:
            continue
        rows.append(
            {
                "input": smi,
                "standardized": std,
                "prob_bee_toxic": prob,
                "in_domain": is_in,
                "max_tanimoto": sim,
            }
        )
    out = pd.DataFrame(rows).sort_values("prob_bee_toxic", ascending=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} hits → {args.out}")


if __name__ == "__main__":
    main()
