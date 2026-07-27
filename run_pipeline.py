#!/usr/bin/env python
"""End-to-end BeeSafe classical pipeline: curate → features → eval → AD → chemspace → save model."""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("config", ROOT / "00-config.py")
assert spec is not None and spec.loader is not None
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

from src.applicability import (
    error_by_domain,
    max_train_similarity,
    mols_to_fps,
    select_ad_threshold,
    sweep_ad_thresholds,
)
from src.chemspace import download_tox21_smiles, project_chemspace, run_transfer_experiment
from src.curate import curate_from_raw, save_funnel, standardize_smiles
from src.features import DESCRIPTOR_NAMES, featurize
from src.interpret import (
    plot_toxicophore_bars,
    shap_summary_plot,
    toxicophore_enrichment,
    worst_misclassifications,
)
from src.load_data import load_reference_final
from src.model import (
    MajorityBaseline,
    calibrate_and_save,
    evaluate_model,
    make_rf,
    make_xgb,
)
from src.splits import indices_for_smiles, load_apistox_split


def step_curate() -> tuple[pd.DataFrame, dict]:
    print("=== Phase 1: curation ===")
    smiles_cache = config.DATA_REFERENCE_DIR / "ecotox_cleaned_data.csv"
    if not smiles_cache.is_file():
        raise FileNotFoundError(
            f"Missing {smiles_cache}. Re-run scripts/fetch_data.sh (updated) "
            "or copy from data/_apistox_clone/outputs/ecotox_cleaned_data.csv"
        )
    curated, funnel = curate_from_raw(
        ecotox_path=config.ECOTOX_CSV,
        ppdb_path=config.PPDB_CSV,
        bpdb_path=config.BPDB_CSV,
        smiles_cache_path=smiles_cache,
        reference_path=config.REFERENCE_FINAL_CSV,
        toxic_threshold_ug_per_bee=config.EPA_LD50_TOXIC_UG_PER_BEE,
    )
    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    curated.to_csv(config.CURATED_CSV, index=False)
    save_funnel(funnel, config.FUNNEL_JSON)
    with open(config.AGREEMENT_JSON, "w", encoding="utf-8") as f:
        json.dump(funnel["agreement"], f, indent=2)
    print(f"curated n={len(curated)}")
    print("class balance:", funnel["class_balance"])
    print(
        "agreement rate:",
        round(funnel["agreement"]["label_agreement_rate"], 4),
        "shared:",
        funnel["agreement"]["n_shared_smiles"],
    )
    return curated, funnel


def step_features(df: pd.DataFrame):
    print("=== Phase 2: featurization ===")
    X_desc, y, smiles = featurize(
        df, "SMILES", "label", "descriptors", cache_dir=config.DATA_PROCESSED_DIR
    )
    X_morgan, y2, smiles2 = featurize(
        df, "SMILES", "label", "morgan", cache_dir=config.DATA_PROCESSED_DIR,
        fp_size=config.MORGAN_FP_SIZE,
    )
    if y.tolist() != y2.tolist() or smiles != smiles2:
        raise RuntimeError("Descriptor/Morgan featurization kept different rows")
    print(f"X_desc {X_desc.shape} X_morgan {X_morgan.shape}")
    return X_desc, X_morgan, y, smiles


def step_eval(X_desc, X_morgan, y, smiles) -> pd.DataFrame:
    print("=== Phase 3: modeling & evaluation ===")
    feature_sets = {
        "descriptors": (X_desc, True),
        "morgan": (X_morgan, False),
    }
    models = {
        "majority": MajorityBaseline(),
        "rf": make_rf(config.RF_N_ESTIMATORS, config.RF_RANDOM_STATE),
        "xgb": make_xgb(
            config.XGB_N_ESTIMATORS,
            config.XGB_RANDOM_STATE,
            config.XGB_LEARNING_RATE,
            config.XGB_MAX_DEPTH,
        ),
    }
    splits = ["random", "scaffold", "maxmin", "time"]
    rows = []
    for feat_name, (X, scale) in feature_sets.items():
        for model_name, model in models.items():
            for split in splits:
                print(f"  eval {model_name}/{feat_name}/{split}")
                if model_name == "majority" and feat_name != "morgan":
                    continue  # baseline once
                summary = evaluate_model(
                    model,
                    X,
                    y,
                    smiles,
                    split=split,  # type: ignore[arg-type]
                    n_repeats=config.N_EVAL_REPEATS,
                    frac_train=config.FRAC_TRAIN,
                    seed=config.SPLIT_SEED,
                    scale=scale and model_name != "majority",
                    threshold=config.OPERATING_THRESHOLD,
                    splits_dir=config.SPLITS_DIR,
                )
                rows.append(
                    {
                        "model": model_name,
                        "features": feat_name,
                        "split": split,
                        "auroc_mean": summary["auroc_mean"],
                        "auroc_std": summary["auroc_std"],
                        "auprc_mean": summary["auprc_mean"],
                        "auprc_std": summary["auprc_std"],
                        "mcc_mean": summary["mcc_mean"],
                        "mcc_std": summary["mcc_std"],
                        "n_train": summary["n_train_mean"],
                        "n_test": summary["n_test_mean"],
                    }
                )
    table = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = config.RESULTS_DIR / "split_comparison.csv"
    table.to_csv(out_csv, index=False)
    print(table.to_string(index=False))

    # Bar plot: XGB morgan across splits
    sub = table[(table["model"] == "xgb") & (table["features"] == "morgan")]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(sub["split"], sub["auroc_mean"], yerr=sub["auroc_std"], capsize=4)
    ax.set_ylabel("AUROC")
    ax.set_title("XGB + Morgan: split comparison")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "split_comparison_auroc.png", dpi=150)
    plt.close(fig)

    return table


def step_calibrate_save(X_morgan, y, smiles, table: pd.DataFrame):
    print("=== Phase 3b: calibrate + save ===")
    train_df, test_df = load_apistox_split(config.SPLITS_DIR, "maxmin")
    train_idx, test_idx = indices_for_smiles(
        smiles,
        train_df["SMILES"].astype(str).tolist(),
        test_df["SMILES"].astype(str).tolist(),
    )
    base = make_xgb(
        config.XGB_N_ESTIMATORS,
        config.XGB_RANDOM_STATE,
        config.XGB_LEARNING_RATE,
        config.XGB_MAX_DEPTH,
    )
    meta = calibrate_and_save(
        base,
        X_morgan,
        y,
        smiles,
        train_idx,
        feature_kind="morgan",
        out_bundle=config.MODEL_BUNDLE_PATH,
        out_metadata=config.MODEL_METADATA_PATH,
        results_dir=config.RESULTS_DIR,
        method=config.CALIBRATION_METHOD,
        cv=config.CALIBRATION_CV,
        threshold=config.OPERATING_THRESHOLD,
        scale=False,
        extra_meta={
            "train_split": "maxmin",
            "citation": config.APISTOX_CITATION,
            "license": config.APISTOX_LICENSE,
            "eval_table": table.to_dict(orient="records"),
        },
    )

    # Persist train fingerprints + reference table for AD / analogs
    train_smiles = [smiles[i] for i in train_idx]
    train_labels = [int(y[i]) for i in train_idx]
    fps = mols_to_fps(train_smiles)
    with open(config.TRAIN_FPS_PATH, "wb") as f:
        pickle.dump(fps, f)
    pd.DataFrame({"smiles": train_smiles, "label": train_labels}).to_csv(
        config.TRAIN_REF_PATH, index=False
    )
    print("saved", config.MODEL_BUNDLE_PATH)
    return train_idx, test_idx, meta


def step_ad_interpret(X_morgan, X_desc, y, smiles, train_idx, test_idx):
    print("=== Phase 4: AD + interpretability ===")
    import joblib

    bundle = joblib.load(config.MODEL_BUNDLE_PATH)
    model = bundle["model"]

    train_fps = mols_to_fps([smiles[i] for i in train_idx])
    test_smiles = [smiles[i] for i in test_idx]
    test_fps = mols_to_fps(test_smiles)
    sims = max_train_similarity(test_fps, train_fps)

    X_te = X_morgan[test_idx]
    y_te = y[test_idx]
    y_prob = np.asarray(model.predict_proba(X_te))[:, 1]
    sweep_rows = sweep_ad_thresholds(
        y_te,
        y_prob,
        sims,
        config.AD_SWEEP_THRESHOLDS,
        config.OPERATING_THRESHOLD,
    )
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_path = config.RESULTS_DIR / "ad_threshold_sweep.csv"
    sweep_df.to_csv(sweep_path, index=False)

    fig_sw, ax_sw = plt.subplots(figsize=(6, 4))
    ax_sw.plot(
        sweep_df["threshold"],
        sweep_df["gap_out_minus_in"],
        "o-",
        label="err_out - err_in",
    )
    ax_sw.axvline(config.AD_TANIMOTO_THRESHOLD, color="k", ls="--", label="selected")
    ax_sw.set_xlabel("AD Tanimoto threshold")
    ax_sw.set_ylabel("Error gap (out - in)")
    ax_sw.set_title("AD threshold sweep (MaxMin)")
    ax_sw.legend()
    fig_sw.tight_layout()
    fig_sw.savefig(config.RESULTS_DIR / "ad_threshold_sweep.png", dpi=150)
    plt.close(fig_sw)

    fig_hist, ax_hist = plt.subplots(figsize=(6, 4))
    ax_hist.hist(np.asarray(sims), bins=20, color="C0", edgecolor="k", alpha=0.8)
    ax_hist.axvline(config.AD_TANIMOTO_THRESHOLD, color="k", ls="--", label="AD threshold")
    ax_hist.set_xlabel("Max Tanimoto to train")
    ax_hist.set_ylabel("Count (MaxMin test)")
    ax_hist.set_title("Holdout similarity to training set")
    ax_hist.legend()
    fig_hist.tight_layout()
    fig_hist.savefig(config.RESULTS_DIR / "ad_similarity_hist.png", dpi=150)
    plt.close(fig_hist)


    selected = select_ad_threshold(
        sweep_rows, config.AD_MIN_N_IN, config.AD_MIN_N_OUT
    )
    if abs(float(selected["threshold"]) - float(config.AD_TANIMOTO_THRESHOLD)) > 1e-9:
        raise ValueError(
            "AD_TANIMOTO_THRESHOLD in 00-config.py "
            f"({config.AD_TANIMOTO_THRESHOLD}) does not match MaxMin sweep selection "
            f"({selected['threshold']}). Update config to the selected value."
        )

    ad = error_by_domain(
        y_te, y_prob, sims, config.AD_TANIMOTO_THRESHOLD, config.OPERATING_THRESHOLD
    )
    ad_report = {
        **ad,
        "threshold": float(config.AD_TANIMOTO_THRESHOLD),
        "selection_rule": "maximize(err_rate_out - err_rate_in)",
        "min_n_in": int(config.AD_MIN_N_IN),
        "min_n_out": int(config.AD_MIN_N_OUT),
        "selected_from_sweep": selected,
        "sweep_csv": str(sweep_path),
    }
    with open(config.RESULTS_DIR / "ad_error_report.json", "w", encoding="utf-8") as f:
        json.dump(ad_report, f, indent=2)

    fig, ax = plt.subplots(figsize=(6, 4))
    correct = (y_prob >= config.OPERATING_THRESHOLD).astype(int) == y_te
    ax.scatter(
        np.asarray(sims)[correct],
        y_prob[correct],
        s=12,
        alpha=0.5,
        label="correct",
        c="C0",
    )
    ax.scatter(
        np.asarray(sims)[~correct],
        y_prob[~correct],
        s=12,
        alpha=0.7,
        label="error",
        c="C3",
    )
    ax.axvline(config.AD_TANIMOTO_THRESHOLD, color="k", ls="--", label="AD threshold")
    ax.set_xlabel("Max Tanimoto to train")
    ax.set_ylabel("P(bee-toxic)")
    ax.set_title("Applicability domain vs prediction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "ad_vs_error.png", dpi=150)
    plt.close(fig)

    tox_df = toxicophore_enrichment(test_smiles, y_te, y_prob, config.OPERATING_THRESHOLD)
    tox_df.to_csv(config.RESULTS_DIR / "toxicophore_enrichment.csv", index=False)
    if (tox_df["n"] > 0).any():
        plot_toxicophore_bars(tox_df, config.RESULTS_DIR / "toxicophore_recovery.png")

    worst = worst_misclassifications(
        test_smiles, y_te, y_prob, sims, config.OPERATING_THRESHOLD, k=15
    )
    worst.to_csv(config.RESULTS_DIR / "worst_misclassifications.csv", index=False)
    with open(config.RESULTS_DIR / "error_analysis.md", "w", encoding="utf-8") as f:
        f.write("# Worst misclassifications\n\n")
        f.write(
            "High-confidence errors on the MaxMin holdout. "
            "Check rare scaffolds, activity cliffs, and out-of-domain flags.\n\n"
        )
        f.write("```\n")
        f.write(worst.to_string(index=False))
        f.write("\n```\n")

    # SHAP on descriptors with uncalibrated RF (calibrated XGB on fingerprints is awkward for SHAP)
    rf = make_rf(config.RF_N_ESTIMATORS, config.RF_RANDOM_STATE)
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_desc[train_idx])
    rf.fit(Xtr, y[train_idx])
    shap_summary_plot(
        rf,
        scaler.transform(X_desc[test_idx]),
        DESCRIPTOR_NAMES,
        config.RESULTS_DIR / "shap_descriptors.png",
    )

    return y_prob, sims


def step_chemspace(smiles, y):
    print("=== Phase 4b: chemical space ===")
    tox_path = config.DATA_REFERENCE_DIR / "tox21_smiles.csv"
    tox21_full = config.DATA_REFERENCE_DIR / "tox21.csv.gz"
    if not tox21_full.is_file():
        print("Downloading Tox21…")
        df = pd.read_csv(
            "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
        )
        df.to_csv(tox21_full, index=False, compression="gzip")
    else:
        df = pd.read_csv(tox21_full)
    smi_col = "smiles" if "smiles" in df.columns else "SMILES"
    pharma = df[smi_col].astype(str).tolist()
    rng = np.random.default_rng(0)
    if len(pharma) > 2000:
        pharma = [pharma[i] for i in rng.choice(len(pharma), 2000, replace=False)]
    pd.DataFrame({"smiles": pharma}).to_csv(tox_path, index=False)

    report = project_chemspace(
        smiles,
        pharma,
        out_pca=config.RESULTS_DIR / "chemspace_pca.png",
        out_umap=config.RESULTS_DIR / "chemspace_umap.png",
        fp_size=config.MORGAN_FP_SIZE,
    )
    transfer = run_transfer_experiment(
        smiles,
        y,
        tox21_full,
        out_path=config.RESULTS_DIR / "pharma_transfer_failure.png",
        fp_size=config.MORGAN_FP_SIZE,
    )
    with open(config.RESULTS_DIR / "chemspace_report.json", "w", encoding="utf-8") as f:
        json.dump({"projection": report, "transfer": transfer}, f, indent=2, default=str)
    print("transfer metrics:", transfer)


def step_temporal(X_morgan, y, smiles):
    print("=== Phase 7: temporal generalization ===")
    df = pd.DataFrame({"SMILES": smiles, "label": y})
    # Prefer curated years
    curated = pd.read_csv(config.CURATED_CSV)
    curated["smiles_std"] = curated["SMILES"].map(standardize_smiles)
    year_map = (
        curated.dropna(subset=["smiles_std", "year"])
        .groupby("smiles_std")["year"]
        .min()
        .to_dict()
    )
    years = []
    for s in smiles:
        std = standardize_smiles(s)
        years.append(year_map.get(std))
    df["year"] = years
    df = df.dropna(subset=["year"]).copy()
    df["year"] = df["year"].astype(int)

    rows = []
    for cut in config.TEMPORAL_CUT_YEARS:
        train_mask = df["year"] <= cut
        test_mask = df["year"] > cut
        if train_mask.sum() < 50 or test_mask.sum() < 20:
            print(f"  skip cut={cut}: train={train_mask.sum()} test={test_mask.sum()}")
            continue
        # Map back to feature indices via smiles list order
        smi_to_idx = {s: i for i, s in enumerate(smiles)}
        tr = [smi_to_idx[s] for s in df.loc[train_mask, "SMILES"]]
        te = [smi_to_idx[s] for s in df.loc[test_mask, "SMILES"]]
        model = make_xgb(
            config.XGB_N_ESTIMATORS,
            config.XGB_RANDOM_STATE,
            config.XGB_LEARNING_RATE,
            config.XGB_MAX_DEPTH,
        )
        from src.model import evaluate_once

        m = evaluate_once(model, X_morgan, y, tr, te, scale=False)
        rows.append(
            {
                "cut_year": cut,
                "n_train": len(tr),
                "n_test": len(te),
                "auroc": m["auroc"],
                "auprc": m["auprc"],
                "mcc": m["mcc"],
            }
        )
        print(f"  cut={cut}: AUROC={m['auroc']:.3f} AUPRC={m['auprc']:.3f}")

    tdf = pd.DataFrame(rows)
    tdf.to_csv(config.RESULTS_DIR / "temporal_generalization.csv", index=False)
    if len(tdf):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(tdf["cut_year"], tdf["auroc"], "o-", label="AUROC")
        ax.plot(tdf["cut_year"], tdf["auprc"], "s-", label="AUPRC")
        ax.set_xlabel("Train on compounds with year ≤ cut")
        ax.set_ylabel("Metric on newer compounds")
        ax.set_title("Temporal generalization")
        ax.legend()
        ax.set_ylim(0, 1)
        fig.tight_layout()
        fig.savefig(config.RESULTS_DIR / "temporal_generalization.png", dpi=150)
        plt.close(fig)


def main() -> None:
    curated, _funnel = step_curate()
    # Prefer published reference for modeling alignment with MaxMin/time splits,
    # but keep curated for agreement evidence. Use reference if agreement is the goal
    # for split mapping — map curated OR use reference standardized.
    reference = load_reference_final(config.REFERENCE_FINAL_CSV)
    reference = reference.copy()
    reference["SMILES"] = reference["SMILES"].map(standardize_smiles)
    reference = reference.dropna(subset=["SMILES"]).drop_duplicates("SMILES")
    print(f"Using published reference for modeling n={len(reference)} (split-aligned)")

    X_desc, X_morgan, y, smiles = step_features(reference)
    table = step_eval(X_desc, X_morgan, y, smiles)
    train_idx, test_idx, _meta = step_calibrate_save(X_morgan, y, smiles, table)
    step_ad_interpret(X_morgan, X_desc, y, smiles, train_idx, test_idx)
    step_chemspace(smiles, y)
    step_temporal(X_morgan, y, smiles)
    print("=== DONE ===")


if __name__ == "__main__":
    main()
