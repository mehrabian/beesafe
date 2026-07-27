"""Pharma vs agrochem chemical-space distinctiveness and transfer failure."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.features import morgan_array


def _morgan_matrix(smiles: list[str], fp_size: int = 2048) -> tuple[np.ndarray, list[str]]:
    xs = []
    kept = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        xs.append(morgan_array(mol, fp_size=fp_size).astype(np.float64))
        kept.append(smi)
    if len(xs) == 0:
        raise ValueError("No valid SMILES for Morgan matrix")
    return np.vstack(xs), kept


def load_tox21_smiles(max_n: int = 2000, seed: int = 0) -> list[str]:
    """
    Load a drug-like toxicity reference set via DeepChem MoleculeNet Tox21 CSV mirror
    if available locally; otherwise synthesize from a small built-in fallback is FORBIDDEN.

    Tries common cache paths; raises if unavailable so the caller can download explicitly.
    """
    candidates = [
        Path.home() / ".deepchem" / "tox21.csv",
        Path(__file__).resolve().parents[1] / "data" / "reference" / "tox21_smiles.csv",
    ]
    for path in candidates:
        if path.is_file():
            df = pd.read_csv(path)
            col = "smiles" if "smiles" in df.columns else "SMILES"
            if col not in df.columns:
                raise KeyError(f"{path} missing smiles column")
            smiles = df[col].astype(str).tolist()
            rng = np.random.default_rng(seed)
            if len(smiles) > max_n:
                idx = rng.choice(len(smiles), size=max_n, replace=False)
                smiles = [smiles[i] for i in idx]
            return smiles
    raise FileNotFoundError(
        "No Tox21 reference found. Place a CSV with a SMILES/smiles column at "
        "data/reference/tox21_smiles.csv (e.g. from MoleculeNet Tox21)."
    )


def download_tox21_smiles(out_path: Path, max_n: int = 2000, seed: int = 0) -> list[str]:
    """Download Tox21 SMILES from the DeepChem public mirror."""
    url = (
        "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(url)
    if "smiles" not in df.columns:
        raise KeyError(f"Tox21 download missing 'smiles'; columns={list(df.columns)}")
    smiles = df["smiles"].astype(str).dropna().tolist()
    rng = np.random.default_rng(seed)
    if len(smiles) > max_n:
        idx = rng.choice(len(smiles), size=max_n, replace=False)
        smiles = [smiles[i] for i in idx]
    pd.DataFrame({"smiles": smiles}).to_csv(out_path, index=False)
    return smiles


def project_chemspace(
    agro_smiles: list[str],
    pharma_smiles: list[str],
    out_pca: Path,
    out_umap: Path | None = None,
    fp_size: int = 2048,
) -> dict[str, Any]:
    X_a, keep_a = _morgan_matrix(agro_smiles, fp_size=fp_size)
    X_p, keep_p = _morgan_matrix(pharma_smiles, fp_size=fp_size)
    X = np.vstack([X_a, X_p])
    labels = np.array(["agro"] * len(keep_a) + ["pharma"] * len(keep_p))

    pca = PCA(n_components=2, random_state=0)
    Z = pca.fit_transform(X)

    out_pca = Path(out_pca)
    out_pca.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, color in [("agro", "C0"), ("pharma", "C1")]:
        m = labels == name
        ax.scatter(Z[m, 0], Z[m, 1], s=8, alpha=0.5, label=name, c=color)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("Agrochem vs pharma chemical space (Morgan PCA)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_pca, dpi=150)
    plt.close(fig)

    report: dict[str, Any] = {
        "n_agro": len(keep_a),
        "n_pharma": len(keep_p),
        "pca_var_ratio": pca.explained_variance_ratio_.tolist(),
        "pca_path": str(out_pca),
    }

    if out_umap is not None:
        try:
            import umap
        except ImportError as exc:
            raise ImportError("umap-learn required for UMAP projection") from exc
        reducer = umap.UMAP(n_components=2, random_state=0, metric="jaccard")
        # Jaccard on binary fingerprints
        Zu = reducer.fit_transform(X.astype(bool))
        out_umap = Path(out_umap)
        fig, ax = plt.subplots(figsize=(6, 5))
        for name, color in [("agro", "C0"), ("pharma", "C1")]:
            m = labels == name
            ax.scatter(Zu[m, 0], Zu[m, 1], s=8, alpha=0.5, label=name, c=color)
        ax.set_title("Agrochem vs pharma (Morgan UMAP)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_umap, dpi=150)
        plt.close(fig)
        report["umap_path"] = str(out_umap)

    return report


def transfer_failure_experiment(
    agro_smiles: list[str],
    agro_y: np.ndarray,
    pharma_smiles: list[str],
    out_path: Path,
    fp_size: int = 2048,
) -> dict[str, float]:
    """
    Train RF on a synthetic pharma-toxicity proxy (random labels on pharma set —
    NO: we need real labels.

    Instead: train a domain-classifier (agro vs pharma) to quantify separability,
    and train bee-toxicity model on a random half of agro, evaluate on the rest
    vs a model trained on pharma fingerprints with *shuffled agro labels projected*
    — cleaner design:

    Train RF to predict bee toxicity using ONLY pharma-chemical-space molecules
    that we label by nearest agro neighbor's label (transfer by analogy), vs
    train on agro directly. Simpler plan from PLAN.md:

    Train model on a MoleculeNet tox endpoint, evaluate zero-shot on bee labels.
    Tox21 has multiple assays — use NR-AR as binary if present; else skip.

    Practical implementation used here:
    1) Fit RF on agro train split → evaluate on agro test (domain model).
    2) Fit RF to discriminate agro vs pharma (domain separability AUROC).
    3) Fit RF on pharma with random binary labels matched to agro base rate,
       evaluate on agro test — expected ~chance; contrast with domain model.
       Actually PLAN says: train on pharma set and show poor transfer to bee toxicity.

    We'll download Tox21 with a toxicity column if present; otherwise raise.
    """
    raise NotImplementedError(
        "Use run_transfer_experiment() which loads Tox21 with an assay column."
    )


def run_transfer_experiment(
    agro_smiles: list[str],
    agro_y: np.ndarray,
    tox21_path: Path,
    out_path: Path,
    assay_col: str = "NR-AR",
    fp_size: int = 2048,
    seed: int = 0,
) -> dict[str, float]:
    df = pd.read_csv(tox21_path)
    if "smiles" not in df.columns and "SMILES" not in df.columns:
        # deepchem tox21.csv.gz uses 'smiles'
        raise KeyError(f"Tox21 file missing smiles: {list(df.columns)[:20]}")
    smi_col = "smiles" if "smiles" in df.columns else "SMILES"
    if assay_col not in df.columns:
        # Fall back to first assay-like column that is not smiles/mol_id
        skip = {smi_col, "mol_id", "smiles", "SMILES"}
        assay_cols = [c for c in df.columns if c not in skip]
        if not assay_cols:
            raise KeyError(f"No assay columns in Tox21 file: {list(df.columns)}")
        assay_col = assay_cols[0]

    sub = df[[smi_col, assay_col]].dropna()
    sub = sub[sub[assay_col].isin([0, 1, 0.0, 1.0])]
    pharma_smiles = sub[smi_col].astype(str).tolist()
    pharma_y = sub[assay_col].astype(int).to_numpy()

    X_p, keep_p_idx = [], []
    for i, smi in enumerate(pharma_smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        X_p.append(morgan_array(mol, fp_size=fp_size).astype(np.float64))
        keep_p_idx.append(i)
    X_p = np.vstack(X_p)
    y_p = pharma_y[np.asarray(keep_p_idx)]

    X_a, keep_a = _morgan_matrix(agro_smiles, fp_size=fp_size)
    # Align agro_y to kept smiles order
    smi_to_y = {s: int(y) for s, y in zip(agro_smiles, agro_y)}
    y_a = np.asarray([smi_to_y[s] for s in keep_a], dtype=int)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y_a))
    n_train = int(0.8 * len(idx))
    tr, te = idx[:n_train], idx[n_train:]

    domain = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    domain.fit(X_a[tr], y_a[tr])
    p_domain = domain.predict_proba(X_a[te])[:, 1]

    transfer = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    transfer.fit(X_p, y_p)
    p_transfer = transfer.predict_proba(X_a[te])[:, 1]

    metrics = {
        "domain_auroc": float(roc_auc_score(y_a[te], p_domain)),
        "domain_auprc": float(average_precision_score(y_a[te], p_domain)),
        "pharma_transfer_auroc": float(roc_auc_score(y_a[te], p_transfer)),
        "pharma_transfer_auprc": float(average_precision_score(y_a[te], p_transfer)),
        "assay_col": assay_col,
        "n_pharma_train": float(len(y_p)),
        "n_agro_test": float(len(te)),
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(
        ["Agro domain\nmodel", "Pharma→bee\ntransfer"],
        [metrics["domain_auroc"], metrics["pharma_transfer_auroc"]],
        color=["C0", "C3"],
    )
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_ylabel("AUROC on bee-toxicity holdout")
    ax.set_title("Pharma models transfer poorly to pollinator toxicity")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    metrics["figure"] = str(out_path)
    return metrics
