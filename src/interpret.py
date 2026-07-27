"""SHAP, toxicophore checks, nearest analogs helpers, error analysis."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem

# Representative SMARTS for known bee-toxic chemotypes
TOXICOPHORE_SMARTS = {
    "neonicotinoid_like": "[NX3;!H0]c1ncccn1",  # aminopyridine / neonic-ish
    "organophosphate": "P(=O)(O)(O)O",
    "organothiophosphate": "P(=S)(O)(O)O",
    "carbamate": "NC(=O)O",
    "pyrethroid_like": "C(=O)OC(C#N)c1ccccc1",
}


def has_toxicophore(smiles: str, smarts_name: str) -> bool:
    if smarts_name not in TOXICOPHORE_SMARTS:
        raise KeyError(f"Unknown toxicophore: {smarts_name}")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    q = Chem.MolFromSmarts(TOXICOPHORE_SMARTS[smarts_name])
    if q is None:
        raise ValueError(f"Invalid SMARTS for {smarts_name}")
    return bool(mol.HasSubstructMatch(q))


def toxicophore_enrichment(
    smiles: Sequence[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Fraction of toxicophore-bearing molecules predicted toxic vs base rate."""
    rows = []
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    base_pred_rate = float(y_pred.mean())
    base_true_rate = float(np.asarray(y_true).mean())
    for name in TOXICOPHORE_SMARTS:
        mask = np.asarray([has_toxicophore(s, name) for s in smiles], dtype=bool)
        n = int(mask.sum())
        if n == 0:
            rows.append(
                {
                    "toxicophore": name,
                    "n": 0,
                    "true_toxic_rate": float("nan"),
                    "pred_toxic_rate": float("nan"),
                }
            )
            continue
        rows.append(
            {
                "toxicophore": name,
                "n": n,
                "true_toxic_rate": float(np.asarray(y_true)[mask].mean()),
                "pred_toxic_rate": float(y_pred[mask].mean()),
                "base_true_rate": base_true_rate,
                "base_pred_rate": base_pred_rate,
            }
        )
    return pd.DataFrame(rows)


def shap_summary_plot(
    model,
    X: np.ndarray,
    feature_names: Sequence[str],
    out_path: Path,
    max_samples: int = 200,
) -> Path:
    import shap

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(max_samples, X.shape[0])
    Xs = X[:n]
    # Unwrap calibrated / pipeline estimators when possible
    estimator = model
    if hasattr(model, "calibrated_classifiers_"):
        # CalibratedClassifierCV: use first fold's estimator
        estimator = model.calibrated_classifiers_[0].estimator
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(Xs)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    plt.figure()
    shap.summary_plot(shap_values, Xs, feature_names=list(feature_names), show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def worst_misclassifications(
    smiles: Sequence[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    similarities: Sequence[float] | None = None,
    threshold: float = 0.5,
    k: int = 15,
) -> pd.DataFrame:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    wrong = y_pred != y_true
    conf = np.where(y_pred == 1, y_prob, 1.0 - y_prob)
    idx = np.where(wrong)[0]
    if len(idx) == 0:
        return pd.DataFrame(columns=["smiles", "y_true", "y_prob", "confidence", "max_tanimoto"])
    order = idx[np.argsort(-conf[idx])][:k]
    rows = []
    for i in order:
        rows.append(
            {
                "smiles": smiles[i],
                "y_true": int(y_true[i]),
                "y_prob": float(y_prob[i]),
                "confidence": float(conf[i]),
                "max_tanimoto": float(similarities[i]) if similarities is not None else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def plot_toxicophore_bars(df: pd.DataFrame, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_df = df[df["n"] > 0].copy()
    if len(plot_df) == 0:
        raise ValueError("No toxicophore matches to plot")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(plot_df))
    ax.bar(x - 0.2, plot_df["true_toxic_rate"], width=0.4, label="true toxic rate")
    ax.bar(x + 0.2, plot_df["pred_toxic_rate"], width=0.4, label="pred toxic rate")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["toxicophore"], rotation=30, ha="right")
    ax.set_ylabel("Rate")
    ax.set_title("Toxicophore recovery")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
