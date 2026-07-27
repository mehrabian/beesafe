"""Train/evaluate classifiers with honest splits and probability calibration."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.splits import (
    indices_for_smiles,
    load_apistox_split,
    random_split,
    scaffold_split,
)

SplitKind = Literal["scaffold", "random", "maxmin", "time"]


class MajorityBaseline(BaseEstimator, ClassifierMixin):
    def __init__(self) -> None:
        self.majority_: int | None = None
        self.classes_ = np.array([0, 1])

    def fit(self, X: np.ndarray, y: np.ndarray) -> MajorityBaseline:
        if len(y) == 0:
            raise ValueError("Cannot fit MajorityBaseline on empty y")
        counts = np.bincount(y.astype(int), minlength=2)
        self.majority_ = int(np.argmax(counts))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.majority_ is None:
            raise RuntimeError("MajorityBaseline is not fitted")
        return np.full(shape=(X.shape[0],), fill_value=self.majority_, dtype=np.int64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.majority_ is None:
            raise RuntimeError("MajorityBaseline is not fitted")
        p = float(self.majority_)
        probs = np.zeros((X.shape[0], 2), dtype=np.float64)
        probs[:, 1] = p
        probs[:, 0] = 1.0 - p
        return probs


def make_rf(n_estimators: int = 200, random_state: int = 0) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        class_weight="balanced",
    )


def make_xgb(
    n_estimators: int = 200,
    random_state: int = 0,
    learning_rate: float = 0.05,
    max_depth: int = 6,
) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        learning_rate=learning_rate,
        max_depth=max_depth,
        n_jobs=-1,
        eval_metric="logloss",
    )


def class_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    if len(np.unique(y_true)) < 2:
        auroc = float("nan")
        auprc = float("nan")
    else:
        auroc = float(roc_auc_score(y_true, y_prob))
        auprc = float(average_precision_score(y_true, y_prob))
    return {
        "auroc": auroc,
        "auprc": auprc,
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def _resolve_split_indices(
    smiles: list[str],
    split: SplitKind,
    seed: int,
    frac_train: float,
    splits_dir: Path | None,
) -> tuple[list[int], list[int]]:
    if split == "scaffold":
        return scaffold_split(smiles, frac_train=frac_train, seed=seed)
    if split == "random":
        return random_split(smiles, frac_train=frac_train, seed=seed)
    if split in ("maxmin", "time"):
        if splits_dir is None:
            raise ValueError(f"splits_dir required for split={split!r}")
        train_df, test_df = load_apistox_split(splits_dir, split)
        return indices_for_smiles(
            smiles,
            train_df["SMILES"].astype(str).tolist(),
            test_df["SMILES"].astype(str).tolist(),
        )
    raise ValueError(f"Unknown split: {split!r}")


def evaluate_once(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    train_idx: list[int],
    test_idx: list[int],
    scale: bool = False,
    threshold: float = 0.5,
) -> dict[str, float]:
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    clf = clone(model)
    clf.fit(X_train, y_train)
    if not hasattr(clf, "predict_proba"):
        raise RuntimeError(f"{type(clf).__name__} has no predict_proba")
    y_prob = np.asarray(clf.predict_proba(X_test))[:, 1]
    metrics = class_metrics(y_test, y_prob, threshold=threshold)
    metrics["n_train"] = float(len(train_idx))
    metrics["n_test"] = float(len(test_idx))
    return metrics


def evaluate_model(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    smiles: list[str],
    split: SplitKind,
    n_repeats: int = 5,
    frac_train: float = 0.8,
    seed: int = 0,
    scale: bool = False,
    threshold: float = 0.5,
    splits_dir: Path | None = None,
) -> dict[str, Any]:
    if len(smiles) != len(y) or X.shape[0] != len(y):
        raise ValueError("X/y/smiles length mismatch")

    # Fixed splits (maxmin/time): single evaluation; scaffold/random: repeats with seed offset
    fixed = split in ("maxmin", "time")
    repeats = 1 if fixed else n_repeats
    rows: list[dict[str, float]] = []
    for r in range(repeats):
        train_idx, test_idx = _resolve_split_indices(
            smiles, split, seed=seed + r, frac_train=frac_train, splits_dir=splits_dir
        )
        rows.append(
            evaluate_once(
                model, X, y, train_idx, test_idx, scale=scale, threshold=threshold
            )
        )

    keys = ["auroc", "auprc", "mcc", "precision", "recall"]
    summary: dict[str, Any] = {
        "split": split,
        "n_repeats": repeats,
        "n_train_mean": float(np.mean([r["n_train"] for r in rows])),
        "n_test_mean": float(np.mean([r["n_test"] for r in rows])),
    }
    for k in keys:
        vals = np.asarray([r[k] for r in rows], dtype=float)
        summary[f"{k}_mean"] = float(np.nanmean(vals))
        summary[f"{k}_std"] = float(np.nanstd(vals))
    summary["per_repeat"] = rows
    return summary


def calibrate_and_save(
    base_model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    smiles: list[str],
    train_idx: list[int],
    feature_kind: str,
    out_bundle: Path,
    out_metadata: Path,
    results_dir: Path,
    method: str = "isotonic",
    cv: int = 5,
    threshold: float = 0.5,
    scale: bool = False,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    X_train, y_train = X[train_idx], y[train_idx]
    scaler = None
    if scale:
        scaler = StandardScaler()
        X_fit = scaler.fit_transform(X_train)
    else:
        X_fit = X_train

    calibrated = CalibratedClassifierCV(estimator=clone(base_model), method=method, cv=cv)
    calibrated.fit(X_fit, y_train)

    # Reliability on training fold via cross-calibrated probs
    y_prob_train = np.asarray(calibrated.predict_proba(X_fit))[:, 1]
    frac_pos, mean_pred = calibration_curve(y_train, y_prob_train, n_bins=10, strategy="quantile")

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    ax.plot(mean_pred, frac_pos, "o-", label="calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Reliability curve (train, isotonic)")
    ax.legend()
    fig.tight_layout()
    rel_path = results_dir / "reliability_curve.png"
    fig.savefig(rel_path, dpi=150)
    plt.close(fig)

    # Histogram of calibrated probs
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(y_prob_train[y_train == 0], bins=20, alpha=0.6, label="non-toxic")
    ax.hist(y_prob_train[y_train == 1], bins=20, alpha=0.6, label="toxic")
    ax.set_xlabel("Calibrated P(bee-toxic)")
    ax.set_ylabel("Count")
    ax.set_title("Calibrated probability histogram")
    ax.legend()
    fig.tight_layout()
    hist_path = results_dir / "calibrated_prob_hist.png"
    fig.savefig(hist_path, dpi=150)
    plt.close(fig)

    bundle = {
        "model": calibrated,
        "scaler": scaler,
        "threshold": float(threshold),
        "feature_kind": feature_kind,
        "calibration_method": method,
    }
    out_bundle = Path(out_bundle)
    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(bundle, out_bundle)

    meta: dict[str, Any] = {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_train": int(len(train_idx)),
        "feature_kind": feature_kind,
        "threshold": float(threshold),
        "calibration_method": method,
        "calibration_cv": cv,
        "reliability_curve": str(rel_path),
        "prob_hist": str(hist_path),
        "class_balance_train": {
            "n_toxic": int((y_train == 1).sum()),
            "n_nontoxic": int((y_train == 0).sum()),
        },
    }
    if extra_meta:
        meta.update(extra_meta)
    out_metadata = Path(out_metadata)
    with open(out_metadata, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return meta
