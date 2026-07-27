"""Applicability domain via nearest-neighbor Tanimoto similarity."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def smiles_to_fp(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _gen.GetFingerprint(mol)


def mols_to_fps(smiles_list: Sequence[str]) -> list:
    fps = []
    for smi in smiles_list:
        fp = smiles_to_fp(smi)
        if fp is None:
            raise ValueError(f"Invalid SMILES for fingerprinting: {smi!r}")
        fps.append(fp)
    return fps


def max_train_similarity(test_fps: Sequence, train_fps: Sequence) -> list[float]:
    if len(train_fps) == 0:
        raise ValueError("train_fps is empty")
    return [
        float(max(DataStructs.BulkTanimotoSimilarity(fp, list(train_fps))))
        for fp in test_fps
    ]


def in_domain(smiles: str, train_fps: Sequence, threshold: float) -> tuple[bool, float]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    fp = smiles_to_fp(smiles)
    if fp is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    sim = max_train_similarity([fp], train_fps)[0]
    return bool(sim >= threshold), float(sim)


def nearest_analogs(
    query_smiles: str,
    train_fps: Sequence,
    train_smiles: Sequence[str],
    train_labels: Sequence[int],
    k: int = 3,
) -> list[dict[str, Any]]:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not (len(train_fps) == len(train_smiles) == len(train_labels)):
        raise ValueError("train_* length mismatch")
    qfp = smiles_to_fp(query_smiles)
    if qfp is None:
        raise ValueError(f"Invalid query SMILES: {query_smiles!r}")
    sims = [
        (float(DataStructs.TanimotoSimilarity(qfp, train_fps[i])), i)
        for i in range(len(train_fps))
    ]
    sims.sort(key=lambda t: t[0], reverse=True)
    hits: list[dict[str, Any]] = []
    for sim, i in sims[:k]:
        hits.append(
            {
                "smiles": train_smiles[i],
                "label": int(train_labels[i]),
                "tanimoto": round(sim, 3),
                "index": int(i),
            }
        )
    return hits


def error_by_domain(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    similarities: Sequence[float],
    threshold: float,
    decision_threshold: float = 0.5,
) -> dict[str, float]:
    if len(y_true) != len(y_prob) or len(y_true) != len(similarities):
        raise ValueError("length mismatch among y_true, y_prob, similarities")
    flags = np.asarray([float(s) >= threshold for s in similarities], dtype=bool)
    y_pred = (np.asarray(y_prob) >= decision_threshold).astype(int)
    wrong = y_pred != np.asarray(y_true)
    result: dict[str, float] = {
        "n_in": float(flags.sum()),
        "n_out": float((~flags).sum()),
    }
    if flags.any():
        result["err_rate_in"] = float(wrong[flags].mean())
    if (~flags).any():
        result["err_rate_out"] = float(wrong[~flags].mean())
    return result


def sweep_ad_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    similarities: Sequence[float],
    thresholds: Sequence[float],
    decision_threshold: float,
) -> list[dict[str, float]]:
    """Evaluate in/out error rates across candidate Tanimoto AD thresholds."""
    if len(thresholds) == 0:
        raise ValueError("thresholds must be non-empty")
    rows: list[dict[str, float]] = []
    for thr in thresholds:
        thr_f = float(thr)
        if not 0.0 <= thr_f <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {thr_f}")
        ad = error_by_domain(
            y_true, y_prob, similarities, thr_f, decision_threshold
        )
        ein = ad.get("err_rate_in")
        eout = ad.get("err_rate_out")
        gap = (
            float("nan")
            if ein is None or eout is None
            else float(eout) - float(ein)
        )
        rows.append(
            {
                "threshold": thr_f,
                "n_in": float(ad["n_in"]),
                "n_out": float(ad["n_out"]),
                "err_rate_in": float("nan") if ein is None else float(ein),
                "err_rate_out": float("nan") if eout is None else float(eout),
                "gap_out_minus_in": gap,
            }
        )
    return rows


def select_ad_threshold(
    sweep_rows: Sequence[dict[str, float]],
    min_n_in: int,
    min_n_out: int,
) -> dict[str, float]:
    """
    Choose the threshold that maximizes (err_rate_out - err_rate_in)
    among rows with enough in-domain and out-of-domain samples.
    """
    if min_n_in < 1 or min_n_out < 1:
        raise ValueError(
            f"min_n_in and min_n_out must be >= 1, got {min_n_in}, {min_n_out}"
        )
    if len(sweep_rows) == 0:
        raise ValueError("sweep_rows is empty")

    eligible: list[dict[str, float]] = []
    for row in sweep_rows:
        for key in (
            "threshold",
            "n_in",
            "n_out",
            "err_rate_in",
            "err_rate_out",
            "gap_out_minus_in",
        ):
            if key not in row:
                raise KeyError(f"sweep row missing key: {key}")
        if row["n_in"] < min_n_in or row["n_out"] < min_n_out:
            continue
        if not np.isfinite(row["gap_out_minus_in"]):
            continue
        eligible.append(dict(row))

    if len(eligible) == 0:
        raise ValueError(
            f"No AD threshold met min_n_in={min_n_in} and min_n_out={min_n_out}"
        )

    eligible.sort(
        key=lambda r: (r["gap_out_minus_in"], -r["err_rate_in"], r["n_in"]),
        reverse=True,
    )
    return eligible[0]
