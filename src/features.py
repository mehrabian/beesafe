"""Molecular featurization: physicochemical descriptors and Morgan fingerprints."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.DataStructs import ConvertToNumpyArray

FeatureKind = Literal["descriptors", "morgan"]

DESCRIPTOR_NAMES = [
    "MolWt",
    "LogP",
    "TPSA",
    "HBD",
    "HBA",
    "RotBonds",
    "AromaticRings",
    "FractionCSP3",
]

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def descriptor_row(mol: Chem.Mol) -> dict[str, float]:
    return {
        "MolWt": float(Descriptors.MolWt(mol)),
        "LogP": float(Crippen.MolLogP(mol)),
        "TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
        "HBD": float(rdMolDescriptors.CalcNumHBD(mol)),
        "HBA": float(rdMolDescriptors.CalcNumHBA(mol)),
        "RotBonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "AromaticRings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "FractionCSP3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
    }


def morgan_array(mol: Chem.Mol, fp_size: int = 2048) -> np.ndarray:
    if fp_size != 2048:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=fp_size)
        fp = gen.GetFingerprint(mol)
    else:
        fp = _gen.GetFingerprint(mol)
    arr = np.zeros((fp_size,), dtype=np.int8)
    ConvertToNumpyArray(fp, arr)
    return arr


def featurize_one(smiles: str, kind: FeatureKind = "morgan", fp_size: int = 2048) -> np.ndarray:
    if kind not in ("descriptors", "morgan"):
        raise ValueError(f"kind must be 'descriptors' or 'morgan', got {kind!r}")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles!r}")
    if kind == "descriptors":
        return np.array(
            [descriptor_row(mol)[name] for name in DESCRIPTOR_NAMES], dtype=np.float64
        )
    return morgan_array(mol, fp_size=fp_size).astype(np.float64)


def featurize(
    df: pd.DataFrame,
    smiles_col: str,
    label_col: str,
    kind: FeatureKind,
    cache_dir: Path | None = None,
    fp_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build X and binary y. Returns (X, y, kept_smiles)."""
    if kind not in ("descriptors", "morgan"):
        raise ValueError(f"kind must be 'descriptors' or 'morgan', got {kind!r}")
    for col in (smiles_col, label_col):
        if col not in df.columns:
            raise KeyError(f"Missing column: {col}")

    xs: list[np.ndarray] = []
    ys: list[int] = []
    kept: list[str] = []
    n_bad = 0
    for _, row in df.iterrows():
        smi = str(row[smiles_col])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            n_bad += 1
            continue
        if kind == "descriptors":
            vec = np.array(
                [descriptor_row(mol)[name] for name in DESCRIPTOR_NAMES], dtype=np.float64
            )
        else:
            vec = morgan_array(mol, fp_size=fp_size).astype(np.float64)
        xs.append(vec)
        ys.append(int(row[label_col]))
        kept.append(smi)

    if n_bad > 0:
        print(f"[features] dropped {n_bad} unparseable SMILES")
    if len(xs) == 0:
        raise ValueError("No valid molecules to featurize")

    X = np.vstack(xs)
    y = np.asarray(ys, dtype=np.int64)

    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        if kind == "descriptors":
            np.savez_compressed(cache_dir / "X_descriptors.npz", X=X, names=DESCRIPTOR_NAMES)
        else:
            np.savez_compressed(cache_dir / "X_morgan.npz", X=X)
        np.save(cache_dir / "y.npy", y)
        np.save(cache_dir / "smiles.npy", np.asarray(kept, dtype=object))

    return X, y, kept
