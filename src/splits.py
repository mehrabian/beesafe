"""Split loaders: ApisTox MaxMin/time/random plus Bemis-Murcko scaffold split."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.curate import standardize_smiles


def scaffold_split(
    smiles_list: list[str],
    frac_train: float = 0.8,
    seed: int = 0,
) -> tuple[list[int], list[int]]:
    if not 0.0 < frac_train < 1.0:
        raise ValueError(f"frac_train must be in (0, 1), got {frac_train}")
    if len(smiles_list) == 0:
        raise ValueError("smiles_list is empty")

    scaffolds: dict[str, list[int]] = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        scaf = MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)
        scaffolds[scaf].append(i)

    groups = sorted(scaffolds.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    n_train = int(frac_train * len(smiles_list))
    train: list[int] = []
    test: list[int] = []
    for _, group in groups:
        if len(train) + len(group) <= n_train:
            train.extend(group)
        else:
            test.extend(group)

    if len(train) == 0 or len(test) == 0:
        raise ValueError(
            f"Scaffold split produced empty set: n_train={len(train)} n_test={len(test)}"
        )
    _ = seed
    return train, test


def random_split(
    smiles_list: list[str],
    frac_train: float = 0.8,
    seed: int = 0,
) -> tuple[list[int], list[int]]:
    if not 0.0 < frac_train < 1.0:
        raise ValueError(f"frac_train must be in (0, 1), got {frac_train}")
    n = len(smiles_list)
    if n == 0:
        raise ValueError("smiles_list is empty")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n).tolist()
    n_train = int(frac_train * n)
    train = indices[:n_train]
    test = indices[n_train:]
    if len(train) == 0 or len(test) == 0:
        raise ValueError(
            f"Random split produced empty set: n_train={len(train)} n_test={len(test)}"
        )
    return train, test


def _load_split_csv(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing split file: {path}")
    df = pd.read_csv(path)
    if "SMILES" not in df.columns:
        raise KeyError(f"Split file missing SMILES: {path}")
    return df


def load_apistox_split(
    splits_dir: Path,
    split_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load published ApisTox train/test CSVs.

    split_name in {'maxmin', 'time', 'random'}.
    """
    if split_name not in {"maxmin", "time", "random"}:
        raise ValueError(f"Unknown split_name: {split_name!r}")
    splits_dir = Path(splits_dir)
    train = _load_split_csv(splits_dir / f"{split_name}_train.csv")
    test = _load_split_csv(splits_dir / f"{split_name}_test.csv")
    return train, test


def indices_for_smiles(
    smiles_list: list[str],
    train_smiles: list[str],
    test_smiles: list[str],
) -> tuple[list[int], list[int]]:
    """
    Map published split SMILES onto an indexed dataset via standardized SMILES.
    Compounds not in either split are dropped from both index lists.
    """
    std_all = [standardize_smiles(s) for s in smiles_list]
    if any(s is None for s in std_all):
        bad = [smiles_list[i] for i, s in enumerate(std_all) if s is None]
        raise ValueError(f"Unstandardizable SMILES in dataset (n={len(bad)}): e.g. {bad[0]!r}")

    train_set = {standardize_smiles(s) for s in train_smiles}
    test_set = {standardize_smiles(s) for s in test_smiles}
    train_set.discard(None)
    test_set.discard(None)

    train_idx = [i for i, s in enumerate(std_all) if s in train_set]
    test_idx = [i for i, s in enumerate(std_all) if s in test_set]
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            f"Split mapping empty: n_train={len(train_idx)} n_test={len(test_idx)}"
        )
    return train_idx, test_idx
