"""Unit tests for BeeSafe curation and features."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.curate import (
    binary_label_from_ld50,
    convert_units_to_ug_per_bee,
    standardize_cas_number,
    standardize_smiles,
)
from src.applicability import select_ad_threshold, sweep_ad_thresholds
from src.features import featurize_one
from src.splits import random_split, scaffold_split


def test_standardize_smiles_valid():
    out = standardize_smiles("CCO")
    assert out == "CCO"


def test_standardize_smiles_invalid():
    assert standardize_smiles("not_a_smiles") is None


def test_standardize_cas():
    assert standardize_cas_number("108952") == "108-95-2"


def test_unit_conversion():
    assert convert_units_to_ug_per_bee(1000.0, "ng/org") == 1.0
    assert convert_units_to_ug_per_bee(0.002, "mg/bee") == 2.0


def test_binary_label_threshold():
    assert binary_label_from_ld50(np.array([1.0, 2.0]), 11.0) == 1
    assert binary_label_from_ld50(np.array([20.0, 30.0]), 11.0) == 0
    assert binary_label_from_ld50(np.array([1.0, 20.0]), 11.0) is None


def test_featurize_one_morgan():
    x = featurize_one("c1ccccc1", kind="morgan")
    assert x.shape == (2048,)


def test_scaffold_split_nonempty():
    smiles = ["CCO", "CCN", "c1ccccc1", "c1ccncc1", "CC(=O)O", "CCC", "CCCC", "CCCCC"]
    tr, te = scaffold_split(smiles, frac_train=0.75)
    assert len(tr) + len(te) == len(smiles)
    assert len(tr) > 0 and len(te) > 0


def test_random_split_seeded():
    smiles = [f"C{'C'*i}" for i in range(20)]
    a = random_split(smiles, seed=0)
    b = random_split(smiles, seed=0)
    assert a == b


def test_sweep_and_select_ad_threshold():
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=int)
    y_prob = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7, 0.4, 0.6, 0.15, 0.85])
    sims = [0.9, 0.85, 0.8, 0.75, 0.2, 0.15, 0.1, 0.05, 0.88, 0.12]
    rows = sweep_ad_thresholds(
        y_true, y_prob, sims, thresholds=[0.2, 0.5, 0.7], decision_threshold=0.5
    )
    assert len(rows) == 3
    selected = select_ad_threshold(rows, min_n_in=2, min_n_out=2)
    assert "threshold" in selected
    assert selected["gap_out_minus_in"] == max(r["gap_out_minus_in"] for r in rows if r["n_in"] >= 2 and r["n_out"] >= 2)


def test_select_ad_threshold_requires_coverage():
    rows = [
        {
            "threshold": 0.9,
            "n_in": 1.0,
            "n_out": 9.0,
            "err_rate_in": 0.0,
            "err_rate_out": 0.5,
            "gap_out_minus_in": 0.5,
        }
    ]
    try:
        select_ad_threshold(rows, min_n_in=5, min_n_out=5)
        raised = False
    except ValueError:
        raised = True
    assert raised

