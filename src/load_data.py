"""Load ApisTox raw sources, reference final set, and optional UCI cross-check."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

# Units that cannot be converted to ug/bee (from ApisTox config; documented).
UNITS_TO_EXCLUDE = [
    "%",
    "AI %",
    "AI mg/L",
    "AI ng",
    "AI ng/g bdwt",
    "AI ppm",
    "AI ppm diet",
    "AI ug",
    "AI ug/g",
    "AI ug/g bdwt",
    "AI ug/ml",
    "ae ug/org",
    "ae ug/org/d",
    "ae ug/org:x",
    "mg",
    "mg/L",
    "mg/L diet",
    "mg/cm2",
    "mg/mg bdwt",
    "mg/ml diet",
    "ml/1000 org",
    "ng/mg bdwt",
    "ng/ul",
    "ug",
    "ug/eu",
    "ug/g",
    "ug/g bdwt",
    "ug/g diet",
    "ug/g org",
    "ug/ul",
    "ul/org",
]


def _require_file(path: Path) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing required file: {path}. Run: bash scripts/fetch_data.sh"
        )
    return path


def load_ecotox_raw(path: Path) -> pd.DataFrame:
    """Load ECOTOX pipe-separated export; keep columns needed for acute LD50 labeling."""
    path = _require_file(path)
    df = pd.read_csv(
        path,
        sep="|",
        usecols=[
            " Chemical Name",
            "CAS Number ",
            "Exposure Type",
            " Observed Response Mean ",
            " Observed Response Units",
            " Publication Year",
        ],
        dtype=str,
    )
    df = df.rename(
        columns={
            " Chemical Name": "name",
            "CAS Number ": "CAS_raw",
            "Exposure Type": "exposure_type",
            " Observed Response Mean ": "observed_response_mean",
            " Observed Response Units": "observed_response_unit",
            " Publication Year": "publication_year",
        }
    )
    return df


def load_ppdb_raw(path: Path) -> pd.DataFrame:
    path = _require_file(path)
    df = pd.read_csv(path, dtype=str)
    required = {"name", "CAS", "SMILES", "source", "label", "ppdb_level"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"PPDB missing columns: {sorted(missing)}")
    df["source"] = "PPDB"
    return df


def load_bpdb_raw(path: Path) -> pd.DataFrame:
    path = _require_file(path)
    df = pd.read_csv(path, dtype=str)
    required = {"name", "CAS", "SMILES", "source", "label", "ppdb_level"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"BPDB missing columns: {sorted(missing)}")
    df["source"] = "BPDB"
    return df


def load_reference_final(path: Path) -> pd.DataFrame:
    path = _require_file(path)
    df = pd.read_csv(path)
    required = {"SMILES", "label", "source", "year"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"dataset_final missing columns: {sorted(missing)}")
    return df


def load_ecotox_smiles_cache(path: Path) -> pd.DataFrame:
    """
    Offline CAS->SMILES map produced by ApisTox via PubChem.

    Used only as a SMILES resolver for ECOTOX rows; labels are still derived
    from raw LD50 measurements in our pipeline.
    """
    path = _require_file(path)
    df = pd.read_csv(path, dtype=str)
    required = {"CAS", "SMILES"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"ecotox_cleaned_data missing columns: {sorted(missing)}")
    return df[["CAS", "SMILES", "name", "CID"]].drop_duplicates(subset=["CAS"])


def load_apistox_uci() -> pd.DataFrame:
    """Optional UCI cross-check (network)."""
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=995)
    if ds.data.original is None:
        raise RuntimeError("UCI ApisTox fetch returned empty original dataframe")
    return ds.data.original


def summarize_sources(
    ecotox: pd.DataFrame,
    ppdb: pd.DataFrame,
    bpdb: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "n_ecotox_rows": int(len(ecotox)),
        "n_ppdb_rows": int(len(ppdb)),
        "n_bpdb_rows": int(len(bpdb)),
    }
