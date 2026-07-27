"""Standardization, ECOTOX LD50 labeling, merge/dedup, agreement vs published ApisTox."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from src.load_data import (
    UNITS_TO_EXCLUDE,
    load_bpdb_raw,
    load_ecotox_raw,
    load_ecotox_smiles_cache,
    load_ppdb_raw,
    load_reference_final,
)

_uncharger = rdMolStandardize.Uncharger()

EXPOSURE_TO_TOX_TYPE = {
    "Diet, unspecified": "Oral",
    "Drinking water": "Oral",
    "Food": "Oral",
    "Dermal": "Contact",
    "Direct application": "Contact",
    "Topical, general": "Contact",
    "Multiple routes between application groups": "Other",
    "Oral via capsule": "Other",
    "Spray, unspecified": "Other",
    "Environmental, unspecified": "Other",
}

UG_PER_BEE_UNITS = {
    "AI ug/org",
    "AI ug/org/d",
    "ug/bee",
    "ug/org",
    "ug/org/d",
}
NG_PER_ORG_UNITS = {"AI ng/org", "AI ng/org/d", "ng/org"}
MG_PER_ORG_UNITS = {"AI mg/org", "mg/bee", "mg/org"}


def standardize_smiles(smiles: str) -> str | None:
    """Cleanup → FragmentParent → Uncharger → canonical SMILES. None if unparseable."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = rdMolStandardize.Cleanup(mol)
    mol = rdMolStandardize.FragmentParent(mol)
    mol = _uncharger.uncharge(mol)
    return Chem.MolToSmiles(mol)


def standardize_cas_number(cas_ecotox: str) -> str:
    """ECOTOX CAS integers → standard XXXXX-XX-X (e.g. 108952 → 108-95-2)."""
    digits = "".join(ch for ch in str(cas_ecotox) if ch.isdigit())
    if len(digits) < 3:
        raise ValueError(f"CAS too short to standardize: {cas_ecotox!r}")
    return f"{digits[:-3]}-{digits[-3:-1]}-{digits[-1]}"


def convert_units_to_ug_per_bee(value: float, unit: str) -> float:
    if unit in UG_PER_BEE_UNITS:
        return float(value)
    if unit in NG_PER_ORG_UNITS:
        return float(value) / 1000.0
    if unit in MG_PER_ORG_UNITS:
        return float(value) * 1000.0
    if unit == "pg/org":
        return float(value) / 1_000_000.0
    raise ValueError(f"Cannot convert unit to ug/bee: {unit!r}")


def binary_label_from_ld50(
    measurements: np.ndarray,
    toxic_threshold_ug_per_bee: float,
) -> int | None:
    """
    EPA acute binary label matching ApisTox:
      toxic (1) if ALL measurements <= threshold
      non-toxic (0) if ALL measurements >= threshold
      None if measurements straddle the threshold (inconclusive)

    Threshold = 11 ug/bee (highly + moderately toxic under EPA acute criteria).
    """
    if measurements.size == 0:
        return None
    min_val = float(np.min(measurements))
    max_val = float(np.max(measurements))
    if max_val <= toxic_threshold_ug_per_bee:
        return 1
    if min_val >= toxic_threshold_ug_per_bee:
        return 0
    return None


def ppdb_level_from_ld50(measurements: np.ndarray) -> int:
    """PPDB 3-level scheme on median LD50 (ug/bee)."""
    med = float(np.median(measurements))
    if med > 100.0:
        return 0
    if med > 1.0:
        return 1
    return 2


def _process_aeru_table(df: pd.DataFrame, source_name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    report: dict[str, Any] = {"source": source_name, "n_in": int(len(df))}
    working = df.copy()
    working["label"] = pd.to_numeric(working["label"], errors="coerce")
    working["ppdb_level"] = pd.to_numeric(working["ppdb_level"], errors="coerce")
    working = working.dropna(subset=["SMILES", "label"]).copy()
    report["n_after_dropna"] = int(len(working))

    working["smiles_std"] = working["SMILES"].map(standardize_smiles)
    n_bad = int(working["smiles_std"].isna().sum())
    working = working.dropna(subset=["smiles_std"]).copy()
    report["n_invalid_smiles"] = n_bad
    report["n_after_standardize"] = int(len(working))

    for col in ("herbicide", "fungicide", "insecticide", "other_agrochemical"):
        if col not in working.columns:
            working[col] = 0
        working[col] = pd.to_numeric(working[col], errors="coerce").fillna(0).astype(int)

    if "CID" not in working.columns:
        working["CID"] = pd.NA
    if "toxicity_type" not in working.columns:
        working["toxicity_type"] = "Unknown"

    out = working[
        [
            "name",
            "CID",
            "CAS",
            "smiles_std",
            "source",
            "toxicity_type",
            "herbicide",
            "fungicide",
            "insecticide",
            "other_agrochemical",
            "label",
            "ppdb_level",
        ]
    ].rename(columns={"smiles_std": "SMILES"})
    out["label"] = out["label"].astype(int)
    out["ppdb_level"] = out["ppdb_level"].astype(int)
    out["source"] = source_name
    report["n_out"] = int(len(out))
    return out.reset_index(drop=True), report


def process_ecotox(
    df_raw: pd.DataFrame,
    smiles_cache: pd.DataFrame,
    toxic_threshold_ug_per_bee: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Derive ECOTOX labels from acute LD50; attach SMILES via CAS cache."""
    report: dict[str, Any] = {"source": "ECOTOX", "n_in": int(len(df_raw))}
    df = df_raw.copy()

    invalid_units = df["observed_response_unit"].isin(UNITS_TO_EXCLUDE)
    report["n_excluded_invalid_units"] = int(invalid_units.sum())
    df = df[~invalid_units].copy()

    unknown = df["observed_response_mean"] == "NR"
    report["n_excluded_unknown_response"] = int(unknown.sum())
    df = df[~unknown].copy()
    df["observed_response_mean"] = (
        df["observed_response_mean"].astype(str).str.replace("/", "", regex=False)
    )
    df["observed_response_mean"] = pd.to_numeric(df["observed_response_mean"], errors="coerce")
    df = df.dropna(subset=["observed_response_mean"]).copy()
    report["n_after_numeric_response"] = int(len(df))

    convertible = df["observed_response_unit"].apply(
        lambda u: u in UG_PER_BEE_UNITS
        or u in NG_PER_ORG_UNITS
        or u in MG_PER_ORG_UNITS
        or u == "pg/org"
    )
    report["n_excluded_nonconvertible_units"] = int((~convertible).sum())
    df = df[convertible].copy()
    df["ld50_ug_bee"] = [
        convert_units_to_ug_per_bee(v, u)
        for v, u in zip(df["observed_response_mean"], df["observed_response_unit"])
    ]
    df["CAS"] = df["CAS_raw"].map(standardize_cas_number)
    df["toxicity_type"] = df["exposure_type"].map(EXPOSURE_TO_TOX_TYPE)
    missing_tox = df["toxicity_type"].isna()
    report["n_excluded_unknown_exposure"] = int(missing_tox.sum())
    df = df[~missing_tox].copy()
    report["n_after_preprocess"] = int(len(df))

    # Aggregate measurements per CAS x toxicity_type
    records: list[dict[str, Any]] = []
    n_inconclusive = 0
    for (cas, tox_type), grp in df.groupby(["CAS", "toxicity_type"]):
        measurements = grp["ld50_ug_bee"].to_numpy(dtype=float)
        label = binary_label_from_ld50(measurements, toxic_threshold_ug_per_bee)
        if label is None:
            n_inconclusive += 1
            continue
        records.append(
            {
                "CAS": cas,
                "toxicity_type": tox_type,
                "median_ld50": float(np.median(measurements)),
                "label": int(label),
                "ppdb_level": int(ppdb_level_from_ld50(measurements)),
                "name": str(grp["name"].iloc[0]),
            }
        )
    report["n_cas_tox_type_inconclusive"] = n_inconclusive
    stats = pd.DataFrame.from_records(records)
    report["n_cas_tox_type_labeled"] = int(len(stats))
    if len(stats) == 0:
        raise ValueError("ECOTOX processing produced zero labeled CAS/tox-type groups")

    # Worst (lowest median LD50) toxicity type per CAS
    worst_rows: list[dict[str, Any]] = []
    for cas, grp in stats.groupby("CAS"):
        worst = grp.loc[grp["median_ld50"].idxmin()]
        worst_rows.append(
            {
                "CAS": cas,
                "name": worst["name"],
                "toxicity_type": worst["toxicity_type"],
                "label": int(worst["label"]),
                "ppdb_level": int(worst["ppdb_level"]),
                "median_ld50": float(worst["median_ld50"]),
            }
        )
    labeled = pd.DataFrame.from_records(worst_rows)
    report["n_unique_cas_labeled"] = int(len(labeled))

    smiles_map = smiles_cache.drop_duplicates(subset=["CAS"]).set_index("CAS")
    labeled = labeled.merge(
        smiles_map[["SMILES", "CID"]],
        left_on="CAS",
        right_index=True,
        how="left",
    )
    n_no_smi = int(labeled["SMILES"].isna().sum())
    report["n_missing_smiles_in_cache"] = n_no_smi
    labeled = labeled.dropna(subset=["SMILES"]).copy()

    labeled["smiles_std"] = labeled["SMILES"].map(standardize_smiles)
    n_bad = int(labeled["smiles_std"].isna().sum())
    labeled = labeled.dropna(subset=["smiles_std"]).copy()
    report["n_invalid_smiles"] = n_bad

    labeled["source"] = "ECOTOX"
    labeled["herbicide"] = 0
    labeled["fungicide"] = 0
    labeled["insecticide"] = 0
    labeled["other_agrochemical"] = 0
    if "CID" not in labeled.columns:
        labeled["CID"] = pd.NA

    out = labeled[
        [
            "name",
            "CID",
            "CAS",
            "smiles_std",
            "source",
            "toxicity_type",
            "herbicide",
            "fungicide",
            "insecticide",
            "other_agrochemical",
            "label",
            "ppdb_level",
        ]
    ].rename(columns={"smiles_std": "SMILES"})
    report["n_out"] = int(len(out))
    report["toxic_threshold_ug_per_bee"] = float(toxic_threshold_ug_per_bee)
    return out.reset_index(drop=True), report


def _select_preferred_row(group: pd.DataFrame) -> pd.Series:
    preference = {"PPDB": 3, "BPDB": 2, "ECOTOX": 1}
    ranked = group.copy()
    ranked["_pref"] = ranked["source"].map(preference)
    if ranked["_pref"].isna().any():
        bad = ranked.loc[ranked["_pref"].isna(), "source"].unique().tolist()
        raise ValueError(f"Unknown source(s) in preference ranking: {bad}")
    ranked = ranked.sort_values("_pref", ascending=False)
    return ranked.iloc[0].drop(labels=["_pref"])


def deduplicate(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if column not in df.columns:
        raise KeyError(f"Dedup column missing: {column}")
    rows = []
    for _, grp in df.groupby(column, dropna=False):
        if len(grp) == 1:
            rows.append(grp.iloc[0])
        else:
            rows.append(_select_preferred_row(grp))
    return pd.DataFrame(rows).reset_index(drop=True)


def attach_years_from_reference(curated: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Attach first-publication year from published ApisTox by canonical SMILES, else CAS."""
    out = curated.copy()
    ref = reference.copy()
    ref["smiles_std"] = ref["SMILES"].map(standardize_smiles)
    ref = ref.dropna(subset=["smiles_std"])
    year_by_smi = (
        ref.groupby("smiles_std")["year"].min().astype("Int64").to_dict()
    )
    year_by_cas = (
        ref.dropna(subset=["CAS"]).groupby("CAS")["year"].min().astype("Int64").to_dict()
        if "CAS" in ref.columns
        else {}
    )
    years = []
    for _, row in out.iterrows():
        y = year_by_smi.get(row["SMILES"])
        if y is None or (isinstance(y, float) and np.isnan(y)):
            y = year_by_cas.get(row["CAS"])
        years.append(y)
    out["year"] = pd.array(years, dtype="Int64")
    return out


def agreement_vs_reference(
    curated: pd.DataFrame,
    reference: pd.DataFrame,
) -> dict[str, Any]:
    """Compare our curated set to published dataset_final on canonical SMILES."""
    ref = reference.copy()
    ref["smiles_std"] = ref["SMILES"].map(standardize_smiles)
    ref = ref.dropna(subset=["smiles_std"])
    ref_by_smi = ref.drop_duplicates(subset=["smiles_std"]).set_index("smiles_std")

    ours = curated.copy()
    ours_by_smi = ours.drop_duplicates(subset=["SMILES"]).set_index("SMILES")

    shared = sorted(set(ours_by_smi.index) & set(ref_by_smi.index))
    only_ours = sorted(set(ours_by_smi.index) - set(ref_by_smi.index))
    only_ref = sorted(set(ref_by_smi.index) - set(ours_by_smi.index))

    label_agree = 0
    label_disagree = 0
    disagreements: list[dict[str, Any]] = []
    for smi in shared:
        o = int(ours_by_smi.loc[smi, "label"])
        r = int(ref_by_smi.loc[smi, "label"])
        if o == r:
            label_agree += 1
        else:
            label_disagree += 1
            if len(disagreements) < 50:
                disagreements.append(
                    {
                        "SMILES": smi,
                        "our_label": o,
                        "ref_label": r,
                        "our_source": str(ours_by_smi.loc[smi, "source"]),
                        "ref_source": str(ref_by_smi.loc[smi, "source"]),
                        "name": str(ours_by_smi.loc[smi, "name"]),
                    }
                )

    n_shared = len(shared)
    return {
        "n_curated": int(len(ours_by_smi)),
        "n_reference": int(len(ref_by_smi)),
        "n_shared_smiles": n_shared,
        "n_only_ours": int(len(only_ours)),
        "n_only_reference": int(len(only_ref)),
        "n_label_agree": label_agree,
        "n_label_disagree": label_disagree,
        "label_agreement_rate": (float(label_agree) / n_shared) if n_shared else float("nan"),
        "disagreement_examples": disagreements,
    }


def curate_from_raw(
    ecotox_path: Path,
    ppdb_path: Path,
    bpdb_path: Path,
    smiles_cache_path: Path,
    reference_path: Path,
    toxic_threshold_ug_per_bee: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Full curation pipeline.

    Returns (curated_df, funnel_report).
    """
    funnel: dict[str, Any] = {
        "toxic_threshold_ug_per_bee": float(toxic_threshold_ug_per_bee),
        "source_preference": ["PPDB", "BPDB", "ECOTOX"],
        "label_rule": (
            f"binary toxic (1) if all LD50 measurements < {toxic_threshold_ug_per_bee} ug/bee; "
            f"non-toxic (0) if all >= {toxic_threshold_ug_per_bee}; mixed dropped"
        ),
    }

    ecotox_raw = load_ecotox_raw(ecotox_path)
    ppdb_raw = load_ppdb_raw(ppdb_path)
    bpdb_raw = load_bpdb_raw(bpdb_path)
    smiles_cache = load_ecotox_smiles_cache(smiles_cache_path)
    reference = load_reference_final(reference_path)

    funnel["n_ecotox_raw_rows"] = int(len(ecotox_raw))
    funnel["n_ppdb_raw_rows"] = int(len(ppdb_raw))
    funnel["n_bpdb_raw_rows"] = int(len(bpdb_raw))

    df_ecotox, r_eco = process_ecotox(ecotox_raw, smiles_cache, toxic_threshold_ug_per_bee)
    df_ppdb, r_ppdb = _process_aeru_table(ppdb_raw, "PPDB")
    df_bpdb, r_bpdb = _process_aeru_table(bpdb_raw, "BPDB")
    funnel["ecotox"] = r_eco
    funnel["ppdb"] = r_ppdb
    funnel["bpdb"] = r_bpdb

    combined = pd.concat([df_ecotox, df_ppdb, df_bpdb], ignore_index=True)
    funnel["n_merged"] = int(len(combined))

    combined = combined.drop_duplicates(subset=["CAS", "SMILES", "label"]).reset_index(drop=True)
    funnel["n_after_exact_dup_drop"] = int(len(combined))

    combined = deduplicate(combined, "SMILES")
    funnel["n_after_smiles_dedup"] = int(len(combined))
    combined = deduplicate(combined, "CAS")
    funnel["n_after_cas_dedup"] = int(len(combined))

    combined = attach_years_from_reference(combined, reference)
    funnel["n_with_year"] = int(combined["year"].notna().sum())
    funnel["n_missing_year"] = int(combined["year"].isna().sum())

    combined["label"] = combined["label"].astype(int)
    combined["ppdb_level"] = combined["ppdb_level"].astype(int)
    funnel["class_balance"] = {
        "n_toxic_1": int((combined["label"] == 1).sum()),
        "n_nontoxic_0": int((combined["label"] == 0).sum()),
        "frac_toxic": float((combined["label"] == 1).mean()),
    }
    funnel["n_final"] = int(len(combined))

    agreement = agreement_vs_reference(combined, reference)
    funnel["agreement"] = agreement

    cols = [
        "name",
        "CID",
        "CAS",
        "SMILES",
        "source",
        "year",
        "toxicity_type",
        "herbicide",
        "fungicide",
        "insecticide",
        "other_agrochemical",
        "label",
        "ppdb_level",
    ]
    for c in cols:
        if c not in combined.columns:
            raise KeyError(f"Curated output missing column: {c}")
    curated = combined[cols].sort_values(by="year", na_position="last").reset_index(drop=True)
    return curated, funnel


def save_funnel(funnel: dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(funnel, f, indent=2, default=str)
