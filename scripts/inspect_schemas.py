"""One-shot schema inspection for ApisTox raw/reference files."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def peek(path: Path) -> None:
    for sep in ["|", ",", ";", "\t"]:
        try:
            df = pd.read_csv(path, sep=sep, nrows=5, dtype=str)
            if df.shape[1] > 1:
                print(f"=== {path.name} sep={sep!r} n_cols={df.shape[1]} ===")
                print("cols:", list(df.columns))
                print(df.head(2).to_string())
                print()
                return
        except Exception as exc:  # noqa: BLE001 — inspect only
            print(f"{path.name} sep={sep!r} failed: {exc}")
    raise FileNotFoundError(f"Could not parse {path}")


def main() -> None:
    for name in ("ecotox", "ppdb", "bpdb"):
        peek(ROOT / "data" / "raw" / f"{name}.csv")

    final = pd.read_csv(ROOT / "data" / "reference" / "dataset_final.csv")
    print("=== dataset_final ===")
    print("cols:", list(final.columns))
    print("n=", len(final))
    print(final.head(3).to_string())
    if "label" in final.columns:
        print("label counts:\n", final["label"].value_counts(dropna=False))
    if "ppdb_level" in final.columns:
        print("ppdb_level counts:\n", final["ppdb_level"].value_counts(dropna=False))
    print()

    train = pd.read_csv(ROOT / "data" / "reference" / "splits" / "maxmin_train.csv", nrows=3)
    print("=== maxmin_train cols ===", list(train.columns))
    print(train.head(2).to_string())


if __name__ == "__main__":
    main()
