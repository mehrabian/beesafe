"""FastAPI backend for BeeSafe pollinator toxicity predictions."""
from __future__ import annotations

import importlib.util
import pickle
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("config", ROOT / "00-config.py")
assert spec is not None and spec.loader is not None
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)

from app.schemas import NearestAnalog, PredictRequest, PredictResponse
from src.applicability import in_domain, nearest_analogs
from src.curate import standardize_smiles
from src.features import featurize_one

_STATE: dict[str, Any] = {}


def _load_artifacts() -> None:
    if not config.MODEL_BUNDLE_PATH.is_file():
        raise FileNotFoundError(
            f"Missing model bundle: {config.MODEL_BUNDLE_PATH}. Run run_pipeline.py first."
        )
    if not config.TRAIN_FPS_PATH.is_file():
        raise FileNotFoundError(f"Missing train fingerprints: {config.TRAIN_FPS_PATH}")
    if not config.TRAIN_REF_PATH.is_file():
        raise FileNotFoundError(f"Missing train reference: {config.TRAIN_REF_PATH}")

    bundle = joblib.load(config.MODEL_BUNDLE_PATH)
    for key in ("model", "threshold", "feature_kind"):
        if key not in bundle:
            raise KeyError(f"Model bundle missing key: {key}")

    with open(config.TRAIN_FPS_PATH, "rb") as f:
        train_fps = pickle.load(f)
    train_df = pd.read_csv(config.TRAIN_REF_PATH)
    for col in ("smiles", "label"):
        if col not in train_df.columns:
            raise KeyError(f"train_reference missing column: {col}")

    _STATE["bundle"] = bundle
    _STATE["train_fps"] = train_fps
    _STATE["train_smiles"] = train_df["smiles"].astype(str).tolist()
    _STATE["train_labels"] = train_df["label"].astype(int).tolist()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_artifacts()
    yield
    _STATE.clear()


app = FastAPI(
    title="BeeSafe — Pollinator Toxicity Predictor",
    description=(
        "Calibrated QSAR for acute honey-bee toxicity with applicability-domain flag. "
        "Non-commercial demo. Training data: ApisTox (CC-BY-NC-4.0)."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

WEB_DIR = ROOT / "web"
if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(500, f"Missing frontend: {index_path}")
    return FileResponse(index_path)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "license": config.APISTOX_LICENSE}


@app.post("/predict", response_model=PredictResponse)
def predict(q: PredictRequest) -> PredictResponse:
    if Chem.MolFromSmiles(q.smiles) is None:
        raise HTTPException(status_code=400, detail="Invalid SMILES")

    smi = standardize_smiles(q.smiles)
    if smi is None:
        raise HTTPException(status_code=400, detail="Could not standardize SMILES")

    bundle = _STATE["bundle"]
    kind = bundle["feature_kind"]
    X = featurize_one(smi, kind=kind, fp_size=config.MORGAN_FP_SIZE).reshape(1, -1)
    scaler = bundle.get("scaler")
    if scaler is not None:
        X = scaler.transform(X)

    model = bundle["model"]
    if not hasattr(model, "predict_proba"):
        raise RuntimeError("Loaded model has no predict_proba")
    prob = float(np.asarray(model.predict_proba(X))[0, 1])
    threshold = float(bundle["threshold"])
    label = "bee-toxic" if prob >= threshold else "low-risk"

    is_in, sim = in_domain(smi, _STATE["train_fps"], config.AD_TANIMOTO_THRESHOLD)
    hits = nearest_analogs(
        smi,
        _STATE["train_fps"],
        _STATE["train_smiles"],
        _STATE["train_labels"],
        k=config.NEAREST_ANALOGS_K,
    )

    return PredictResponse(
        input=q.smiles,
        standardized=smi,
        prob_bee_toxic=round(prob, 3),
        prediction=label,
        in_domain=bool(is_in),
        max_train_tanimoto=round(sim, 3),
        nearest_analogs=[NearestAnalog(**h) for h in hits],
        threshold=threshold,
    )
