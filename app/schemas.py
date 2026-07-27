"""Pydantic schemas for BeeSafe API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    smiles: str = Field(..., min_length=1, description="Query SMILES")


class NearestAnalog(BaseModel):
    smiles: str
    label: int
    tanimoto: float
    index: int


class PredictResponse(BaseModel):
    input: str
    standardized: str
    prob_bee_toxic: float
    prediction: str
    in_domain: bool
    max_train_tanimoto: float
    nearest_analogs: list[NearestAnalog]
    threshold: float
