#!/usr/bin/env bash
set -eo pipefail
curl -s http://127.0.0.1:7860/health
echo
# caffeine (expect low-risk-ish) and imidacloprid-like neonic
curl -s -X POST http://127.0.0.1:7860/predict \
  -H 'Content-Type: application/json' \
  -d '{"smiles":"CN1C=NC2=C1C(=O)N(C(=O)N2C)C"}'
echo
curl -s -X POST http://127.0.0.1:7860/predict \
  -H 'Content-Type: application/json' \
  -d '{"smiles":"CCN1C(=O)N(C)C(=O)C2=C1N=CN2C"}'
echo
