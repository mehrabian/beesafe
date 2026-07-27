# Model Card — BeeSafe Pollinator Toxicity Predictor

## Model details

- **Task:** Binary classification — acute honey-bee (*Apis mellifera*) toxicity from SMILES.
- **Architecture:** XGBoost on Morgan fingerprints (radius=2, 2048 bits), wrapped in `CalibratedClassifierCV` (isotonic, 5-fold).
- **Operating threshold:** 0.5 on calibrated P(bee-toxic).
- **Version:** 0.1.0
- **Intended use:** Pre-synthesis / early-discovery triage and prioritization for agrochemical candidates. **Not** a regulatory substitute for EPA/EFSA bee risk assessment.

## Training data

- **Primary:** ApisTox benchmark (Adamczyk et al., 2025), Scientific Data.
- **Our curation:** Raw ECOTOX / PPDB / BPDB ingested via `src/curate.py` with EPA LD50 threshold **11 µg/bee**, source preference PPDB > BPDB > ECOTOX, RDKit `rdMolStandardize` canonicalization.
- **Agreement vs published `dataset_final.csv`:** 955/957 shared SMILES labels agree (99.8%). Two documented disagreements (Bromoxynil-potassium, Zineb) driven by source preference.
- **N (standardized modeling set):** 957 compounds after RDKit standardization.
- **Class balance:** ~29% toxic (label=1), ~71% non-toxic (label=0).
- **License of training data:** CC-BY-NC-4.0 — this demo is **non-commercial**. Cite ApisTox.

## Evaluation

Honest splits (not random-only):

| Split | Model | Features | AUROC | AUPRC | MCC |
|-------|-------|----------|-------|-------|-----|
| MaxMin | RF | Morgan | 0.778 | 0.639 | 0.513 |
| MaxMin | XGB | Morgan | 0.767 | 0.568 | 0.402 |
| Time | RF | Morgan | 0.791 | 0.635 | 0.490 |
| Time | XGB | Morgan | 0.739 | 0.593 | 0.453 |
| Scaffold | RF | Morgan | 0.771 | 0.684 | 0.556 |
| Random (leakage demo) | RF | Morgan | 0.867 | 0.817 | 0.652 |

Fingerprints beat physicochemical descriptors on every hard split. Random split inflates AUROC vs MaxMin/time — do not cite random as the headline number.

## Calibration

Isotonic calibration on the MaxMin training fold. Reliability curve and calibrated probability histogram saved under `results/`.

## Applicability domain

Nearest-neighbor Tanimoto (Morgan) to the training set; threshold **0.55** (selected on MaxMin holdout by maximizing `err_rate_out - err_rate_in` with `min_n_in=min_n_out=30`; see `results/ad_threshold_sweep.csv`). At 0.3 the in/out error rates were nearly identical (~17–18%); at 0.55 in-domain error drops to ~6% vs ~21% out-of-domain. Out-of-domain queries are flagged in the API. Always treat OOD predictions as unreliable.

## Chemical-space claim

Agrochemical ApisTox space separates from drug-like Tox21 space (PCA/UMAP). A Tox21 NR-AR model transfers poorly to bee toxicity (AUROC ~0.40) vs a domain agro model (~0.84) — pharma QSAR is not a drop-in for pollinator risk.

## Limitations and safety

- Acute adult LD50 only — not chronic, larval, or sublethal endpoints.
- Small curated N (~1k); activity cliffs and rare scaffolds remain hard.
- Experimental confirmation required for any decision.
- Not validated for regulatory submission.
- CC-BY-NC training data: keep deployments non-commercial and cite authors.

## Citation

Adamczyk, Poziemski, Siedlecki (2025), *ApisTox: a new benchmark dataset for the classification of small molecules toxicity on honey bees*, Scientific Data. DOI 10.1038/s41597-024-04232-w. Zenodo 10.5281/zenodo.13350981. UCI id=995. License CC-BY-NC-4.0.
