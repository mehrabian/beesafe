# Resume bullets — BeeSafe

Copy/adapt these for applications. Numbers are from this repo's evaluated artifacts (`results/`, `MODEL_CARD.md`).

## Primary (portfolio / ML / cheminformatics)

- Built an end-to-end honey-bee acute toxicity QSAR from primary ecotoxicology sources (ECOTOX / PPDB / BPDB), reconciling a curated set of 957 structures against the published ApisTox benchmark at 99.8% label agreement (955/957).
- Evaluated models under honest chemical splits (MaxMin / time / scaffold), reporting RF + Morgan AUROC 0.78 / 0.79 / 0.77 — and showed that a random split inflates AUROC to 0.87, so leakage-prone metrics are not the headline.
- Demonstrated that agrochemical chemical space is distinct from drug-like Tox21 space: a pharma NR-AR model transferred at AUROC ~0.40 vs ~0.84 for a domain agro model on the same bee-toxicity labels.
- Deployed a FastAPI + Ketcher screening app with isotonic-calibrated probabilities, nearest-neighbor analogs, and an applicability-domain flag; raised the Tanimoto AD threshold from 0.30 → 0.55 after a MaxMin error-gap sweep (in-domain error ~6% vs ~21% out-of-domain).
- Quantified temporal generalization (train ≤ cut year, test newer compounds), with AUROC ranging 0.68–0.77 across 1990/2000/2010/2015 cuts, documenting where the model fails on newer chemistry.

## Short variants (tight space)

- End-to-end pollinator-toxicity QSAR: primary-source curation (N=957, 99.8% ApisTox agreement), honest MaxMin/time/scaffold eval (AUROC ~0.78), FastAPI deployment with calibrated probs + AD safeguard.
- Showed pharma→agro QSAR transfer failure (AUROC ~0.40 vs ~0.84 domain) and fixed a non-informative AD threshold via holdout error-gap sweep (0.30 → 0.55).

## Skills keywords (optional skills line)

Python · RDKit · scikit-learn · XGBoost · FastAPI · QSAR · applicability domain · model calibration · cheminformatics · MLOps (Docker / CI)

## Citation reminder

Training data: ApisTox (CC-BY-NC-4.0). Keep deployments non-commercial; cite Adamczyk et al., Scientific Data 2025.
