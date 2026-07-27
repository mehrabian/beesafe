# BeeSafe — Pollinator Toxicity Predictor

**Live demo:** _deploy to Hugging Face Spaces (see below) — URL goes here_

> I built and deployed a QSAR model that flags candidate agrochemicals likely to harm pollinators, curated from primary ecotoxicology databases, with an applicability-domain safeguard and an honest account of where it fails.

**Non-commercial demo.** Training data: [ApisTox](https://doi.org/10.1038/s41597-024-04232-w) (CC-BY-NC-4.0).

## In one sentence

Paste or draw a pesticide-like molecule → calibrated P(bee-toxic) + in/out-of-domain flag + nearest ApisTox analogs.

## Why this is not a re-skinned drug tutorial

- Agrochemicals occupy a **distinct chemical space** from Tox21/drug-like sets (see `results/chemspace_umap.png`).
- A pharma Tox21 model **transfers poorly** to bee toxicity (AUROC ~0.40 vs ~0.84 domain) — `results/pharma_transfer_failure.png`.
- Curation starts from **raw** ECOTOX / PPDB / BPDB, not a pre-split CSV — then reconciles against the published ApisTox table (**99.8% label agreement** on 957 shared structures).

## Quickstart

```bash
cd /mnt/c/mnt/00-beesafe
source ~/anaconda3/etc/profile.d/conda.sh && conda activate beesafe
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
bash scripts/fetch_data.sh
python run_pipeline.py
uvicorn app.main:app --reload --port 7860
```

Open http://127.0.0.1:7860

### Docker

```bash
cd /mnt/c/mnt/00-beesafe
docker build -t beesafe .
docker run --rm -p 7860:7860 beesafe
```

## Honest evaluation (headline numbers)

RF + Morgan on published MaxMin / time / scaffold splits (AUROC / AUPRC / MCC):

| Split | AUROC | AUPRC | MCC |
|-------|-------|-------|-----|
| MaxMin | 0.778 | 0.639 | 0.513 |
| Time | 0.791 | 0.635 | 0.490 |
| Scaffold | 0.771 | 0.684 | 0.556 |
| Random (inflated) | 0.867 | 0.817 | 0.652 |

Full table: `results/split_comparison.csv`. Reliability curve: `results/reliability_curve.png`.

## Curation funnel (Phase 1)

- Raw ECOTOX LD50 → µg/bee conversion → EPA binary label at **11 µg/bee** (all-agree rule; straddling measurements dropped).
- PPDB/BPDB already labeled; SMILES standardized with `rdMolStandardize`.
- Dedup preference: **PPDB > BPDB > ECOTOX**.
- Agreement vs ApisTox `dataset_final.csv`: **955/957** labels match. Two disagreements documented in `data/processed/agreement_report.json`.

## Applicability domain and interpretability

- Tanimoto NN AD flag in the API (threshold **0.55**, selected via MaxMin error-gap sweep; `results/ad_threshold_sweep.csv`, `results/ad_vs_error.png`).
- Toxicophore enrichment for neonicotinoid-like / OP / carbamate / pyrethroid-like SMARTS (`results/toxicophore_recovery.png`).
- Worst MaxMin misclassifications: `results/error_analysis.md`.

## Temporal generalization (Phase 7)

Train on compounds with year ≤ cut, test on newer ones:

| Cut year | AUROC | AUPRC |
|----------|-------|-------|
| 1990 | 0.676 | 0.486 |
| 2000 | 0.730 | 0.576 |
| 2010 | 0.768 | 0.680 |
| 2015 | 0.715 | 0.607 |

Figure: `results/temporal_generalization.png`.

## Repo layout

See `PLAN.md`. Science in `src/`, app in `app/` + `web/`, artifacts in `models/` + `results/`.


## Resume bullets

See [`RESUME_BULLETS.md`](RESUME_BULLETS.md) for copy-paste variants. Headline bullets:

- Built end-to-end honey-bee acute toxicity QSAR from primary ECOTOX / PPDB / BPDB sources; curated **957** structures with **99.8%** label agreement vs published ApisTox (955/957).
- Honest MaxMin / time / scaffold evaluation (RF + Morgan AUROC **0.78 / 0.79 / 0.77**); documented that random splits inflate AUROC to **0.87**.
- Showed drug-like Tox21 models transfer poorly to bee toxicity (AUROC **~0.40** vs **~0.84** domain agro model) and separated agro vs pharma chemical space (PCA/UMAP).
- Shipped FastAPI + Ketcher demo with calibrated probabilities, nearest analogs, and Tanimoto AD flag; raised AD threshold **0.30 → 0.55** after MaxMin error-gap sweep (in-domain error **~6%** vs **~21%** OOD).
- Temporal holdouts (cut years 1990–2015): AUROC **0.68–0.77**, with explicit failure analysis on newer chemistry.

## Hugging Face Spaces deploy

1. Create a new Space (Docker SDK, non-commercial).
2. Push this repo including `models/` artifacts (do not redistribute raw ApisTox CSVs; keep `data/` gitignored).
3. Use `README_HF.md` as the Space README.
4. Paste the public URL at the top of this file.

## Citation

Adamczyk, Poziemski, Siedlecki (2025), *ApisTox*, Scientific Data. DOI [10.1038/s41597-024-04232-w](https://doi.org/10.1038/s41597-024-04232-w). Zenodo 10.5281/zenodo.13350981. UCI id=995. **CC-BY-NC-4.0**.

## Limitations

Acute adult toxicity only; small N; requires experimental confirmation; not a regulatory substitute. See `MODEL_CARD.md`.
