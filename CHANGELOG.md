# CHANGELOG

## 0.1.2 — resume bullets in docs

- What: Added `RESUME_BULLETS.md` and a Resume bullets section in `README.md`.
- Why: Portfolio/job applications need copy-paste, number-backed bullets tied to evaluated artifacts.
- Files: `RESUME_BULLETS.md`, `README.md`, `CHANGELOG.md`.

## 0.1.1 — AD threshold evidence-based update

- What: Raised `AD_TANIMOTO_THRESHOLD` from 0.3 → 0.55 after MaxMin holdout sweep; added `sweep_ad_thresholds` / `select_ad_threshold`; pipeline writes `results/ad_threshold_sweep.csv`; GitHub Actions CI for pytest.
- Why: At 0.3, in-domain vs out-of-domain error rates were nearly identical (~17–18%), so the AD flag was not informative. At 0.55, gap is ~0.15 (err_in ~6%, err_out ~21%).
- Files: `00-config.py`, `src/applicability.py`, `run_pipeline.py`, `scripts/refresh_ad.py`, `tests/test_core.py`, `MODEL_CARD.md`, `README.md`, `.github/workflows/ci.yml`, `CHANGELOG.md`, `results/ad_threshold_sweep.csv`, `results/ad_threshold_sweep.png`, `results/ad_similarity_hist.png`.

## 0.1.0 — initial BeeSafe portfolio build

- What: Full Phases 0–7 scaffold and executed pipeline (curation, featurization, honest splits, calibration, chemspace/AD/interpretability, FastAPI+Ketcher, temporal deep-dive).
- Why: Portfolio-grade agrochemical QSAR with primary-source curation and deployment.
- Files: `src/*`, `app/*`, `web/index.html`, `run_pipeline.py`, `scripts/fetch_data.sh`, `notebooks/*`, `MODEL_CARD.md`, `README.md`, `Dockerfile`, `00-config.py`, `environment.yml`.
