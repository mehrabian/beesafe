"""Tunable parameters for BeeSafe pollinator toxicity predictor."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Paths
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_REFERENCE_DIR = PROJECT_ROOT / "data" / "reference"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

ECOTOX_CSV = DATA_RAW_DIR / "ecotox.csv"
PPDB_CSV = DATA_RAW_DIR / "ppdb.csv"
BPDB_CSV = DATA_RAW_DIR / "bpdb.csv"

REFERENCE_FINAL_CSV = DATA_REFERENCE_DIR / "dataset_final.csv"
SPLITS_DIR = DATA_REFERENCE_DIR / "splits"

CURATED_CSV = DATA_PROCESSED_DIR / "curated.csv"
FUNNEL_JSON = DATA_PROCESSED_DIR / "funnel_report.json"
AGREEMENT_JSON = DATA_PROCESSED_DIR / "agreement_report.json"

DESCRIPTOR_CACHE = DATA_PROCESSED_DIR / "X_descriptors.npz"
MORGAN_CACHE = DATA_PROCESSED_DIR / "X_morgan.npz"
Y_CACHE = DATA_PROCESSED_DIR / "y.npy"
SMILES_CACHE = DATA_PROCESSED_DIR / "smiles.npy"

MODEL_BUNDLE_PATH = MODELS_DIR / "beesafe_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "beesafe_metadata.json"
TRAIN_FPS_PATH = MODELS_DIR / "train_fps.pkl"
TRAIN_REF_PATH = MODELS_DIR / "train_reference.csv"

# ApisTox / data provenance
APISTOX_GITHUB = "https://github.com/j-adamczyk/ApisTox_dataset.git"
APISTOX_UCI_ID = 995
APISTOX_LICENSE = "CC-BY-NC-4.0"
APISTOX_CITATION = (
    "Adamczyk, Poziemski, Siedlecki (2025), ApisTox: a new benchmark dataset "
    "for the classification of small molecules toxicity on honey bees, "
    "Scientific Data. DOI 10.1038/s41597-024-04232-w. "
    "Zenodo 10.5281/zenodo.13350981."
)

# Dedup source preference (higher = preferred)
SOURCE_PREFERENCE = {"ppdb": 3, "bpdb": 2, "ecotox": 1}

# EPA acute oral LD50 thresholds for honey bees (ug/bee)
# Highly toxic: LD50 < 2; Moderately toxic: 2 <= LD50 < 11; Practically non-toxic: LD50 >= 11
# Binary toxic label: LD50 < 11 ug/bee (highly + moderately toxic)
EPA_LD50_TOXIC_UG_PER_BEE = 11.0
EPA_LD50_HIGHLY_TOXIC_UG_PER_BEE = 2.0

# Fingerprints
MORGAN_RADIUS = 2
MORGAN_FP_SIZE = 2048

# Splits
FRAC_TRAIN = 0.8
SPLIT_SEED = 0
N_EVAL_REPEATS = 5

# Modeling
RF_N_ESTIMATORS = 200
RF_RANDOM_STATE = 0
XGB_N_ESTIMATORS = 200
XGB_RANDOM_STATE = 0
XGB_LEARNING_RATE = 0.05
XGB_MAX_DEPTH = 6
OPERATING_THRESHOLD = 0.5
CALIBRATION_METHOD = "isotonic"
CALIBRATION_CV = 5

# Applicability domain
# Selected via MaxMin holdout sweep maximizing (err_out - err_in)
# with min coverage constraints (see results/ad_threshold_sweep.csv).
AD_TANIMOTO_THRESHOLD = 0.55
AD_SWEEP_THRESHOLDS = [
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
]
AD_MIN_N_IN = 30
AD_MIN_N_OUT = 30
NEAREST_ANALOGS_K = 3

# Phase 7 temporal deep-dive
TEMPORAL_CUT_YEARS = [1990, 2000, 2010, 2015]
