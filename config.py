"""Project settings kept in one place."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DIR = ROOT_DIR / "features"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
LOGS_DIR = RESULTS_DIR / "logs"
MODEL_CACHE_DIR = ROOT_DIR / ".model_cache"

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Keep all Hugging Face assets in the project. Explicit assignment prevents an
# inherited global cache path from breaking an offline classroom demo.
os.environ["TRANSFORMERS_CACHE"] = str(MODEL_CACHE_DIR)
os.environ["HF_HOME"] = str(MODEL_CACHE_DIR)

SEED = 42
BATCH_SIZE = 8
MAX_TEXT_LENGTH = 64
NUM_WORKERS = 0
NUM_CLASSES = 3
CLASS_NAMES = ["Positive", "Neutral", "Negative"]

INDIC_BERT_MODEL = "ai4bharat/indic-bert"
XLMR_MODEL = "xlm-roberta-base"
IMAGE_MODEL = "resnet18"

USE_FINE_TUNING = False
NUM_SEEDS = [0, 1, 2]
SPLIT_RATIOS = (0.70, 0.15, 0.15)
