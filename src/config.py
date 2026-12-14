from __future__ import annotations

import os
from pathlib import Path

# Prevent joblib/loky from spawning wmic subprocesses on Windows to count physical cores
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EDA_DIR = REPORTS_DIR / "eda"
SCORER_DIR = ROOT_DIR / "scorer_results"

# Ensure matplotlib uses a writable config/cache directory inside the project
MPL_CACHE_DIR = ROOT_DIR / ".mplconfig"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

RANDOM_SEED = 42
WEIGHT_CAP = 47_500.0
CORRUPTION_LOG_RESID_THRESHOLD = 0.30

# Fixed XGBoost (L1 / Absolute Error robust loss) + weekday backfitting hyperparameters
XGB_PARAMS = {
    "objective": "reg:absoluteerror",
    "n_estimators": 350,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_child_weight": 60,
    "subsample": 0.8,
    "colsample_bytree": 0.9,
    "tree_method": "hist",
    "enable_categorical": True,
    "random_state": RANDOM_SEED,
    "n_jobs": 4,
}

BACKFIT_ITERATIONS = 2
