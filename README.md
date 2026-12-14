# Freight Rate Prediction Assessment

Production-grade regression pipeline forecasting truckload freight rates (`posted_rate`) chronologically from January–October 2025 labeled loads (`48,000` rows) to November–December 2025 unlabeled validation loads (`12,000` rows) and fixed December 2025 daily scenarios (`31` rows).

## Setup

Tested with **Python 3.12.4** (compatible with Python 3.10+).

**Windows (PowerShell / CMD):**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Input Data Layout

Place the assessment CSV files either in `data/` or at the repository root (both underscore and hyphenated filenames are resolved automatically by `src/data.py`):
- `train_test.csv` (or `train-test.csv`)
- `validation.csv`
- `validation_predictions_template.csv` (or `validation-predictions-template.csv`)
- `december_chart_inputs.csv` (or `december-chart-inputs.csv`)

## Reproduce Everything

Run the complete pipeline from any working directory:

```bash
python run_all.py
```

- **Expected Runtime**: **~8–10 minutes** on a multi-core CPU. Most of that time is spent in `src.validate` refitting models across 5 chronological splits, 3 unseen-city holdout seeds, and feature/weight ablations. Running final training, prediction, and scoring alone (`python -m src.predict` + `score.py`) takes **under 1 minute**.
- **Reproducibility**: Results are reproducible (`RANDOM_SEED = 42`) and verified byte-for-byte (`SHA-256`) in the tested Windows / Python `3.12.4` CPU environment with `xgboost==3.3.0` (`validation_predictions.csv` and `data/december_chart_inputs.csv`). Minor floating-point differences may still occur across different operating systems, CPU/GPU architectures, or dependency builds.

Or run individual stages:

```bash
python -m src.eda
python -m src.validate
python -m src.predict
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.report
```

## Model & Validation Highlights

- **Target & Objective**: Predicts `log(posted_rate / distance)` on **100% of labeled training observations** using `XGBRegressor(objective="reg:absoluteerror")` (L1 loss, fixed hyperparameters—not tuned on holdout folds), combined with **2-iteration** `HuberRegressor` day-of-week backfitting, then multiplies back by `distance`.
- **Feature Set**: `log(distance)`, `equipment` (categorical), `abs(weight)` with `47,500`-lb cap and missing indicators (train-fold median imputed; verified against missing/raw negative-weight alternatives in `reports/metrics.csv`), and city-consistent `pickup_lat/lon` and `delivery_lat/lon` (reducing 3-seed unseen-city MAE by **8.97%**, from `$122.04` to `$111.09`).
- **Excluded Regime-Sensitive Signals**:
  - `quote_signal` flips correlation sign by month (`+0.59..+0.64` vs `-0.56..-0.61` vs `-0.01` in August). In `validation.csv` (Nov/Dec), `quote_signal`'s distribution (`mean ~2.05`, `std ~0.22`, flat/uncoupled from distance) closely resembles August's calm regime—an **inference from input features**, since Nov/Dec labels are hidden. The payoff is asymmetric: excluding `quote_signal` foregoes ~`7.8%` MAE improvement in an aligned `+` regime like Sep–Oct (`$98.01` vs `$90.34`), whereas including it in an August-like calm regime increases MAE by **`+61.1%`** (`$94.57 → $152.38`).
  - `market_index` improves two-sided Leave-August-Out (`$95.06 → $86.04`) but deteriorates on forward-chaining splits (`Sep–Oct` MAE `$98.01 → $169.76`; `Jan–Jul → Aug` `$94.57 → $113.47`) and is absent from `december_chart_inputs.csv`.
- **Primary Historical Validation Results** (*overall metrics across all evaluation rows are primary; clean-subset metrics `*` exclude rows the past-only baseline misses badly `|log(y / y_hat_train_only)| > 0.30`, so they are optimistic and strictly supplementary*):
  - **Jan–Aug → Sep–Oct (`n=9,523`)**: Overall MAE **`$98.01`** (25.9% better than `$132.25` baseline), RMSE **`$630.68`**, MAPE **`4.321%`**, Med APE **`1.508%`** | Clean MAE* `$42.00`, Clean RMSE* `$62.11`, Clean MAPE* `1.801%`.
  - **Jan–Sep → Oct (`n=4,853`)**: Overall MAE **`$99.60`**, RMSE **`$647.16`**, MAPE **`4.663%`**, Med APE **`1.458%`** | Clean MAE* `$38.98`, Clean RMSE* `$55.85`, Clean MAPE* `1.687%`.
  - **Jan–Jul → Aug (`n=4,759`)**: Overall MAE **`$94.57`**, RMSE **`$613.45`**, MAPE **`4.331%`**, Med APE **`1.623%`** | Clean MAE* `$44.54`, Clean RMSE* `$64.79`, Clean MAPE* `1.872%`.

## Project Structure

- `src/config.py` — Paths, environment safeguards, `RANDOM_SEED = 42`, and fixed `XGB_PARAMS` / `BACKFIT_ITERATIONS = 2`
- `src/data.py` — Input CSV resolution across `data/` and project root
- `src/eda.py` — Exploratory data analysis, data quality audit, and EDA figures
- `src/features.py` — Leakage-free feature engineering, negative-weight modes, and unified city coordinate lookup
- `src/model.py` — `XGBRegressor` (`reg:absoluteerror`) on `log(posted_rate / distance)` + 2-iteration `HuberRegressor` weekday backfitting
- `src/validate.py` — Strictly past-only chronological forward-chaining, unseen-city 3-seed holdouts, and feature + negative-weight ablations
- `src/predict.py` — Final fit on all labeled data, outputting `validation_predictions.csv` and `data/december_chart_inputs.csv`
- `src/report.py` — Generates `reports/Freight_Rate_Report.docx` and `reports/Freight_Rate_Report.pdf` from `reports/metrics.csv`
- `score.py` — Official prediction validator and December chart generator
- `run_all.py` — Working-directory-independent end-to-end runner
