from __future__ import annotations

from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR, REPORTS_DIR, ROOT_DIR, SCORER_DIR
from src.eda import run_eda
from src.predict import run_predict
from src.report import run_report
from src.validate import run_validation


def main() -> None:
    print("Step 1/5: Running EDA...")
    run_eda()

    print("Step 2/5: Running chronological, unseen-city, and ablation validation...")
    metrics = run_validation()
    print(f"Saved {len(metrics)} validation rows to {REPORTS_DIR / 'metrics.csv'}")

    print("Step 3/5: Fitting final model and generating predictions...")
    sanity = run_predict()
    print(
        f"Validation mean $/mi={sanity['val_mean_rpm']} vs Train mean $/mi={sanity['train_mean_rpm']}"
    )

    print("Step 4/5: Running score.py...")
    cmd = [
        sys.executable,
        str(ROOT_DIR / "score.py"),
        "--predictions",
        str(ROOT_DIR / "validation_predictions.csv"),
        "--december-predictions",
        str(DATA_DIR / "december_chart_inputs.csv"),
        "--output-dir",
        str(SCORER_DIR),
    ]
    subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)

    print("Step 5/5: Generating DOCX and PDF reports...")
    run_report()
    print("Pipeline complete.")


if __name__ == "__main__":
    main()
