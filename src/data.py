from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import DATA_DIR, ROOT_DIR


def resolve_input_file(candidates: Iterable[str]) -> Path:
    """Resolve an input CSV from data/ or project root using candidate filenames."""
    search_dirs = [DATA_DIR, ROOT_DIR]
    for directory in search_dirs:
        for name in candidates:
            path = directory / name
            if path.is_file():
                return path
    tried = [str(d / n) for d in search_dirs for n in candidates]
    raise FileNotFoundError(f"Could not find input file. Tried: {', '.join(tried)}")


def load_train() -> pd.DataFrame:
    path = resolve_input_file(["train_test.csv", "train-test.csv"])
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def load_validation() -> pd.DataFrame:
    path = resolve_input_file(["validation.csv"])
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def load_december_inputs() -> pd.DataFrame:
    path = resolve_input_file(["december-chart-inputs.csv", "december_chart_inputs.csv"])
    # Prefer the raw/template file if data/december_chart_inputs.csv hasn't been created yet
    raw_root = ROOT_DIR / "december-chart-inputs.csv"
    if raw_root.is_file():
        path = raw_root
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def load_predictions_template() -> pd.DataFrame:
    path = resolve_input_file(
        ["validation_predictions_template.csv", "validation-predictions-template.csv"]
    )
    return pd.read_csv(path)
