from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from src.config import WEIGHT_CAP

EQUIPMENT_CATEGORIES = ["Dry Van", "Flatbed", "Reefer"]

BASE_FEATURES = ["log_distance", "equipment_code"]
WEIGHT_FEATURES = ["weight_abs", "weight_is_capped", "weight_is_missing"]
GEO_FEATURES = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


@dataclass
class FeatureState:
    """Unsupervised training-fold statistics used for imputation."""

    weight_median: float
    market_index_median: float
    weight_mode: str = "abs"


def fit_feature_state(df: pd.DataFrame, weight_mode: str = "abs") -> FeatureState:
    if weight_mode == "abs":
        weight_median = float(df["weight"].abs().median())
    elif weight_mode == "neg_as_missing":
        weight_median = float(df.loc[df["weight"] >= 0, "weight"].median())
    elif weight_mode == "raw":
        weight_median = float(df["weight"].median())
    else:
        raise ValueError(f"Unsupported weight_mode: {weight_mode}")
    market_index_median = float(df["market_index"].median()) if "market_index" in df.columns else 1.0
    return FeatureState(
        weight_median=weight_median,
        market_index_median=market_index_median,
        weight_mode=weight_mode,
    )


def build_features(
    df: pd.DataFrame,
    state: FeatureState,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    """Build deterministic, leakage-free model features for a DataFrame."""
    out = pd.DataFrame(index=df.index)

    out["log_distance"] = np.log(np.clip(df["distance"].astype(float).values, 1.0, None))

    eq = pd.Categorical(df["equipment"], categories=EQUIPMENT_CATEGORIES)
    out["equipment_code"] = eq.codes.astype(int)

    w_raw = df["weight"].astype(float)
    if state.weight_mode == "abs":
        w_eff = w_raw.abs()
        out["weight_is_missing"] = w_raw.isna().astype(int)
        out["weight_is_capped"] = (w_eff == WEIGHT_CAP).fillna(False).astype(int)
        out["weight_abs"] = w_eff.fillna(state.weight_median)
    elif state.weight_mode == "neg_as_missing":
        w_eff = w_raw.where(w_raw >= 0, np.nan)
        out["weight_is_missing"] = w_raw.isna().astype(int)
        out["weight_is_neg"] = (w_raw < 0).fillna(False).astype(int)
        out["weight_is_capped"] = (w_eff == WEIGHT_CAP).fillna(False).astype(int)
        out["weight_abs"] = w_eff.fillna(state.weight_median)
    elif state.weight_mode == "raw":
        out["weight_is_missing"] = w_raw.isna().astype(int)
        out["weight_is_capped"] = (w_raw == WEIGHT_CAP).fillna(False).astype(int)
        out["weight_abs"] = w_raw.fillna(state.weight_median)
    else:
        raise ValueError(f"Unsupported weight_mode: {state.weight_mode}")

    for col in GEO_FEATURES:
        if col in df.columns:
            out[col] = df[col].astype(float)

    if "market_index" in feature_cols:
        out["market_index"] = df["market_index"].astype(float).fillna(state.market_index_median)

    if "quote_signal" in feature_cols:
        out["quote_signal"] = df["quote_signal"].astype(float).fillna(0.0)

    return out[list(feature_cols)].copy()


def build_dow_matrix(dates: pd.Series) -> np.ndarray:
    """One-hot encode day of week (0=Mon .. 6=Sun) as 7 float columns."""
    dow = pd.to_datetime(dates).dt.dayofweek.to_numpy()
    mat = np.zeros((len(dow), 7), dtype=float)
    mat[np.arange(len(dow)), dow] = 1.0
    return mat


def attach_city_coords(
    df: pd.DataFrame,
    reference_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach pickup/delivery lat/lon from a unified city coordinate lookup on reference_df."""
    city_coords: dict[str, tuple[float, float]] = {}
    for city, grp in reference_df.groupby("pickup"):
        city_coords[str(city)] = (
            float(grp["pickup_lat"].iloc[0]),
            float(grp["pickup_lon"].iloc[0]),
        )
    for city, grp in reference_df.groupby("delivery"):
        city_coords.setdefault(
            str(city),
            (float(grp["delivery_lat"].iloc[0]), float(grp["delivery_lon"].iloc[0])),
        )

    missing_cities = (set(df["pickup"].astype(str)) | set(df["delivery"].astype(str))) - set(
        city_coords
    )
    if missing_cities:
        raise KeyError(f"Cities missing from reference coordinate table: {sorted(missing_cities)}")

    out = df.copy()
    out["pickup_lat"] = out["pickup"].astype(str).map(lambda c: city_coords[c][0])
    out["pickup_lon"] = out["pickup"].astype(str).map(lambda c: city_coords[c][1])
    out["delivery_lat"] = out["delivery"].astype(str).map(lambda c: city_coords[c][0])
    out["delivery_lon"] = out["delivery"].astype(str).map(lambda c: city_coords[c][1])
    return out
