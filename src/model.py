from __future__ import annotations

import src.config  # noqa: F401 - sets LOKY_MAX_CPU_COUNT and MPLCONFIGDIR

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from xgboost import XGBRegressor

from src.config import BACKFIT_ITERATIONS, XGB_PARAMS
from src.features import (
    BASE_FEATURES,
    GEO_FEATURES,
    WEIGHT_FEATURES,
    FeatureState,
    build_dow_matrix,
    build_features,
    fit_feature_state,
)

DEFAULT_FEATURE_COLS = BASE_FEATURES + WEIGHT_FEATURES + GEO_FEATURES


class FreightRateModel:
    """XGBoost (L1 / reg:absoluteerror) on log(rate/mile) with additive weekday backfitting."""

    def __init__(
        self,
        feature_cols: Sequence[str] = DEFAULT_FEATURE_COLS,
        use_weekday: bool = True,
        xgb_params: dict | None = None,
        backfit_iterations: int = BACKFIT_ITERATIONS,
        weight_mode: str = "abs",
    ) -> None:
        cols = list(feature_cols)
        if weight_mode == "neg_as_missing" and "weight_is_neg" not in cols:
            # Place weight_is_neg right after weight_is_missing for clean ordering
            idx = cols.index("weight_is_missing") + 1 if "weight_is_missing" in cols else len(cols)
            cols.insert(idx, "weight_is_neg")
        self.feature_cols = cols
        self.use_weekday = use_weekday
        self.xgb_params = dict(XGB_PARAMS if xgb_params is None else xgb_params)
        self.backfit_iterations = backfit_iterations
        self.weight_mode = weight_mode
        self.state: FeatureState | None = None
        self.gbm: XGBRegressor | None = None
        self.dow_effects: dict[int, float] = {d: 0.0 for d in range(7)}

    def _prepare_X(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.state is not None
        X = build_features(df, self.state, self.feature_cols)
        if "equipment_code" in X.columns:
            X["equipment_code"] = X["equipment_code"].astype("category")
        return X

    def fit(self, df: pd.DataFrame) -> "FreightRateModel":
        self.state = fit_feature_state(df, weight_mode=self.weight_mode)
        X = self._prepare_X(df)
        y = np.log(df["posted_rate"].astype(float).values / df["distance"].astype(float).values)

        dow_vec = np.zeros(len(df), dtype=float)
        if self.use_weekday:
            X_dow = build_dow_matrix(df["date"])
            dow_idx = pd.to_datetime(df["date"]).dt.dayofweek.to_numpy()
            for _ in range(self.backfit_iterations):
                gbm = XGBRegressor(**self.xgb_params)
                gbm.fit(X, y - dow_vec)
                resid = y - gbm.predict(X)
                huber = HuberRegressor(max_iter=500, fit_intercept=True)
                huber.fit(X_dow, resid)
                raw_effects = huber.predict(np.eye(7))
                centered = raw_effects - np.mean(raw_effects)
                self.dow_effects = {d: float(centered[d]) for d in range(7)}
                dow_vec = np.array([self.dow_effects[d] for d in dow_idx], dtype=float)

        self.gbm = XGBRegressor(**self.xgb_params)
        self.gbm.fit(X, y - dow_vec)
        return self

    def predict_log_rpm(self, df: pd.DataFrame) -> np.ndarray:
        if self.gbm is None or self.state is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        X = self._prepare_X(df)
        pred = self.gbm.predict(X)
        if self.use_weekday:
            dow_idx = pd.to_datetime(df["date"]).dt.dayofweek.to_numpy()
            pred = pred + np.array([self.dow_effects[d] for d in dow_idx], dtype=float)
        return pred

    def predict_rate(self, df: pd.DataFrame) -> np.ndarray:
        log_rpm = self.predict_log_rpm(df)
        rates = np.exp(log_rpm) * df["distance"].astype(float).values
        return np.clip(rates, 50.0, 50_000.0)
