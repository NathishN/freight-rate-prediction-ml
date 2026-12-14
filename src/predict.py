from __future__ import annotations

import src.config  # noqa: F401

import numpy as np
import pandas as pd

from src.config import DATA_DIR, ROOT_DIR
from src.data import (
    load_december_inputs,
    load_predictions_template,
    load_train,
    load_validation,
)
from src.features import attach_city_coords
from src.model import FreightRateModel


def run_predict() -> dict[str, object]:
    train_df = load_train()
    val_df = load_validation()
    dec_df = load_december_inputs()
    template_df = load_predictions_template()

    model = FreightRateModel()
    model.fit(train_df)

    # 1. Validation predictions
    val_preds = np.round(model.predict_rate(val_df), 2)
    pred_map = dict(zip(val_df["load_id"], val_preds))

    out_val = template_df[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].map(pred_map)
    val_out_path = ROOT_DIR / "validation_predictions.csv"
    out_val.to_csv(val_out_path, index=False)

    # 2. December fixed-input predictions
    dec_with_coords = attach_city_coords(dec_df, train_df)
    dec_preds = np.round(model.predict_rate(dec_with_coords), 2)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_dec = dec_df[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    out_dec["date"] = pd.to_datetime(out_dec["date"]).dt.strftime("%Y-%m-%d")
    out_dec["predicted_rate"] = dec_preds
    dec_out_path = DATA_DIR / "december_chart_inputs.csv"
    out_dec.to_csv(dec_out_path, index=False)

    # 3. Distribution sanity check
    val_check = val_df[["equipment", "distance"]].copy()
    val_check["pred_rate"] = val_preds
    val_check["pred_rpm"] = val_check["pred_rate"] / val_check["distance"]
    train_check = train_df[["equipment", "distance", "posted_rate"]].copy()
    train_check["rpm"] = train_check["posted_rate"] / train_check["distance"]

    sanity = {
        "val_pred_path": str(val_out_path),
        "dec_pred_path": str(dec_out_path),
        "val_rows": len(out_val),
        "val_mean_rpm": round(float(val_check["pred_rpm"].mean()), 4),
        "train_mean_rpm": round(float(train_check["rpm"].mean()), 4),
        "val_min_pred": float(out_val["predicted_rate"].min()),
        "val_max_pred": float(out_val["predicted_rate"].max()),
        "dec_min_pred": float(out_dec["predicted_rate"].min()),
        "dec_max_pred": float(out_dec["predicted_rate"].max()),
        "dow_effects_pct": {
            k: round((float(np.exp(v)) - 1.0) * 100.0, 3) for k, v in model.dow_effects.items()
        },
    }
    return sanity


if __name__ == "__main__":
    info = run_predict()
    print("Prediction complete:")
    for k, v in info.items():
        print(f"  {k}: {v}")
