from __future__ import annotations

import src.config  # noqa: F401 - sets MPLCONFIGDIR before matplotlib import

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from src.config import EDA_DIR, FIGURES_DIR, WEIGHT_CAP
from src.data import load_december_inputs, load_train, load_validation


def _save_fig(fig: plt.Figure, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_eda() -> dict[str, object]:
    """Run full EDA on train, validation, and december inputs; save tables and figures."""
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train = load_train()
    val = load_validation()
    dec = load_december_inputs()

    # 1. Column profile across all datasets
    profile_rows = []
    for name, df in [("train_test", train), ("validation", val), ("december_chart_inputs", dec)]:
        for col in df.columns:
            profile_rows.append(
                {
                    "dataset": name,
                    "column": col,
                    "dtype": str(df[col].dtype),
                    "rows": len(df),
                    "missing_count": int(df[col].isna().sum()),
                    "missing_pct": round(float(df[col].isna().mean() * 100.0), 3),
                    "n_unique": int(df[col].nunique(dropna=True)),
                }
            )
    pd.DataFrame(profile_rows).to_csv(EDA_DIR / "column_profile.csv", index=False)

    # 2. Data quality & split audit
    train_cities = set(train["pickup"].dropna()) | set(train["delivery"].dropna())
    val_cities = set(val["pickup"].dropna()) | set(val["delivery"].dropna())
    unseen_cities = sorted(val_cities - train_cities)
    unseen_val_mask = (~val["pickup"].isin(train_cities)) | (~val["delivery"].isin(train_cities))

    # Check coordinate consistency per city
    pickup_coord_nunique = train.groupby("pickup")[["pickup_lat", "pickup_lon"]].nunique().max().to_dict()
    delivery_coord_nunique = train.groupby("delivery")[["delivery_lat", "delivery_lon"]].nunique().max().to_dict()

    quality_summary = {
        "train_rows": len(train),
        "val_rows": len(val),
        "dec_rows": len(dec),
        "train_date_min": str(train["date"].min().date()),
        "train_date_max": str(train["date"].max().date()),
        "val_date_min": str(val["date"].min().date()),
        "val_date_max": str(val["date"].max().date()),
        "train_dup_load_id": int(train["load_id"].duplicated().sum()),
        "val_dup_load_id": int(val["load_id"].duplicated().sum()),
        "train_neg_weight": int((train["weight"] < 0).sum()),
        "val_neg_weight": int((val["weight"] < 0).sum()),
        "train_capped_weight_47500": int((train["weight"].abs() == WEIGHT_CAP).sum()),
        "val_capped_weight_47500": int((val["weight"].abs() == WEIGHT_CAP).sum()),
        "train_missing_weight": int(train["weight"].isna().sum()),
        "val_missing_weight": int(val["weight"].isna().sum()),
        "train_missing_market_index": int(train["market_index"].isna().sum()),
        "val_missing_market_index": int(val["market_index"].isna().sum()),
        "train_min_distance": float(train["distance"].min()),
        "val_min_distance": float(val["distance"].min()),
        "train_unique_cities": len(train_cities),
        "val_unique_cities": len(val_cities),
        "unseen_cities_count": len(unseen_cities),
        "unseen_cities": ", ".join(unseen_cities),
        "val_rows_touching_unseen_cities": int(unseen_val_mask.sum()),
        "val_pct_touching_unseen_cities": round(float(unseen_val_mask.mean() * 100.0), 2),
        "pickup_coord_max_nunique_per_city": str(pickup_coord_nunique),
        "delivery_coord_max_nunique_per_city": str(delivery_coord_nunique),
    }
    pd.Series(quality_summary, name="value").to_csv(EDA_DIR / "quality_flags.csv")

    # 3. Target & rate-per-mile stats
    train["rate_per_mile"] = train["posted_rate"] / train["distance"]
    train["log_rpm"] = np.log(train["rate_per_mile"])
    train["month"] = train["date"].dt.to_period("M").astype(str)
    train["dow"] = train["date"].dt.dayofweek
    train["dow_name"] = train["date"].dt.day_name().str[:3]

    val["month"] = val["date"].dt.to_period("M").astype(str)

    target_stats = {
        "mean": float(train["posted_rate"].mean()),
        "median": float(train["posted_rate"].median()),
        "std": float(train["posted_rate"].std()),
        "min": float(train["posted_rate"].min()),
        "p25": float(train["posted_rate"].quantile(0.25)),
        "p75": float(train["posted_rate"].quantile(0.75)),
        "p90": float(train["posted_rate"].quantile(0.90)),
        "p95": float(train["posted_rate"].quantile(0.95)),
        "p99": float(train["posted_rate"].quantile(0.99)),
        "max": float(train["posted_rate"].max()),
        "skew": float(stats.skew(train["posted_rate"])),
        "kurtosis": float(stats.kurtosis(train["posted_rate"])),
        "rpm_mean": float(train["rate_per_mile"].mean()),
        "rpm_median": float(train["rate_per_mile"].median()),
        "log_rpm_std": float(train["log_rpm"].std()),
    }
    pd.Series(target_stats, name="value").to_csv(EDA_DIR / "target_stats.csv")

    # 4. Monthly summary & quote_signal / market_index correlations
    monthly_rows = []
    for month, grp in train.groupby("month"):
        valid_mi = grp[["market_index", "log_rpm"]].dropna()
        valid_qs = grp[["quote_signal", "log_rpm"]].dropna()
        monthly_rows.append(
            {
                "month": month,
                "rows": len(grp),
                "mean_rate": round(float(grp["posted_rate"].mean()), 2),
                "median_rate": round(float(grp["posted_rate"].median()), 2),
                "mean_rpm": round(float(grp["rate_per_mile"].mean()), 4),
                "median_rpm": round(float(grp["rate_per_mile"].median()), 4),
                "mean_market_index": round(float(grp["market_index"].mean()), 4),
                "mean_quote_signal": round(float(grp["quote_signal"].mean()), 4),
                "std_quote_signal": round(float(grp["quote_signal"].std()), 4),
                "corr_quote_signal_log_rpm": round(float(valid_qs["quote_signal"].corr(valid_qs["log_rpm"])), 4),
                "corr_quote_signal_rate": round(float(grp["quote_signal"].corr(grp["posted_rate"])), 4),
                "corr_market_index_log_rpm": round(float(valid_mi["market_index"].corr(valid_mi["log_rpm"])), 4),
            }
        )
    monthly_df = pd.DataFrame(monthly_rows)
    monthly_df.to_csv(EDA_DIR / "monthly_analysis.csv", index=False)

    # Validation monthly signal stats (unlabeled)
    val_monthly = (
        val.groupby("month")
        .agg(
            rows=("load_id", "size"),
            mean_distance=("distance", "mean"),
            mean_market_index=("market_index", "mean"),
            std_market_index=("market_index", "std"),
            mean_quote_signal=("quote_signal", "mean"),
            std_quote_signal=("quote_signal", "std"),
        )
        .round(4)
    )
    val_monthly.to_csv(EDA_DIR / "validation_monthly_features.csv")

    # 5. Equipment summary
    equip_df = (
        train.groupby("equipment")
        .agg(
            rows=("posted_rate", "size"),
            mean_rate=("posted_rate", "mean"),
            median_rate=("posted_rate", "median"),
            mean_rpm=("rate_per_mile", "mean"),
            median_rpm=("rate_per_mile", "median"),
            mean_distance=("distance", "mean"),
            mean_abs_weight=("weight", lambda s: s.abs().mean()),
        )
        .round(3)
    )
    equip_df.to_csv(EDA_DIR / "equipment_analysis.csv")

    # 6. Weekday effect on log_rpm (centered)
    dow_df = (
        train.groupby(["dow", "dow_name"])
        .agg(
            rows=("log_rpm", "size"),
            median_log_rpm=("log_rpm", "median"),
            mean_log_rpm=("log_rpm", "mean"),
        )
        .reset_index()
        .sort_values("dow")
    )
    overall_med = float(train["log_rpm"].median())
    dow_df["pct_diff_from_median"] = (np.exp(dow_df["median_log_rpm"] - overall_med) - 1.0) * 100.0
    dow_df.to_csv(EDA_DIR / "weekday_analysis.csv", index=False)

    # --- FIGURES ---
    # Figure 1: quote_signal sign flip & daily mean across train + validation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    colors = ["#0B6E4F" if c >= 0 else "#B83A2D" for c in monthly_df["corr_quote_signal_log_rpm"]]
    ax1.bar(monthly_df["month"], monthly_df["corr_quote_signal_log_rpm"], color=colors, alpha=0.88)
    ax1.axhline(0, color="#333333", linewidth=1.0)
    ax1.set_title("Monthly Correlation: quote_signal vs log(rate/mile)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Pearson r")
    ax1.tick_params(axis="x", rotation=40)
    ax1.grid(axis="y", alpha=0.3)

    daily_qs_train = train.groupby("date")["quote_signal"].mean()
    daily_qs_val = val.groupby("date")["quote_signal"].mean()
    ax2.plot(daily_qs_train.index, daily_qs_train.values, label="Train (Jan-Oct)", color="#064A56", linewidth=1.3)
    ax2.plot(daily_qs_val.index, daily_qs_val.values, label="Validation (Nov-Dec)", color="#D97706", linewidth=1.5)
    ax2.set_title("Daily Mean quote_signal Over Time", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Daily mean quote_signal")
    ax2.tick_params(axis="x", rotation=35)
    ax2.legend(frameon=False)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, "eda_quote_signal_trap.png")

    # Figure 2: market_index vs log_rpm over time
    fig, ax1 = plt.subplots(figsize=(12, 4.6))
    daily_mi_train = train.groupby("date")["market_index"].mean()
    daily_mi_val = val.groupby("date")["market_index"].mean()
    daily_rpm_train = train.groupby("date")["rate_per_mile"].median()

    ax1.plot(daily_mi_train.index, daily_mi_train.values, color="#064A56", label="Train market_index", linewidth=1.4)
    ax1.plot(daily_mi_val.index, daily_mi_val.values, color="#D97706", label="Val market_index", linewidth=1.4)
    ax1.set_ylabel("Daily Mean market_index", color="#064A56")
    ax1.tick_params(axis="x", rotation=30)
    ax1.grid(axis="y", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(daily_rpm_train.index, daily_rpm_train.values, color="#6B7280", alpha=0.55, label="Train median $/mile", linewidth=1.1)
    ax2.set_ylabel("Median Rate per Mile ($)", color="#4B5563")
    ax1.set_title("Daily market_index (Train & Validation) vs Median Rate per Mile", fontsize=12, fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    _save_fig(fig, "eda_market_index_over_time.png")

    # Figure 3: Rate per mile vs distance by equipment
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    sample = train.sample(min(8000, len(train)), random_state=42)
    for eq, col in [("Dry Van", "#064A56"), ("Flatbed", "#D97706"), ("Reefer", "#2563EB")]:
        sub = sample[sample["equipment"] == eq]
        ax1.scatter(sub["distance"], sub["rate_per_mile"], s=8, alpha=0.25, label=eq, color=col)
    ax1.set_ylim(0.5, 6.0)
    ax1.set_xlabel("Distance (miles)")
    ax1.set_ylabel("Rate per mile ($/mi)")
    ax1.set_title("Rate per Mile vs Distance (clipped to $6/mi)", fontsize=11.5, fontweight="bold")
    ax1.legend(frameon=False, markerscale=2)
    ax1.grid(alpha=0.25)

    equip_order = ["Dry Van", "Flatbed", "Reefer"]
    data_by_eq = [train.loc[train["equipment"] == eq, "rate_per_mile"].values for eq in equip_order]
    ax2.boxplot(data_by_eq, tick_labels=equip_order, showfliers=False)
    ax2.set_ylabel("Rate per mile ($/mi)")
    ax2.set_title("Rate per Mile by Equipment (outliers hidden)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_fig(fig, "eda_rate_per_mile_distance_equipment.png")

    # Figure 4: Weekday effect
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bar_colors = ["#B83A2D" if v < 0 else "#0B6E4F" for v in dow_df["pct_diff_from_median"]]
    ax.bar(dow_df["dow_name"], dow_df["pct_diff_from_median"], color=bar_colors, alpha=0.88)
    ax.axhline(0, color="#333333", linewidth=1.0)
    ax.set_ylabel("% Difference vs Overall Median $/mi")
    ax.set_title("Day-of-Week Effect on Median Rate per Mile", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, "eda_weekday_effect.png")

    return {
        "quality_summary": quality_summary,
        "target_stats": target_stats,
        "monthly_df": monthly_df,
        "equip_df": equip_df,
        "dow_df": dow_df,
    }


if __name__ == "__main__":
    res = run_eda()
    print("EDA complete.")
    for k, v in res["quality_summary"].items():
        print(f"  {k}: {v}")
