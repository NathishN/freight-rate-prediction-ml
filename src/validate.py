from __future__ import annotations

import src.config  # noqa: F401

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    CORRUPTION_LOG_RESID_THRESHOLD,
    FIGURES_DIR,
    REPORTS_DIR,
)
from src.data import load_train
from src.features import BASE_FEATURES, WEIGHT_FEATURES
from src.model import DEFAULT_FEATURE_COLS, FreightRateModel


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, is_corrupted: np.ndarray
) -> dict[str, float]:
    abs_err = np.abs(y_true - y_pred)
    ape = abs_err / y_true * 100.0
    sq_err = (y_true - y_pred) ** 2

    clean = ~is_corrupted
    return {
        "n_rows": int(len(y_true)),
        "n_corrupted": int(is_corrupted.sum()),
        "mae_all": round(float(np.mean(abs_err)), 2),
        "mape_all": round(float(np.mean(ape)), 3),
        "med_ape_all": round(float(np.median(ape)), 3),
        "rmse_all": round(float(np.sqrt(np.mean(sq_err))), 2),
        "mae_clean": round(float(np.mean(abs_err[clean])), 2) if clean.any() else np.nan,
        "mape_clean": round(float(np.mean(ape[clean])), 3) if clean.any() else np.nan,
        "med_ape_clean": round(float(np.median(ape[clean])), 3) if clean.any() else np.nan,
        "rmse_clean": round(float(np.sqrt(np.mean(sq_err[clean]))), 2) if clean.any() else np.nan,
        "corrupted_mae_share_pct": round(
            float(abs_err[is_corrupted].sum() / max(abs_err.sum(), 1e-9) * 100.0), 2
        ),
    }


def detect_test_corrupted_train_only(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> np.ndarray:
    """Flag extreme target anomalies on test_df using a detector fitted strictly on train_df.

    For chronological forward-chaining splits, train_df contains strictly past observations,
    guaranteeing zero future or holdout label information enters the clean-subset mask.
    """
    detector = FreightRateModel(feature_cols=DEFAULT_FEATURE_COLS, use_weekday=False)
    detector.fit(train_df)
    train_only_pred = detector.predict_rate(test_df)
    log_resid = np.abs(np.log(test_df["posted_rate"].astype(float).values / train_only_pred))
    return log_resid > CORRUPTION_LOG_RESID_THRESHOLD


def _eval_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    is_corrupted_test: np.ndarray,
    split_name: str,
    variant_name: str,
    feature_cols: list[str],
    use_weekday: bool,
    weight_mode: str = "abs",
) -> tuple[dict[str, object], np.ndarray]:
    model = FreightRateModel(
        feature_cols=feature_cols,
        use_weekday=use_weekday,
        weight_mode=weight_mode,
    )
    model.fit(train_df)
    preds = model.predict_rate(test_df)
    metrics = compute_metrics(test_df["posted_rate"].values, preds, is_corrupted_test)
    return {"split": split_name, "variant": variant_name, **metrics}, preds


def run_validation() -> pd.DataFrame:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_train()

    # Chronological splits (strictly past-only forward-chaining + Leave-Aug-Out comparison)
    splits = [
        ("fc_jan_aug_to_sep_oct", df["date"] < "2025-09-01", df["date"] >= "2025-09-01"),
        ("fc_jan_sep_to_oct", df["date"] < "2025-10-01", df["date"] >= "2025-10-01"),
        (
            "fc_jan_jul_to_aug",
            df["date"] < "2025-08-01",
            (df["date"] >= "2025-08-01") & (df["date"] < "2025-09-01"),
        ),
        (
            "fc_jan_jun_to_jul",
            df["date"] < "2025-07-01",
            (df["date"] >= "2025-07-01") & (df["date"] < "2025-08-01"),
        ),
        (
            "leave_aug_out",
            ~((df["date"] >= "2025-08-01") & (df["date"] < "2025-09-01")),
            (df["date"] >= "2025-08-01") & (df["date"] < "2025-09-01"),
        ),
    ]

    variants = [
        ("baseline_dist_eq", BASE_FEATURES, False),
        ("plus_weight", BASE_FEATURES + WEIGHT_FEATURES, False),
        ("plus_geo", DEFAULT_FEATURE_COLS, False),
        ("final_plus_weekday", DEFAULT_FEATURE_COLS, True),
        ("plus_market_index", DEFAULT_FEATURE_COLS + ["market_index"], True),
        ("plus_quote_signal", DEFAULT_FEATURE_COLS + ["quote_signal"], True),
        ("plus_both_signals", DEFAULT_FEATURE_COLS + ["market_index", "quote_signal"], True),
    ]

    rows: list[dict[str, object]] = []
    for split_name, tr_mask, te_mask in splits:
        tr_df = df.loc[tr_mask]
        te_df = df.loc[te_mask]
        print(f"  [{split_name}] fitting train-only clean-subset mask...", flush=True)
        corr_te = detect_test_corrupted_train_only(tr_df, te_df)
        sep_oct_final_preds: np.ndarray | None = None

        for variant_name, feat_cols, use_wd in variants:
            if split_name == "fc_jan_jun_to_jul" and variant_name != "final_plus_weekday":
                continue
            print(f"  [{split_name}] {variant_name}", flush=True)
            row_dict, preds = _eval_split(
                tr_df, te_df, corr_te, split_name, variant_name, feat_cols, use_wd
            )
            rows.append(row_dict)
            if split_name == "fc_jan_aug_to_sep_oct" and variant_name == "final_plus_weekday":
                sep_oct_final_preds = preds

        # Reproducible negative-weight cleaning ablation on primary Sep-Oct forward-chaining split
        if split_name == "fc_jan_aug_to_sep_oct":
            assert sep_oct_final_preds is not None
            neg_te_mask = (te_df["weight"] < 0).values
            y_neg = te_df["posted_rate"].values[neg_te_mask]
            corr_neg = corr_te[neg_te_mask]

            # Record abs(weight) performance on the negative-weight subset (n=59)
            rows.append(
                {
                    "split": "fc_jan_aug_to_sep_oct_neg_weight_subset",
                    "variant": "weight_abs_final",
                    **compute_metrics(y_neg, sep_oct_final_preds[neg_te_mask], corr_neg),
                }
            )
            for w_variant, w_mode in [
                ("weight_neg_as_missing", "neg_as_missing"),
                ("weight_raw_negative", "raw"),
            ]:
                print(f"  [{split_name}] {w_variant} (weight cleaning check)", flush=True)
                w_row_all, w_preds = _eval_split(
                    tr_df,
                    te_df,
                    corr_te,
                    split_name,
                    w_variant,
                    DEFAULT_FEATURE_COLS,
                    True,
                    weight_mode=w_mode,
                )
                rows.append(w_row_all)
                rows.append(
                    {
                        "split": "fc_jan_aug_to_sep_oct_neg_weight_subset",
                        "variant": w_variant,
                        **compute_metrics(y_neg, w_preds[neg_te_mask], corr_neg),
                    }
                )

    # Unseen-city holdout (3 seeds x 8 cities, strictly train-cities-only corruption mask)
    all_cities = sorted(set(df["pickup"].dropna()) | set(df["delivery"].dropna()))
    for seed in [42, 43, 44]:
        rng = np.random.default_rng(seed)
        held_out = set(rng.choice(all_cities, size=8, replace=False))
        te_mask = df["pickup"].isin(held_out) | df["delivery"].isin(held_out)
        tr_mask = ~te_mask
        tr_df = df.loc[tr_mask]
        te_df = df.loc[te_mask]
        print(f"  [unseen_city_seed_{seed}] fitting train-only clean-subset mask...", flush=True)
        corr_te = detect_test_corrupted_train_only(tr_df, te_df)
        for variant_name, feat_cols, use_wd in [
            ("unseen_city_without_geo", BASE_FEATURES + WEIGHT_FEATURES, True),
            ("unseen_city_with_geo", DEFAULT_FEATURE_COLS, True),
        ]:
            print(f"  [unseen_city_seed_{seed}] {variant_name}", flush=True)
            row_dict, _ = _eval_split(
                tr_df,
                te_df,
                corr_te,
                f"unseen_city_seed_{seed}",
                variant_name,
                feat_cols,
                use_wd,
            )
            rows.append(row_dict)

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(REPORTS_DIR / "metrics.csv", index=False)

    _plot_split_diagram()
    _plot_ablation_chart(metrics_df)
    return metrics_df


def _plot_split_diagram() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.0))
    bars = [
        ("FC: Jan-Aug -> Sep-Oct", [(1, 8, "#064A56", "Train"), (9, 2, "#D97706", "Test")]),
        ("FC: Jan-Sep -> Oct", [(1, 9, "#064A56", "Train"), (10, 1, "#D97706", "Test")]),
        ("FC: Jan-Jul -> Aug (Causal Proxy)", [(1, 7, "#064A56", "Train"), (8, 1, "#2563EB", "Test (Aug)")]),
        ("FC: Jan-Jun -> Jul", [(1, 6, "#064A56", "Train"), (7, 1, "#D97706", "Test")]),
        (
            "Final Submission Split",
            [(1, 10, "#064A56", "Train (Labeled)"), (11, 2, "#0B6E4F", "Validation (Unlabeled)")],
        ),
    ]
    for idx, (label, segs) in enumerate(bars):
        y = len(bars) - idx - 1
        for start, width, color, tag in segs:
            ax.barh(y, width, left=start, height=0.55, color=color, alpha=0.9, edgecolor="white")
            ax.text(
                start + width / 2,
                y,
                tag,
                ha="center",
                va="center",
                color="white",
                fontsize=8.5,
                fontweight="bold",
            )
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels([b[0] for b in reversed(bars)])
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    )
    ax.set_xlim(1, 13)
    ax.set_title(
        "Strictly Past-Only Chronological Validation & Submission Split Design (2025)",
        fontsize=12,
        fontweight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "val_split_diagram.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_ablation_chart(metrics_df: pd.DataFrame) -> None:
    order = [
        "baseline_dist_eq",
        "plus_weight",
        "plus_geo",
        "final_plus_weekday",
        "plus_market_index",
        "plus_quote_signal",
        "plus_both_signals",
    ]
    sub = metrics_df[
        metrics_df["split"].isin(["fc_jan_aug_to_sep_oct", "fc_jan_jul_to_aug"])
        & metrics_df["variant"].isin(order)
    ].copy()
    pivot = sub.pivot(index="variant", columns="split", values="mape_all").reindex(order)

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(pivot))
    w = 0.36
    ax.bar(
        x - w / 2,
        pivot["fc_jan_aug_to_sep_oct"],
        width=w,
        label="Forward-Chain: Jan-Aug -> Sep-Oct",
        color="#064A56",
    )
    ax.bar(
        x + w / 2,
        pivot["fc_jan_jul_to_aug"],
        width=w,
        label="Forward-Chain: Jan-Jul -> Aug (Calm Regime)",
        color="#D97706",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=25, ha="right")
    ax.set_ylabel("Overall MAPE (%) - All Rows")
    ax.set_title(
        "Past-Only Feature Ablation: Why market_index & quote_signal Were Excluded",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "val_ablation_mape.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    df_metrics = run_validation()
    print(df_metrics.to_string(index=False))
