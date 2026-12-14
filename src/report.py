from __future__ import annotations

import src.config  # noqa: F401

from pathlib import Path
import pandas as pd
from docx import Document
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import BACKFIT_ITERATIONS, EDA_DIR, FIGURES_DIR, REPORTS_DIR, SCORER_DIR, XGB_PARAMS

MAIN_ABLATION_VARIANTS = [
    "baseline_dist_eq",
    "plus_weight",
    "plus_geo",
    "final_plus_weekday",
    "plus_market_index",
    "plus_quote_signal",
    "plus_both_signals",
]


def _load_report_data() -> dict[str, object]:
    metrics = pd.read_csv(REPORTS_DIR / "metrics.csv")
    quality = pd.read_csv(EDA_DIR / "quality_flags.csv", index_col=0)["value"].to_dict()
    monthly = pd.read_csv(EDA_DIR / "monthly_analysis.csv")
    val_monthly = pd.read_csv(EDA_DIR / "validation_monthly_features.csv")
    equip = pd.read_csv(EDA_DIR / "equipment_analysis.csv")
    weekday = pd.read_csv(EDA_DIR / "weekday_analysis.csv")
    target_stats = pd.read_csv(EDA_DIR / "target_stats.csv", index_col=0)["value"].to_dict()
    return {
        "metrics": metrics,
        "quality": quality,
        "monthly": monthly,
        "val_monthly": val_monthly,
        "equip": equip,
        "weekday": weekday,
        "target_stats": target_stats,
    }


def _build_sections(data: dict[str, object]) -> dict[str, object]:
    metrics: pd.DataFrame = data["metrics"]  # type: ignore[assignment]
    q: dict = data["quality"]  # type: ignore[assignment]
    monthly: pd.DataFrame = data["monthly"]  # type: ignore[assignment]
    val_monthly: pd.DataFrame = data["val_monthly"]  # type: ignore[assignment]
    equip: pd.DataFrame = data["equip"]  # type: ignore[assignment]
    ts: dict = data["target_stats"]  # type: ignore[assignment]

    def get_row(split_name: str, variant_name: str = "final_plus_weekday") -> pd.Series:
        return metrics[
            (metrics["split"] == split_name) & (metrics["variant"] == variant_name)
        ].iloc[0]

    fc_sep_oct = get_row("fc_jan_aug_to_sep_oct")
    fc_oct = get_row("fc_jan_sep_to_oct")
    fc_aug = get_row("fc_jan_jul_to_aug")
    fc_jul = get_row("fc_jan_jun_to_jul")
    leave_aug = get_row("leave_aug_out")

    fc_sep_oct_qs = get_row("fc_jan_aug_to_sep_oct", "plus_quote_signal")
    fc_aug_qs = get_row("fc_jan_jul_to_aug", "plus_quote_signal")
    leave_aug_qs = get_row("leave_aug_out", "plus_quote_signal")

    fc_sep_oct_mi = get_row("fc_jan_aug_to_sep_oct", "plus_market_index")
    fc_oct_mi = get_row("fc_jan_sep_to_oct", "plus_market_index")
    fc_aug_mi = get_row("fc_jan_jul_to_aug", "plus_market_index")
    leave_aug_mi = get_row("leave_aug_out", "plus_market_index")

    fc_sep_oct_base = get_row("fc_jan_aug_to_sep_oct", "baseline_dist_eq")

    # Reproducible negative-weight cleaning rows from metrics.csv
    w_abs_neg = get_row("fc_jan_aug_to_sep_oct_neg_weight_subset", "weight_abs_final")
    w_mis_neg = get_row("fc_jan_aug_to_sep_oct_neg_weight_subset", "weight_neg_as_missing")
    w_raw_neg = get_row("fc_jan_aug_to_sep_oct_neg_weight_subset", "weight_raw_negative")
    neg_mis_delta = float(w_mis_neg["mae_all"] - w_abs_neg["mae_all"])
    neg_raw_delta = float(w_raw_neg["mae_all"] - w_abs_neg["mae_all"])

    # Dynamic quote_signal asymmetric risk percentages & Nov/Dec vs Aug distribution stats
    qs_upside_pct = float(
        (fc_sep_oct["mae_all"] - fc_sep_oct_qs["mae_all"]) / fc_sep_oct["mae_all"] * 100.0
    )
    qs_downside_pct = float(
        (fc_aug_qs["mae_all"] - fc_aug["mae_all"]) / fc_aug["mae_all"] * 100.0
    )
    aug_stats = monthly[monthly["month"] == "2025-08"].iloc[0]
    nov_stats = val_monthly[val_monthly["month"] == "2025-11"].iloc[0]
    dec_stats = val_monthly[val_monthly["month"] == "2025-12"].iloc[0]

    unseen_with = metrics[metrics["variant"] == "unseen_city_with_geo"].reset_index(drop=True)
    unseen_without = metrics[metrics["variant"] == "unseen_city_without_geo"].reset_index(drop=True)

    geo_rows: list[list[str]] = []
    for seed in [42, 43, 44]:
        sname = f"unseen_city_seed_{seed}"
        rw_no = metrics[
            (metrics["split"] == sname) & (metrics["variant"] == "unseen_city_without_geo")
        ].iloc[0]
        rw_yes = metrics[
            (metrics["split"] == sname) & (metrics["variant"] == "unseen_city_with_geo")
        ].iloc[0]
        imp_pct = (rw_no["mae_all"] - rw_yes["mae_all"]) / rw_no["mae_all"] * 100.0
        geo_rows.append(
            [
                f"Seed {seed} (n={int(rw_yes['n_rows']):,})",
                f"${rw_no['mae_all']:.2f}",
                f"${rw_yes['mae_all']:.2f} (-{imp_pct:.1f}%)",
                f"${rw_no['rmse_all']:.2f} -> ${rw_yes['rmse_all']:.2f}",
                f"{rw_no['mape_all']:.2f}% -> {rw_yes['mape_all']:.2f}%",
                f"{rw_no['med_ape_all']:.2f}% -> {rw_yes['med_ape_all']:.2f}%",
            ]
        )

    mean_no_mae = float(unseen_without["mae_all"].mean())
    mean_yes_mae = float(unseen_with["mae_all"].mean())
    mean_imp_pct = (mean_no_mae - mean_yes_mae) / mean_no_mae * 100.0
    geo_rows.append(
        [
            "3-Seed Mean",
            f"${mean_no_mae:.2f}",
            f"${mean_yes_mae:.2f} (-{mean_imp_pct:.2f}%)",
            f"${unseen_without['rmse_all'].mean():.2f} -> ${unseen_with['rmse_all'].mean():.2f}",
            f"{unseen_without['mape_all'].mean():.2f}% -> {unseen_with['mape_all'].mean():.2f}%",
            f"{unseen_without['med_ape_all'].mean():.2f}% -> {unseen_with['med_ape_all'].mean():.2f}%",
        ]
    )

    ablation = (
        metrics[
            (metrics["split"] == "fc_jan_aug_to_sep_oct")
            & (metrics["variant"].isin(MAIN_ABLATION_VARIANTS))
        ][
            [
                "variant",
                "mae_all",
                "rmse_all",
                "mape_all",
                "med_ape_all",
                "mape_clean",
                "med_ape_clean",
            ]
        ]
        .set_index("variant")
        .reindex(MAIN_ABLATION_VARIANTS)
        .reset_index()
    )

    regime_signal_rows = [
        [
            "FC: Jan-Aug -> Sep-Oct",
            f"${fc_sep_oct['mae_all']:.2f} ({fc_sep_oct['mape_all']:.2f}%)",
            f"${fc_sep_oct_qs['mae_all']:.2f} ({fc_sep_oct_qs['mape_all']:.2f}%)",
            f"${fc_sep_oct_mi['mae_all']:.2f} ({fc_sep_oct_mi['mape_all']:.2f}%)",
        ],
        [
            "FC: Jan-Sep -> Oct",
            f"${fc_oct['mae_all']:.2f} ({fc_oct['mape_all']:.2f}%)",
            f"${get_row('fc_jan_sep_to_oct', 'plus_quote_signal')['mae_all']:.2f} ({get_row('fc_jan_sep_to_oct', 'plus_quote_signal')['mape_all']:.2f}%)",
            f"${fc_oct_mi['mae_all']:.2f} ({fc_oct_mi['mape_all']:.2f}%)",
        ],
        [
            "FC: Jan-Jul -> Aug (Causal)",
            f"${fc_aug['mae_all']:.2f} ({fc_aug['mape_all']:.2f}%)",
            f"${fc_aug_qs['mae_all']:.2f} ({fc_aug_qs['mape_all']:.2f}%)",
            f"${fc_aug_mi['mae_all']:.2f} ({fc_aug_mi['mape_all']:.2f}%)",
        ],
        [
            "Leave-Aug-Out (Two-Sided)",
            f"${leave_aug['mae_all']:.2f} ({leave_aug['mape_all']:.2f}%)",
            f"${leave_aug_qs['mae_all']:.2f} ({leave_aug_qs['mape_all']:.2f}%)",
            f"${leave_aug_mi['mae_all']:.2f} ({leave_aug_mi['mape_all']:.2f}%)",
        ],
    ]

    results_rows = []
    for label, row in [
        ("FC: Jan-Aug -> Sep-Oct", fc_sep_oct),
        ("FC: Jan-Sep -> Oct", fc_oct),
        ("FC: Jan-Jul -> Aug (Causal)", fc_aug),
        ("FC: Jan-Jun -> Jul", fc_jul),
        ("Leave-Aug-Out (Comparison)", leave_aug),
    ]:
        results_rows.append(
            [
                label,
                f"{int(row['n_rows']):,}",
                f"${row['mae_all']:.2f}",
                f"${row['rmse_all']:.2f}",
                f"{row['mape_all']:.2f}%",
                f"{row['med_ape_all']:.2f}%",
                f"${row['mae_clean']:.2f}",
                f"${row['rmse_clean']:.2f}",
                f"{row['mape_clean']:.2f}%",
            ]
        )

    dq_rows = [
        [
            "Negative weights",
            f"{q['train_neg_weight']} train / {q['val_neg_weight']} val",
            f"Verified via metrics.csv (n={int(w_abs_neg['n_rows'])} Sep-Oct loads): abs(weight) MAE ${w_abs_neg['mae_all']:.2f} vs ${w_mis_neg['mae_all']:.2f} (missing) and ${w_raw_neg['mae_all']:.2f} (raw).",
        ],
        [
            "Weight cap at 47,500 lb",
            f"{q['train_capped_weight_47500']} train / {q['val_capped_weight_47500']} val",
            "Added binary weight_is_capped indicator.",
        ],
        [
            "Missing weights",
            f"{q['train_missing_weight']} train / {q['val_missing_weight']} val",
            "Added weight_is_missing flag + train-fold median imputation.",
        ],
        [
            "Missing market_index",
            f"{q['train_missing_market_index']} train / {q['val_missing_market_index']} val",
            "Excluded due to regime-dependent instability on forward-chaining splits.",
        ],
        [
            "Unseen validation cities",
            f"{q['unseen_cities_count']} cities ({q['val_pct_touching_unseen_cities']}% of val rows)",
            "Excluded city-ID encodings; used city-consistent pickup/delivery lat/lon.",
        ],
        [
            "Suspicious extreme targets",
            "~1.41% of rows (|log resid| > 0.30)",
            "Retained all rows to avoid selection bias; used L1 loss (reg:absoluteerror) to limit fit distortion.",
        ],
    ]

    return {
        "q": q,
        "ts": ts,
        "equip": equip,
        "fc_sep_oct": fc_sep_oct,
        "fc_oct": fc_oct,
        "fc_aug": fc_aug,
        "leave_aug": leave_aug,
        "fc_sep_oct_qs": fc_sep_oct_qs,
        "fc_aug_qs": fc_aug_qs,
        "leave_aug_qs": leave_aug_qs,
        "fc_sep_oct_mi": fc_sep_oct_mi,
        "fc_aug_mi": fc_aug_mi,
        "leave_aug_mi": leave_aug_mi,
        "fc_sep_oct_base": fc_sep_oct_base,
        "w_abs_neg": w_abs_neg,
        "w_mis_neg": w_mis_neg,
        "w_raw_neg": w_raw_neg,
        "neg_mis_delta": neg_mis_delta,
        "neg_raw_delta": neg_raw_delta,
        "qs_upside_pct": qs_upside_pct,
        "qs_downside_pct": qs_downside_pct,
        "aug_stats": aug_stats,
        "nov_stats": nov_stats,
        "dec_stats": dec_stats,
        "unseen_with_mae": mean_yes_mae,
        "unseen_without_mae": mean_no_mae,
        "unseen_imp_pct": mean_imp_pct,
        "geo_rows": geo_rows,
        "regime_signal_rows": regime_signal_rows,
        "ablation": ablation,
        "results_rows": results_rows,
        "dq_rows": dq_rows,
    }


def _prevent_docx_table_split(tbl) -> None:
    """Keep Word table rows intact and keep consecutive rows together to avoid 1-row orphans."""
    n_rows = len(tbl.rows)
    for idx, row in enumerate(tbl.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        if idx < n_rows - 1:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True


def generate_docx(sec: dict[str, object], out_path: Path) -> None:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.0)

    title = doc.add_heading("Freight Rate Prediction Assessment Report", level=0)
    title.runs[0].font.color.rgb = RGBColor(0x06, 0x4A, 0x56)
    doc.add_paragraph(
        "Spotter Machine Learning Engineer Assessment | Chronological & Generalization-First Pipeline"
    )

    def h(text: str) -> None:
        heading = doc.add_heading(text, level=1)
        heading.runs[0].font.color.rgb = RGBColor(0x06, 0x4A, 0x56)
        heading.paragraph_format.keep_with_next = True

    def add_table(headers: list[str], rows: list[list[str]]) -> None:
        tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl.style = "Light Grid Accent 1"
        for j, col in enumerate(headers):
            tbl.rows[0].cells[j].text = col
        for i, row in enumerate(rows, start=1):
            for j, val in enumerate(row):
                tbl.rows[i].cells[j].text = str(val)
        _prevent_docx_table_split(tbl)
        doc.add_paragraph()

    def add_img(path: Path, width_in: float = 6.0) -> None:
        if path.is_file():
            doc.add_picture(str(path), width=Inches(width_in))

    q = sec["q"]
    ts = sec["ts"]
    fc_sep_oct = sec["fc_sep_oct"]
    fc_aug = sec["fc_aug"]
    fc_sep_oct_qs = sec["fc_sep_oct_qs"]
    fc_aug_qs = sec["fc_aug_qs"]
    leave_aug_qs = sec["leave_aug_qs"]
    fc_sep_oct_mi = sec["fc_sep_oct_mi"]
    fc_aug_mi = sec["fc_aug_mi"]
    leave_aug_mi = sec["leave_aug_mi"]
    leave_aug = sec["leave_aug"]
    fc_sep_oct_base = sec["fc_sep_oct_base"]
    w_abs_neg = sec["w_abs_neg"]
    aug_stats = sec["aug_stats"]
    nov_stats = sec["nov_stats"]
    dec_stats = sec["dec_stats"]
    base_imp = (fc_sep_oct_base["mae_all"] - fc_sep_oct["mae_all"]) / fc_sep_oct_base["mae_all"] * 100.0

    h("1. Approach Summary")
    doc.add_paragraph(
        f"We built a forward-generalizing freight rate prediction pipeline trained on {int(q['train_rows']):,} "
        f"labeled loads ({q['train_date_min']} to {q['train_date_max']}) to forecast {int(q['val_rows']):,} "
        f"unlabeled future loads ({q['val_date_min']} to {q['val_date_max']}). Because the validation set lies "
        "strictly in the future and introduces 8 unseen cities (12.06% of rows), we avoided random k-fold splits "
        "and city-ID encodings. Our final model trains on 100% of labeled observations to predict "
        "log(posted_rate / distance) using XGBoost with L1 loss (objective='reg:absoluteerror'), combined with "
        f"an additive {BACKFIT_ITERATIONS}-iteration HuberRegressor day-of-week backfitting correction, and "
        f"reconstructs total rate by multiplying by distance. On primary Sep-Oct forward-chaining validation, "
        f"overall MAE improves by {base_imp:.1f}% over the distance+equipment baseline (${fc_sep_oct_base['mae_all']:.2f} "
        f"to ${fc_sep_oct['mae_all']:.2f})."
    )

    h("2. Data Exploration Key Findings")
    doc.add_paragraph(
        f"Training posted_rate has mean ${float(ts['mean']):,.2f}, median ${float(ts['median']):,.2f}, "
        f"and right-skew (skew={float(ts['skew']):.2f}). Normalizing by distance yields rate-per-mile "
        f"(mean ${float(ts['rpm_mean']):.2f}/mi, median ${float(ts['rpm_median']):.2f}/mi), which declines "
        "nonlinearly with haul distance and separates cleanly by equipment type (Dry Van < Flatbed < Reefer). "
        "Day-of-week pricing exhibits a stable weekly cycle (~-0.9% on Sun/Mon to +1.2% on Thu)."
    )
    add_img(FIGURES_DIR / "eda_rate_per_mile_distance_equipment.png")

    h("3. Data Quality Issues and Reproducible Handling")
    p_dq = doc.add_paragraph(
        "All data-cleaning choices are reproduced in src/validate.py and logged in reports/metrics.csv under "
        "identical chronological splits, hyperparameters, random seeds, 9-feature schemas, and evaluation rows. "
        f"Across the {int(w_abs_neg['n_rows'])} negative-weight test loads in Sep-Oct forward-chaining, "
        f"converting negative weights via abs(weight) achieved ${w_abs_neg['mae_all']:.2f} MAE, outperforming "
        f"treating negative weights as missing (+${sec['neg_mis_delta']:.2f} worse MAE) or keeping raw negative "
        f"values (+${sec['neg_raw_delta']:.2f} worse MAE). Roughly 1.41% of training targets (677/48,000) appear "
        "as suspicious extreme observations with 2.2x-5.6x deviations from structural predictions. These extreme "
        "observations contribute disproportionately to overall MAE and squared-error RMSE; we retained them to "
        "avoid potentially biased data removal and used L1 loss to reduce their influence on model fitting."
    )
    p_dq.paragraph_format.keep_with_next = True
    add_table(["Issue", "Observed Scope", "Mitigation"], sec["dq_rows"])

    h("4. Strictly Past-Only Split and Validation Design")
    doc.add_paragraph(
        "Random cross-validation leaks temporal regimes and flatters non-stationary features. We evaluated "
        "using strictly past-only forward-chaining splits (Jan-Aug -> Sep-Oct, Jan-Sep -> Oct, Jan-Jul -> Aug, "
        "Jan-Jun -> Jul), alongside a two-sided Leave-August-Out comparison and a 3-seed unseen-city holdout "
        "(8 cities held out from both pickup and delivery per seed)."
    )
    add_img(FIGURES_DIR / "val_split_diagram.png")

    h("5. Temporal Instability and Asymmetric Risk of quote_signal")
    doc.add_paragraph(
        "Monthly correlation between quote_signal and log(rate/mile) flips sign by month: +0.59 to +0.64 in "
        "Jan/Feb/Mar/Jun/Sep, -0.56 to -0.61 in Apr/May/Jul/Oct, and -0.01 in August. Thus quote_signal is "
        "temporally unstable rather than universally harmful: on Sep-Oct it improves MAE from "
        f"${fc_sep_oct['mae_all']:.2f} to ${fc_sep_oct_qs['mae_all']:.2f}, whereas on causal Jan-Jul -> Aug it "
        f"raises MAE by {sec['qs_downside_pct']:.1f}% (${fc_aug['mae_all']:.2f} to ${fc_aug_qs['mae_all']:.2f}; "
        f"Leave-Aug-Out ${leave_aug['mae_all']:.2f} to ${leave_aug_qs['mae_all']:.2f}). Critically, Nov/Dec's "
        f"quote_signal distribution (mean {nov_stats['mean_quote_signal']:.2f}/{dec_stats['mean_quote_signal']:.2f}, "
        f"std {nov_stats['std_quote_signal']:.2f}/{dec_stats['std_quote_signal']:.2f}, flat) closely matches "
        f"August's calm regime (mean {aug_stats['mean_quote_signal']:.2f}, std {aug_stats['std_quote_signal']:.2f}). "
        "This regime match is an inference from features, since Nov/Dec labels are hidden, and the payoff is "
        f"lopsided: if Nov/Dec turned out to be an aligned '+' regime, excluding quote_signal loses ~{sec['qs_upside_pct']:.1f}% "
        f"MAE, whereas if they are calm like August, including it costs +{sec['qs_downside_pct']:.1f}% MAE. We therefore exclude it."
    )
    add_img(FIGURES_DIR / "eda_quote_signal_trap.png")

    h("6. Regime-Dependent Behavior of market_index and Feature Ablation")
    p_mi = doc.add_paragraph(
        "Similarly, market_index has regime-dependent predictive value. Although it improves performance in some "
        f"historical comparisons—such as two-sided Leave-August-Out (${leave_aug['mae_all']:.2f} to "
        f"${leave_aug_mi['mae_all']:.2f} MAE) when bounding index levels are in training—its deterioration on "
        f"important late-period forward-validation splits (Sep-Oct MAE ${fc_sep_oct['mae_all']:.2f} to "
        f"${fc_sep_oct_mi['mae_all']:.2f}; causal Jan-Jul -> Aug ${fc_aug['mae_all']:.2f} to ${fc_aug_mi['mae_all']:.2f}) "
        "and absence from december_chart_inputs.csv make it risky for the final model."
    )
    p_mi.paragraph_format.keep_with_next = True
    add_table(
        ["Validation Experiment", "Final (No Signals)", "+ quote_signal", "+ market_index"],
        sec["regime_signal_rows"],
    )
    ab_df: pd.DataFrame = sec["ablation"]
    ab_rows = [
        [
            r["variant"],
            f"${r['mae_all']:.2f}",
            f"${r['rmse_all']:.2f}",
            f"{r['mape_all']:.2f}%",
            f"{r['med_ape_all']:.2f}%",
            f"{r['mape_clean']:.2f}%",
            f"{r['med_ape_clean']:.2f}%",
        ]
        for _, r in ab_df.iterrows()
    ]
    add_table(
        [
            "Variant (Sep-Oct FC)",
            "MAE (All)",
            "RMSE (All)",
            "MAPE (All)",
            "Med APE (All)",
            "Clean MAPE*",
            "Clean Med APE*",
        ],
        ab_rows,
    )
    add_img(FIGURES_DIR / "val_ablation_mape.png")

    h("7. Final Model and Geographical Generalization")
    p_geo = doc.add_paragraph(
        "Features: log(distance), equipment (categorical), abs(weight) with 47,500-lb cap and missing flags, "
        "and pickup/delivery lat/lon, trained with XGBoost (objective='reg:absoluteerror') plus "
        f"{BACKFIT_ITERATIONS}-iteration HuberRegressor weekday backfitting. All hyperparameters "
        f"(n_estimators={XGB_PARAMS['n_estimators']}, lr={XGB_PARAMS['learning_rate']}, "
        f"max_depth={XGB_PARAMS['max_depth']}, min_child_weight={XGB_PARAMS['min_child_weight']}, "
        f"subsample={XGB_PARAMS['subsample']}, colsample_bytree={XGB_PARAMS['colsample_bytree']}) were fixed a priori "
        "and not tuned on holdout folds; byte-for-byte reproducibility was verified in the tested Python 3.12.4 "
        "CPU environment (xgboost==3.3.0), noting minor floating-point variations can occur across OS/hardware platforms. "
        "Across 3 random 8-city holdout seeds, city coordinates reduce unseen-city "
        f"MAE by {sec['unseen_imp_pct']:.2f}% (${sec['unseen_without_mae']:.2f} to ${sec['unseen_with_mae']:.2f}):"
    )
    p_geo.paragraph_format.keep_with_next = True
    add_table(
        ["Unseen-City Holdout", "MAE (No Geo)", "MAE (With Geo)", "RMSE (No -> With)", "MAPE (No -> With)", "Med APE"],
        sec["geo_rows"],
    )

    h("8. Validation Results (Overall Primary & Supplementary Clean Diagnostics)")
    p_res = doc.add_paragraph(
        "Overall metrics across all evaluation rows represent our primary performance claims. Clean-row metrics (*) "
        "evaluate test rows with |log(posted_rate / y_hat_train_only)| <= 0.30 from a past-only baseline; because "
        "these exclude rows the model itself misses badly, they are optimistic and are presented strictly as "
        "supplementary diagnostics. The gap between overall MAE ($98.01) and RMSE ($630.68) reflects squared error "
        "on the ~1.41% extreme observations. Historical Jan-Oct splits do not establish actual Nov-Dec error, whose "
        "targets are unavailable."
    )
    p_res.paragraph_format.keep_with_next = True
    add_table(
        [
            "Split",
            "Rows",
            "MAE (All)",
            "RMSE (All)",
            "MAPE (All)",
            "Med APE (All)",
            "Clean MAE*",
            "Clean RMSE*",
            "Clean MAPE*",
        ],
        sec["results_rows"],
    )

    h("9. December 2025 Fixed-Input Chart and Interpretation")
    doc.add_paragraph(
        "In december_chart_inputs.csv, pickup (Lexington), delivery (Fort Wayne), distance (360 mi), "
        "equipment (Dry Van), and weight (32,000 lb) are fixed; only the date varies across Dec 1-31, 2025. "
        "The curve ($811.24 Sun trough to $829.43 Thu peak) represents the model's learned weekday pattern rather "
        "than a verified forecast of actual December spot prices. In particular, the Dec 25 peak reflects the "
        "learned Thursday weekday premium—not an actual Christmas holiday premium—as the Jan-Oct 2025 training "
        "data contains zero historical Christmas observations from which to learn a holiday-specific effect."
    )
    add_img(SCORER_DIR / "candidate_december.png")

    h("10. Limitations")
    doc.add_paragraph(
        "1) December holiday seasonality: training ends Oct 31, 2025, so Thanksgiving and Christmas effects "
        "cannot be learned from data. 2) Macro pricing drift: unmodeled Nov-Dec market shifts may introduce level "
        "bias. 3) Unexplained extreme observations: ~1.41% of historical targets show 2.2x-5.6x deviations "
        "unpredictable from available features, contributing heavily to overall MAE and RMSE."
    )

    doc.save(str(out_path))


def generate_pdf(sec: dict[str, object], out_path: Path) -> None:
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        textColor=colors.HexColor("#064A56"),
        fontSize=16.5,
        spaceAfter=4,
    )
    h1_style = ParagraphStyle(
        "H1Custom",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#064A56"),
        fontSize=11.0,
        spaceBefore=6,
        spaceAfter=2.5,
        keepWithNext=True,
    )
    body = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontSize=8.7,
        leading=11.8,
        spaceAfter=3.5,
    )

    story: list[object] = [
        Paragraph("Freight Rate Prediction Assessment Report", title_style),
        Paragraph(
            "Spotter Machine Learning Engineer Assessment | Chronological & Generalization-First Pipeline",
            body,
        ),
        Spacer(1, 2),
    ]

    q = sec["q"]
    ts = sec["ts"]
    fc_sep_oct = sec["fc_sep_oct"]
    fc_aug = sec["fc_aug"]
    fc_sep_oct_qs = sec["fc_sep_oct_qs"]
    fc_aug_qs = sec["fc_aug_qs"]
    leave_aug_qs = sec["leave_aug_qs"]
    fc_sep_oct_mi = sec["fc_sep_oct_mi"]
    fc_aug_mi = sec["fc_aug_mi"]
    leave_aug_mi = sec["leave_aug_mi"]
    leave_aug = sec["leave_aug"]
    fc_sep_oct_base = sec["fc_sep_oct_base"]
    w_abs_neg = sec["w_abs_neg"]
    aug_stats = sec["aug_stats"]
    nov_stats = sec["nov_stats"]
    dec_stats = sec["dec_stats"]
    base_imp = (fc_sep_oct_base["mae_all"] - fc_sep_oct["mae_all"]) / fc_sep_oct_base["mae_all"] * 100.0

    cell_style = ParagraphStyle(
        "TableCellCustom",
        parent=styles["Normal"],
        fontSize=7.2,
        leading=9.0,
    )
    header_cell_style = ParagraphStyle(
        "TableHeaderCustom",
        parent=styles["Normal"],
        fontSize=7.2,
        leading=9.0,
        textColor=colors.white,
        fontName="Helvetica-Bold",
    )

    def make_table(
        headers: list[str],
        rows: list[list[str]],
        col_widths=None,
        wrap_cells: bool = False,
    ) -> Table:
        if wrap_cells:
            hdr = [Paragraph(str(h), header_cell_style) for h in headers]
            bdy = [[Paragraph(str(c), cell_style) for c in r] for r in rows]
            data_tbl = [hdr] + bdy
        else:
            data_tbl = [headers] + rows
        t = Table(data_tbl, colWidths=col_widths, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                    ("LEADING", (0, 0), (-1, -1), 9.0),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
                    ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ]
            )
        )
        return t

    def make_img(path: Path, w_in: float = 6.2, h_in: float = 2.0) -> RLImage | None:
        if path.is_file():
            return RLImage(str(path), width=w_in * inch, height=h_in * inch, kind="proportional")
        return None

    # Section 1
    story.append(
        KeepTogether(
            [
                Paragraph("1. Approach Summary", h1_style),
                Paragraph(
                    f"Trained on all {int(q['train_rows']):,} labeled loads ({q['train_date_min']} to {q['train_date_max']}) "
                    f"to predict {int(q['val_rows']):,} unlabeled future loads ({q['val_date_min']} to {q['val_date_max']}). "
                    "We predict log(posted_rate / distance) via XGBoost with L1 loss (objective='reg:absoluteerror') and "
                    f"an additive {BACKFIT_ITERATIONS}-iteration HuberRegressor weekday backfitting correction, reducing "
                    f"primary Sep-Oct MAE by {base_imp:.1f}% vs baseline (${fc_sep_oct_base['mae_all']:.2f} -> ${fc_sep_oct['mae_all']:.2f}).",
                    body,
                ),
            ]
        )
    )

    # Section 2
    s2 = [
        Paragraph("2. Data Exploration Key Findings", h1_style),
        Paragraph(
            f"posted_rate has mean ${float(ts['mean']):,.2f}, median ${float(ts['median']):,.2f}, and skew "
            f"{float(ts['skew']):.2f}. Rate-per-mile (mean ${float(ts['rpm_mean']):.2f}/mi) declines nonlinearly "
            "with distance, separates by equipment (Dry Van < Flatbed < Reefer), and cycles ~+/-1% by weekday.",
            body,
        ),
    ]
    img2 = make_img(FIGURES_DIR / "eda_rate_per_mile_distance_equipment.png", 6.2, 2.0)
    if img2:
        s2.append(img2)
    story.append(KeepTogether(s2))

    # Section 3
    story.append(
        KeepTogether(
            [
                Paragraph("3. Data Quality Issues and Reproducible Handling", h1_style),
                Paragraph(
                    f"Reproduced in metrics.csv under identical splits, hyperparameters, seed, 9-feature schema, and "
                    f"evaluation rows (n={int(w_abs_neg['n_rows'])} Sep-Oct negative-weight loads): abs(weight) "
                    f"(${w_abs_neg['mae_all']:.2f} MAE) beat treating negatives as missing (+${sec['neg_mis_delta']:.2f} "
                    f"MAE) or raw negatives (+${sec['neg_raw_delta']:.2f} MAE). Roughly 1.41% suspicious extreme "
                    "observations (2.2x-5.6x deviations) contribute disproportionately to overall MAE and RMSE; we "
                    "retained all rows to avoid biased data removal and used L1 loss.",
                    body,
                ),
                make_table(
                    ["Issue", "Observed Scope", "Mitigation"],
                    sec["dq_rows"],
                    col_widths=[1.35 * inch, 1.65 * inch, 4.4 * inch],
                    wrap_cells=True,
                ),
            ]
        )
    )

    # Section 4
    s4 = [
        Paragraph("4. Strictly Past-Only Split and Validation Design", h1_style),
        Paragraph(
            "Evaluated with strictly past-only chronological forward-chaining (Jan-Aug->Sep-Oct, Jan-Sep->Oct, "
            "Jan-Jul->Aug, Jan-Jun->Jul), Leave-Aug-Out comparison, and 3-seed unseen-city holdouts (8 cities/seed).",
            body,
        ),
    ]
    img4 = make_img(FIGURES_DIR / "val_split_diagram.png", 6.2, 1.9)
    if img4:
        s4.append(img4)
    story.append(KeepTogether(s4))

    # Section 5
    s5 = [
        Paragraph("5. Temporal Instability and Asymmetric Risk of quote_signal", h1_style),
        Paragraph(
            f"quote_signal flips sign by month (+0.59..+0.64 vs -0.56..-0.61 vs -0.01 in Aug). Nov/Dec's feature "
            f"distribution (mean {nov_stats['mean_quote_signal']:.2f}/{dec_stats['mean_quote_signal']:.2f}, std "
            f"{nov_stats['std_quote_signal']:.2f}/{dec_stats['std_quote_signal']:.2f}, flat) looks like August "
            f"(mean {aug_stats['mean_quote_signal']:.2f}, std {aug_stats['std_quote_signal']:.2f})—an inference from "
            f"features, since Nov/Dec labels are hidden. The trade-off is lopsided: in a '+' regime like Sep-Oct, "
            f"excluding it foregoes ~{sec['qs_upside_pct']:.1f}% MAE (${fc_sep_oct['mae_all']:.2f} vs "
            f"${fc_sep_oct_qs['mae_all']:.2f}), whereas in a calm August-like regime, including it raises MAE by "
            f"+{sec['qs_downside_pct']:.1f}% (${fc_aug['mae_all']:.2f} -> ${fc_aug_qs['mae_all']:.2f}; Leave-Aug-Out "
            f"${leave_aug['mae_all']:.2f} -> ${leave_aug_qs['mae_all']:.2f}). Excluded.",
            body,
        ),
    ]
    img5 = make_img(FIGURES_DIR / "eda_quote_signal_trap.png", 6.2, 1.95)
    if img5:
        s5.append(img5)
    story.append(KeepTogether(s5))

    # Section 6 (Tables kept strictly together without orphaned rows!)
    ab_df: pd.DataFrame = sec["ablation"]
    ab_rows = [
        [
            r["variant"],
            f"${r['mae_all']:.2f}",
            f"${r['rmse_all']:.2f}",
            f"{r['mape_all']:.2f}%",
            f"{r['med_ape_all']:.2f}%",
            f"{r['mape_clean']:.2f}%",
            f"{r['med_ape_clean']:.2f}%",
        ]
        for _, r in ab_df.iterrows()
    ]
    story.append(
        KeepTogether(
            [
                Paragraph("6. Regime-Dependent Behavior of market_index and Feature Ablation", h1_style),
                Paragraph(
                    f"market_index has regime-dependent predictive value: it improves two-sided Leave-Aug-Out "
                    f"(${leave_aug['mae_all']:.2f} -> ${leave_aug_mi['mae_all']:.2f}) and H1 splits, but deteriorates on "
                    f"forward-chaining splits (Sep-Oct MAE ${fc_sep_oct['mae_all']:.2f} -> ${fc_sep_oct_mi['mae_all']:.2f}; "
                    f"Jan-Jul->Aug ${fc_aug['mae_all']:.2f} -> ${fc_aug_mi['mae_all']:.2f}) and is absent from December "
                    "chart inputs. Both unstable signals are excluded.",
                    body,
                ),
                make_table(
                    ["Validation Experiment", "Final (No Signals)", "+ quote_signal", "+ market_index"],
                    sec["regime_signal_rows"],
                ),
                Spacer(1, 4),
                make_table(
                    ["Variant (Sep-Oct FC)", "MAE All", "RMSE All", "MAPE All", "Med APE", "Clean MAPE*", "Clean Med*"],
                    ab_rows,
                ),
            ]
        )
    )
    img6 = make_img(FIGURES_DIR / "val_ablation_mape.png", 6.0, 2.0)
    if img6:
        story.append(Spacer(1, 3))
        story.append(img6)

    # Section 7
    story.append(
        KeepTogether(
            [
                Paragraph("7. Final Model and Geographical Generalization", h1_style),
                Paragraph(
                    f"XGBoost (reg:absoluteerror) + {BACKFIT_ITERATIONS}-iteration weekday backfitting. Hyperparameters "
                    f"({XGB_PARAMS['n_estimators']} trees, lr {XGB_PARAMS['learning_rate']}, max_depth "
                    f"{XGB_PARAMS['max_depth']}, min_child_weight {XGB_PARAMS['min_child_weight']}) are fixed, not tuned "
                    "on holdout folds; verified reproducible in the tested Python 3.12.4 CPU environment (xgboost==3.3.0). "
                    f"City lat/lon reduces 3-seed unseen-city MAE by {sec['unseen_imp_pct']:.2f}% "
                    f"(${sec['unseen_without_mae']:.2f} -> ${sec['unseen_with_mae']:.2f}):",
                    body,
                ),
                make_table(
                    ["Unseen-City Holdout", "MAE No Geo", "MAE With Geo", "RMSE (No -> With)", "MAPE (No -> With)", "Med APE"],
                    sec["geo_rows"],
                ),
            ]
        )
    )

    # Section 8
    story.append(
        KeepTogether(
            [
                Paragraph("8. Validation Results (Overall Primary & Supplementary Clean Diagnostics)", h1_style),
                Paragraph(
                    "Overall metrics (all rows) are primary. Clean-row metrics (*) evaluate rows with "
                    "|log(y / y_hat_train_only)| <= 0.30 from a past-only baseline; because these exclude rows the model "
                    "itself misses badly, they are optimistic and strictly supplementary. High overall RMSE (~$631) "
                    "reflects ~1.41% extreme observations. Historical Jan-Oct splits do not establish actual Nov-Dec error.",
                    body,
                ),
                make_table(
                    ["Split", "Rows", "MAE All", "RMSE All", "MAPE All", "Med All", "Cln MAE*", "Cln RMSE*", "Cln MAPE*"],
                    sec["results_rows"],
                ),
            ]
        )
    )

    # Section 9 & 10 kept clean and compact
    s9_10 = [
        Paragraph("9. December 2025 Fixed-Input Chart", h1_style),
        Paragraph(
            "Only date varies across Dec 1-31, 2025; predictions ($811.24-$829.43) reflect the learned weekday "
            "pattern rather than verified December spot prices. Notably, the Dec 25 peak reflects the learned "
            "Thursday weekday premium—not an actual Christmas holiday premium—as Jan-Oct training contains no "
            "Christmas observations from which to learn a holiday-specific effect.",
            body,
        ),
    ]
    img9 = make_img(SCORER_DIR / "candidate_december.png", 6.2, 2.15)
    if img9:
        s9_10.append(img9)
    s9_10.extend(
        [
            Paragraph("10. Limitations", h1_style),
            Paragraph(
                "1) No Thanksgiving/Christmas training data (train ends Oct 2025). 2) Potential Nov-Dec macro "
                "pricing drift uninferable from static attributes. 3) ~1.41% unexplained extreme observations "
                "unpredictable from available features contribute disproportionately to overall MAE and RMSE.",
                body,
            ),
        ]
    )
    story.append(KeepTogether(s9_10))

    doc.build(story)


def run_report() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_report_data()
    sec = _build_sections(data)
    docx_path = REPORTS_DIR / "Freight_Rate_Report.docx"
    pdf_path = REPORTS_DIR / "Freight_Rate_Report.pdf"
    generate_docx(sec, docx_path)
    generate_pdf(sec, pdf_path)
    print(f"Generated {docx_path} and {pdf_path}")


if __name__ == "__main__":
    run_report()
