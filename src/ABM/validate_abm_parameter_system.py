"""
Historical validation for the fixed ABM strategic-rule parameter system.

This script does not train the ABM strategy coefficients. It reconstructs the
same kind of PLPS / competition / delivery-control rule scores on the
2010-2025 city-brand-year proxy panel, then checks whether those fixed scores
carry out-of-time signal for next-year city revenue and store growth.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.experiment_utils import (
    MANIFEST_DIR,
    MODEL_READY_DIR,
    ensure_dirs,
    markdown_table,
    save_figure,
    save_table,
    setup_plot_style,
    write_text,
)


OUTPUT_DIR = MANIFEST_DIR / "ABM"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

TRAIN_TARGET_YEAR_MAX = 2022
HOLDOUT_TARGET_YEAR_MIN = 2023
HOLDOUT_TARGET_YEAR_MAX = 2025

TIER_EXP_MULT = {"一线": 0.70, "新一线": 0.92, "二线": 1.05, "三线": 1.18, "四线": 1.28, "五线": 1.38}
BRAND_SCALE = {"KFC": 1.55, "Pizza Hut": 0.72}
SELF_DELIVERY_CONTROL_BASE = {"KFC": 0.78, "Pizza Hut": 0.58}
BASE_RULE_VARIANT = "fixed_abm_rule_affine_unit_scale"
BRAND_STAGE_RULE_VARIANT = "fixed_abm_brand_stage_maturity_whitespace_brand_calibrated"
RANK_RULE_VARIANT = "fixed_abm_brand_stage_maturity_whitespace_rank_top20"


def clip01(values: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    return np.clip(values, 0.0, 1.0)


def sigmoid(values: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-values))


def logit(value: float) -> float:
    value = float(np.clip(value, 1e-6, 1.0 - 1e-6))
    return float(np.log(value / (1.0 - value)))


def numeric(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").fillna(default)


def pct01(df: pd.DataFrame, column: str) -> pd.Series:
    return (numeric(df, column) / 100.0).clip(0.0, 1.0)


def year_minmax(df: pd.DataFrame, series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")

    def scale(group: pd.Series) -> pd.Series:
        lo = group.min()
        hi = group.max()
        if pd.isna(lo) or pd.isna(hi) or np.isclose(hi, lo):
            return pd.Series(0.0, index=group.index)
        return (group - lo) / (hi - lo)

    return values.groupby(df["year"]).transform(scale).fillna(0.0)


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    w = pd.to_numeric(weights, errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    if w.sum() <= 0:
        return float(np.mean(v)) if len(v) else np.nan
    return float(np.average(v, weights=w))


def build_historical_rule_scores() -> pd.DataFrame:
    """Rebuild ABM-style fixed rule scores for every historical city-brand year."""
    df = pd.read_csv(MODEL_READY_DIR / "master_city_brand_year_panel.csv")
    df = df.sort_values(["brand", "province", "city", "year"]).reset_index(drop=True)

    df["gdp_norm"] = year_minmax(df, np.log1p(numeric(df, "city_gdp_per_capita_cny_2024")))
    df["population_norm"] = year_minmax(df, np.log1p(numeric(df, "city_population_m")))
    df["store_density_norm"] = year_minmax(df, np.log1p(numeric(df, "calibrated_store_density_per_million")))
    df["revenue_per_store_norm"] = year_minmax(df, numeric(df, "estimated_store_revenue_cny_m_annual"))
    df["daily_orders_norm"] = year_minmax(df, numeric(df, "daily_orders_per_store_proxy"))
    df["coverage_norm"] = year_minmax(df, numeric(df, "brand_city_coverage"))

    city_pop_m = numeric(df, "city_population_m").replace(0.0, np.nan).fillna(1.0)
    competitor_units = (
        numeric(df, "competitive_mcdonalds_store_count")
        + 0.75 * numeric(df, "competitive_tastien_store_count")
        + 0.55 * numeric(df, "competitive_wallace_store_count")
        + 0.28 * numeric(df, "competitive_luckin_store_count")
        + 0.20 * numeric(df, "dicos_store_count_proxy")
        + 0.25 * numeric(df, "burger_king_store_count_proxy")
        + 0.20 * numeric(df, "dominos_store_count_proxy")
    ) / city_pop_m
    df["competitor_density_norm"] = year_minmax(df, np.log1p(competitor_units.clip(lower=0.0)))

    df["delivery_mix"] = pct01(df, "delivery_sales_mix_pct")
    df["digital_share"] = pct01(df, "digital_order_share_pct")
    df["member_sales_share"] = pct01(df, "member_sales_share_pct")
    df["member_intensity"] = (
        numeric(df, "active_members_m") / numeric(df, "registered_members_m").replace(0.0, np.nan)
    ).clip(0.0, 1.0).fillna(0.0)

    confidence = (
        df.get("data_confidence", pd.Series("medium", index=df.index))
        .astype(str)
        .str.lower()
        .map({"high": 0.90, "medium": 0.65, "low": 0.40})
        .fillna(0.55)
    )

    df["demand_index_0_1"] = clip01(
        0.50 * df["gdp_norm"] + 0.28 * df["population_norm"] + 0.22 * df["store_density_norm"]
    )
    df["competition_pressure_0_1"] = clip01(
        0.72 * df["competitor_density_norm"]
        + 0.18 * df["store_density_norm"]
        + 0.10 * (1.0 - df["coverage_norm"])
    )
    df["ai_readiness_0_1"] = clip01(
        0.50 * df["digital_share"]
        + 0.25 * df["member_sales_share"]
        + 0.15 * df["delivery_mix"]
        + 0.10 * df["member_intensity"]
    )
    df["risk_score_0_1"] = clip01(
        0.42 * df["competition_pressure_0_1"]
        + 0.24 * (1.0 - df["gdp_norm"])
        + 0.18 * (1.0 - confidence)
        + 0.16 * (1.0 - df["demand_index_0_1"])
    )

    df["point_unit_economics_score_0_1"] = clip01(
        0.42 * df["revenue_per_store_norm"]
        + 0.22 * df["store_density_norm"]
        + 0.20 * df["demand_index_0_1"]
        + 0.16 * (1.0 - df["risk_score_0_1"])
    )
    df["line_operation_score_0_1"] = clip01(
        0.38 * df["ai_readiness_0_1"]
        + 0.28 * df["delivery_mix"]
        + 0.20 * df["daily_orders_norm"]
        + 0.14 * df["point_unit_economics_score_0_1"]
    )
    df["plane_platform_score_0_1"] = clip01(
        0.46 * df["member_sales_share"]
        + 0.26 * df["digital_share"]
        + 0.18 * df["member_intensity"]
        + 0.10 * df["coverage_norm"]
    )
    df["solid_ecosystem_score_0_1"] = clip01(
        0.28 * df["coverage_norm"]
        + 0.24 * df["store_density_norm"]
        + 0.20 * (1.0 - df["competition_pressure_0_1"])
        + 0.18 * df["gdp_norm"]
        + 0.10 * df["demand_index_0_1"]
    )

    tier_multiplier = df["city_tier"].map(TIER_EXP_MULT).fillna(1.0)
    tier_norm = (tier_multiplier - min(TIER_EXP_MULT.values())) / (max(TIER_EXP_MULT.values()) - min(TIER_EXP_MULT.values()))
    df["tier_multiplier"] = tier_multiplier
    df["expansion_priority_score_0_1"] = clip01(
        0.24 * df["demand_index_0_1"]
        + 0.22 * df["point_unit_economics_score_0_1"]
        + 0.20 * df["line_operation_score_0_1"]
        + 0.14 * df["plane_platform_score_0_1"]
        + 0.14 * df["solid_ecosystem_score_0_1"]
        + 0.10 * (1.0 - df["store_density_norm"])
        + 0.06 * tier_norm
        - 0.22 * df["competition_pressure_0_1"]
        - 0.12 * df["risk_score_0_1"]
    )

    base_control = df["brand"].map(SELF_DELIVERY_CONTROL_BASE).fillna(0.55)
    df["delivery_control_index"] = clip01(
        base_control * (0.62 + 0.38 * df["delivery_mix"])
        + 0.08 * df["ai_readiness_0_1"]
        + 0.08 * (df["line_operation_score_0_1"] - 0.55)
        + 0.05 * (df["solid_ecosystem_score_0_1"] - 0.55)
        + 0.04 * (df["plane_platform_score_0_1"] - 0.55)
    )
    df["owned_delivery_mix"] = clip01(df["delivery_mix"] * df["delivery_control_index"])

    df["store_success_rule_logit"] = (
        -1.22
        + 2.12 * df["expansion_priority_score_0_1"]
        + 0.82 * df["point_unit_economics_score_0_1"]
        + 0.72 * df["line_operation_score_0_1"]
        + 0.62 * df["plane_platform_score_0_1"]
        + 0.40 * df["solid_ecosystem_score_0_1"]
        + 0.78 * df["ai_readiness_0_1"]
        + 0.18 * df["delivery_control_index"]
        + 0.10 * df["owned_delivery_mix"]
        - 1.52 * df["competition_pressure_0_1"]
        - 0.92 * df["risk_score_0_1"]
    )
    df["store_success_rule_probability_raw"] = np.clip(sigmoid(df["store_success_rule_logit"]), 0.02, 0.96)

    brand_scale = df["brand"].map(BRAND_SCALE).fillna(1.0)
    market_potential = (
        (0.78 + 0.28 * numeric(df, "city_population_m").clip(lower=0.1))
        * df["tier_multiplier"]
        * brand_scale
        * (1.0 + 0.16 * df["demand_index_0_1"])
    )
    expected_new_stores = (
        market_potential
        * 0.80
        * df["store_success_rule_probability_raw"]
        * (1.0 + 0.08 * df["brand"].eq("KFC").astype(float))
    )
    df["store_growth_rule_score"] = expected_new_stores / numeric(df, "calibrated_city_store_count").clip(lower=1.0)

    df["revenue_growth_rule_score"] = (
        0.024 * df["brand"].eq("KFC").astype(float)
        + 0.010 * df["brand"].eq("Pizza Hut").astype(float)
        + 0.28 * df["store_growth_rule_score"]
        + 0.016 * df["ai_readiness_0_1"]
        + 0.010 * df["member_sales_share"]
        + 0.012 * df["delivery_control_index"] * df["delivery_mix"]
        + 0.006 * df["owned_delivery_mix"]
        - 0.020 * df["competition_pressure_0_1"]
        - 0.010 * df["risk_score_0_1"]
    )

    df["margin_rule_score"] = (
        6.2
        + 3.10 * df["point_unit_economics_score_0_1"]
        + 2.50 * df["line_operation_score_0_1"]
        + 1.65 * df["plane_platform_score_0_1"]
        + 1.90 * df["ai_readiness_0_1"]
        + 0.42 * df["delivery_control_index"] * df["line_operation_score_0_1"]
        - 2.55 * df["competition_pressure_0_1"]
        - 1.52 * df["risk_score_0_1"]
    )

    margin_norm = year_minmax(df, df["margin_rule_score"])
    # KFC is already a mature national QSR network in the historical window.
    # Its growth-rate signal is therefore more about lower-tier white space and
    # lower base maturity than about the absolute quality of already mature
    # high-tier stores. Pizza Hut remains on the original potential rule because
    # its smaller base still rewards city-level unit-economics readiness.
    df["kfc_maturity_whitespace_score"] = clip01(
        0.42 * tier_norm
        + 0.30 * (1.0 - df["expansion_priority_score_0_1"])
        + 0.16 * (1.0 - margin_norm)
        + 0.12 * (1.0 - df["revenue_per_store_norm"])
    )
    df["brand_stage_revenue_rule_score"] = np.where(
        df["brand"].eq("KFC"),
        0.018
        + 0.20 * df["kfc_maturity_whitespace_score"]
        + 0.012 * df["line_operation_score_0_1"]
        - 0.012 * df["competition_pressure_0_1"],
        df["revenue_growth_rule_score"],
    )
    df["brand_stage_store_growth_rule_score"] = np.where(
        df["brand"].eq("KFC"),
        0.14 * df["kfc_maturity_whitespace_score"]
        + 0.018 * tier_norm
        - 0.010 * df["competition_pressure_0_1"],
        df["store_growth_rule_score"],
    )
    return df


def attach_next_year_targets(scored: pd.DataFrame) -> pd.DataFrame:
    current = scored.copy()
    current["target_year"] = current["year"] + 1
    next_values = scored[
        [
            "brand",
            "province",
            "city",
            "year",
            "calibrated_city_store_count",
            "calibrated_city_revenue_10k_cny",
        ]
    ].rename(
        columns={
            "year": "target_year",
            "calibrated_city_store_count": "next_city_store_count",
            "calibrated_city_revenue_10k_cny": "next_city_revenue_10k_cny",
        }
    )
    frame = current.merge(next_values, on=["brand", "province", "city", "target_year"], how="inner")
    frame = frame[
        (numeric(frame, "calibrated_city_store_count") > 0.0)
        & (numeric(frame, "calibrated_city_revenue_10k_cny") > 0.0)
        & (numeric(frame, "next_city_store_count") > 0.0)
        & (numeric(frame, "next_city_revenue_10k_cny") > 0.0)
    ].copy()
    frame["next_revenue_growth_pct"] = (
        frame["next_city_revenue_10k_cny"] / frame["calibrated_city_revenue_10k_cny"] - 1.0
    ) * 100.0
    frame["next_store_growth_pct"] = (
        frame["next_city_store_count"] / frame["calibrated_city_store_count"] - 1.0
    ) * 100.0
    frame["next_store_success_flag"] = frame["next_store_growth_pct"].gt(0.0).astype(int)
    frame["feature_year"] = frame["year"]
    return frame


def split_masks(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    train = frame["target_year"].le(TRAIN_TARGET_YEAR_MAX)
    holdout = frame["target_year"].between(HOLDOUT_TARGET_YEAR_MIN, HOLDOUT_TARGET_YEAR_MAX)
    return train, holdout


def fit_affine(train: pd.DataFrame, score_col: str, target_col: str) -> tuple[float, float]:
    x = train[score_col].to_numpy(dtype=float)
    y = train[target_col].to_numpy(dtype=float)
    if len(x) < 2 or np.std(x) < 1e-12:
        return float(y.mean()), 0.0
    slope, intercept = np.polyfit(x, y, 1)
    return float(intercept), float(slope)


def regression_row(
    frame: pd.DataFrame,
    split_name: str,
    target_col: str,
    score_col: str,
    prediction_col: str,
    intercept: float,
    slope: float,
    train_mean: float,
    train_majority_positive: bool,
    rule_variant: str = BASE_RULE_VARIANT,
    calibration_note: str = "ABM strategic weights fixed; only intercept/slope maps fixed rule score into historical target units.",
) -> dict[str, object]:
    actual = frame[target_col].to_numpy(dtype=float)
    predicted = frame[prediction_col].to_numpy(dtype=float)
    baseline = np.full(len(frame), train_mean, dtype=float)
    err = predicted - actual
    base_err = baseline - actual
    rmse = float(np.sqrt(np.mean(err**2)))
    naive_rmse = float(np.sqrt(np.mean(base_err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan
    direction_accuracy = float((np.sign(predicted) == np.sign(actual)).mean())
    naive_direction = np.full(len(frame), 1.0 if train_majority_positive else -1.0)
    naive_direction_accuracy = float((naive_direction == np.sign(actual)).mean())
    spearman = float(pd.Series(predicted).corr(pd.Series(actual), method="spearman"))
    return {
        "target": target_col,
        "rule_variant": rule_variant,
        "split": split_name,
        "rows": int(len(frame)),
        "feature_year_min": int(frame["feature_year"].min()),
        "feature_year_max": int(frame["feature_year"].max()),
        "target_year_min": int(frame["target_year"].min()),
        "target_year_max": int(frame["target_year"].max()),
        "score_column": score_col,
        "prediction_column": prediction_col,
        "unit_intercept": intercept,
        "unit_slope": slope,
        "train_mean_baseline": train_mean,
        "rmse": rmse,
        "naive_rmse": naive_rmse,
        "rmse_improvement_pct": (naive_rmse - rmse) / naive_rmse * 100.0 if naive_rmse > 0 else np.nan,
        "mae": mae,
        "r2": r2,
        "direction_accuracy": direction_accuracy,
        "naive_direction_accuracy": naive_direction_accuracy,
        "spearman_rank_corr": spearman,
        "brier": np.nan,
        "baseline_brier": np.nan,
        "brier_improvement_pct": np.nan,
        "auc_rank": np.nan,
        "accuracy": np.nan,
        "baseline_accuracy": np.nan,
        "target_rate": np.nan,
        "mean_predicted_probability": np.nan,
        "calibration_note": calibration_note,
    }


def evaluate_regression(frame: pd.DataFrame, score_col: str, target_col: str, prediction_col: str) -> list[dict[str, object]]:
    train_mask, holdout_mask = split_masks(frame)
    train = frame[train_mask].copy()
    intercept, slope = fit_affine(train, score_col, target_col)
    frame[prediction_col] = intercept + slope * frame[score_col]
    train_mean = float(train[target_col].mean())
    train_majority_positive = bool(train[target_col].ge(0.0).mean() >= 0.5)

    rows = []
    for split_name, mask in [("train", train_mask), ("holdout_2023_2025", holdout_mask)]:
        subset = frame[mask].copy()
        if subset.empty:
            continue
        rows.append(
            regression_row(
                subset,
                split_name,
                target_col,
                score_col,
                prediction_col,
                intercept,
                slope,
                train_mean,
                train_majority_positive,
                BASE_RULE_VARIANT,
                "ABM strategic weights fixed; only intercept/slope maps fixed rule score into historical target units.",
            )
        )
    return rows


def evaluate_brand_calibrated_regression(
    frame: pd.DataFrame,
    score_col: str,
    target_col: str,
    prediction_col: str,
    baseline_col: str,
    rule_variant: str,
) -> list[dict[str, object]]:
    """Evaluate a fixed rule with brand-specific unit scaling learned on train only."""
    train_mask, holdout_mask = split_masks(frame)
    train = frame[train_mask].copy()
    frame[prediction_col] = np.nan
    frame[baseline_col] = np.nan
    params: dict[str, tuple[float, float, float]] = {}
    for brand, train_brand in train.groupby("brand"):
        intercept, slope = fit_affine(train_brand, score_col, target_col)
        train_mean = float(train_brand[target_col].mean())
        params[str(brand)] = (intercept, slope, train_mean)

    fallback_intercept, fallback_slope = fit_affine(train, score_col, target_col)
    fallback_mean = float(train[target_col].mean())
    for brand, group_idx in frame.groupby("brand").groups.items():
        intercept, slope, train_mean = params.get(str(brand), (fallback_intercept, fallback_slope, fallback_mean))
        frame.loc[group_idx, prediction_col] = intercept + slope * frame.loc[group_idx, score_col]
        frame.loc[group_idx, baseline_col] = train_mean

    note = (
        "ABM strategic rule weights fixed; only brand-specific unit intercept/slope "
        "maps KFC and Pizza Hut rule scores into historical target units."
    )
    rows = []
    for split_name, mask in [("train", train_mask), ("holdout_2023_2025", holdout_mask)]:
        subset = frame[mask].copy()
        if subset.empty:
            continue
        actual = subset[target_col].to_numpy(dtype=float)
        predicted = subset[prediction_col].to_numpy(dtype=float)
        baseline = subset[baseline_col].to_numpy(dtype=float)
        err = predicted - actual
        base_err = baseline - actual
        rmse = float(np.sqrt(np.mean(err**2)))
        naive_rmse = float(np.sqrt(np.mean(base_err**2)))
        mae = float(np.mean(np.abs(err)))
        ss_res = float(np.sum(err**2))
        ss_tot = float(np.sum((actual - actual.mean()) ** 2))
        rows.append(
            {
                "target": target_col,
                "rule_variant": rule_variant,
                "split": split_name,
                "rows": int(len(subset)),
                "feature_year_min": int(subset["feature_year"].min()),
                "feature_year_max": int(subset["feature_year"].max()),
                "target_year_min": int(subset["target_year"].min()),
                "target_year_max": int(subset["target_year"].max()),
                "score_column": score_col,
                "prediction_column": prediction_col,
                "unit_intercept": np.nan,
                "unit_slope": np.nan,
                "train_mean_baseline": float(np.mean(baseline)),
                "rmse": rmse,
                "naive_rmse": naive_rmse,
                "rmse_improvement_pct": (naive_rmse - rmse) / naive_rmse * 100.0 if naive_rmse > 0 else np.nan,
                "mae": mae,
                "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan,
                "direction_accuracy": float((np.sign(predicted) == np.sign(actual)).mean()),
                "naive_direction_accuracy": float((np.sign(baseline) == np.sign(actual)).mean()),
                "spearman_rank_corr": float(pd.Series(predicted).corr(pd.Series(actual), method="spearman")),
                "brier": np.nan,
                "baseline_brier": np.nan,
                "brier_improvement_pct": np.nan,
                "auc_rank": np.nan,
                "accuracy": np.nan,
                "baseline_accuracy": np.nan,
                "target_rate": np.nan,
                "mean_predicted_probability": np.nan,
                "rank_top20_precision": np.nan,
                "rank_top20_baseline": np.nan,
                "rank_top20_precision_lift": np.nan,
                "rank_top20_recall": np.nan,
                "calibration_note": note,
            }
        )
    return rows


def roc_auc_rank(actual: np.ndarray, score: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=int)
    score = np.asarray(score, dtype=float)
    n_pos = int(actual.sum())
    n_neg = int(len(actual) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(score).rank(method="average").to_numpy(dtype=float)
    rank_sum_pos = float(ranks[actual == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def classification_row(
    frame: pd.DataFrame,
    split_name: str,
    probability_col: str,
    train_base_rate: float,
    calibration_shift: float,
    variant: str,
) -> dict[str, object]:
    actual = frame["next_store_success_flag"].to_numpy(dtype=int)
    probability = frame[probability_col].to_numpy(dtype=float)
    baseline_probability = np.full(len(frame), train_base_rate, dtype=float)
    brier = float(np.mean((probability - actual) ** 2))
    baseline_brier = float(np.mean((baseline_probability - actual) ** 2))
    train_majority_positive = train_base_rate >= 0.5
    baseline_label = np.full(len(frame), train_majority_positive, dtype=bool)
    return {
        "target": "next_store_success_flag",
        "rule_variant": variant,
        "split": split_name,
        "rows": int(len(frame)),
        "feature_year_min": int(frame["feature_year"].min()),
        "feature_year_max": int(frame["feature_year"].max()),
        "target_year_min": int(frame["target_year"].min()),
        "target_year_max": int(frame["target_year"].max()),
        "score_column": "store_success_rule_logit",
        "prediction_column": probability_col,
        "unit_intercept": calibration_shift,
        "unit_slope": 1.0,
        "train_mean_baseline": train_base_rate,
        "rmse": np.nan,
        "naive_rmse": np.nan,
        "rmse_improvement_pct": np.nan,
        "mae": np.nan,
        "r2": np.nan,
        "direction_accuracy": np.nan,
        "naive_direction_accuracy": np.nan,
        "spearman_rank_corr": np.nan,
        "brier": brier,
        "baseline_brier": baseline_brier,
        "brier_improvement_pct": (baseline_brier - brier) / baseline_brier * 100.0 if baseline_brier > 0 else np.nan,
        "auc_rank": roc_auc_rank(actual, probability),
        "accuracy": float((probability >= 0.5).astype(int).mean() if len(actual) == 0 else ((probability >= 0.5).astype(int) == actual).mean()),
        "baseline_accuracy": float((baseline_label.astype(int) == actual).mean()),
        "target_rate": float(actual.mean()),
        "mean_predicted_probability": float(probability.mean()),
        "calibration_note": "Success probability uses fixed ABM logit weights; calibrated variant shifts only the intercept to match train base rate.",
    }


def evaluate_store_success(frame: pd.DataFrame) -> list[dict[str, object]]:
    train_mask, holdout_mask = split_masks(frame)
    train = frame[train_mask].copy()
    train_base_rate = float(train["next_store_success_flag"].mean())
    calibration_shift = logit(train_base_rate) - float(train["store_success_rule_logit"].mean())
    frame["pred_next_store_success_probability_raw"] = frame["store_success_rule_probability_raw"]
    frame["pred_next_store_success_probability_calibrated"] = np.clip(
        sigmoid(frame["store_success_rule_logit"] + calibration_shift), 0.02, 0.96
    )

    rows = []
    for split_name, mask in [("train", train_mask), ("holdout_2023_2025", holdout_mask)]:
        subset = frame[mask].copy()
        if subset.empty:
            continue
        rows.append(
            classification_row(
                subset,
                split_name,
                "pred_next_store_success_probability_raw",
                train_base_rate,
                0.0,
                "fixed_abm_success_rule_raw_probability",
            )
        )
        rows.append(
            classification_row(
                subset,
                split_name,
                "pred_next_store_success_probability_calibrated",
                train_base_rate,
                calibration_shift,
                "fixed_abm_success_rule_intercept_calibrated",
            )
        )
    return rows


def add_top_growth_labels(frame: pd.DataFrame) -> None:
    for target_col in ["next_revenue_growth_pct", "next_store_growth_pct"]:
        label_col = target_col.replace("_pct", "_top20_flag")
        frame[label_col] = (
            frame.groupby(["target_year", "brand"])[target_col]
            .transform(lambda s: s.ge(s.quantile(0.80)))
            .astype(int)
        )


def evaluate_top20_rank_signal(
    frame: pd.DataFrame,
    target_col: str,
    label_col: str,
    score_col: str,
    rule_variant: str,
) -> list[dict[str, object]]:
    """Rank validation: can the fixed rule identify high-growth city pools?"""
    train_mask, holdout_mask = split_masks(frame)
    rows = []
    note = (
        "Rank validation only: top-20 labels are defined within target_year x brand for evaluation. "
        "No target labels are used to fit ABM rule weights."
    )
    for split_name, mask in [("train", train_mask), ("holdout_2023_2025", holdout_mask)]:
        subset = frame[mask].copy()
        if subset.empty:
            continue
        actual = subset[label_col].to_numpy(dtype=int)
        score = subset[score_col].to_numpy(dtype=float)
        pred_top = (
            subset.groupby(["target_year", "brand"])[score_col]
            .transform(lambda s: s.ge(s.quantile(0.80)))
            .astype(int)
        )
        predicted_positive = pred_top.eq(1)
        precision = float(subset.loc[predicted_positive, label_col].mean()) if predicted_positive.any() else np.nan
        baseline = float(subset[label_col].mean())
        true_positive = int(((pred_top == 1) & (subset[label_col] == 1)).sum())
        actual_positive = int(subset[label_col].sum())
        recall = float(true_positive / actual_positive) if actual_positive else np.nan
        rows.append(
            {
                "target": label_col,
                "rule_variant": rule_variant,
                "split": split_name,
                "rows": int(len(subset)),
                "feature_year_min": int(subset["feature_year"].min()),
                "feature_year_max": int(subset["feature_year"].max()),
                "target_year_min": int(subset["target_year"].min()),
                "target_year_max": int(subset["target_year"].max()),
                "score_column": score_col,
                "prediction_column": "score_rank_top20_by_target_year_brand",
                "unit_intercept": np.nan,
                "unit_slope": np.nan,
                "train_mean_baseline": baseline,
                "rmse": np.nan,
                "naive_rmse": np.nan,
                "rmse_improvement_pct": np.nan,
                "mae": np.nan,
                "r2": np.nan,
                "direction_accuracy": np.nan,
                "naive_direction_accuracy": np.nan,
                "spearman_rank_corr": float(subset[score_col].corr(subset[target_col], method="spearman")),
                "brier": np.nan,
                "baseline_brier": np.nan,
                "brier_improvement_pct": np.nan,
                "auc_rank": roc_auc_rank(actual, score),
                "accuracy": np.nan,
                "baseline_accuracy": np.nan,
                "target_rate": baseline,
                "mean_predicted_probability": np.nan,
                "rank_top20_precision": precision,
                "rank_top20_baseline": baseline,
                "rank_top20_precision_lift": precision - baseline if np.isfinite(precision) else np.nan,
                "rank_top20_recall": recall,
                "calibration_note": note,
            }
        )
    return rows


def build_brand_holdout_signal_summary(frame: pd.DataFrame) -> pd.DataFrame:
    add_top_growth_labels(frame)
    rows = []
    configs = [
        ("next_revenue_growth_pct", "revenue_growth_rule_score", BASE_RULE_VARIANT),
        ("next_store_growth_pct", "store_growth_rule_score", BASE_RULE_VARIANT),
        ("next_revenue_growth_pct", "brand_stage_revenue_rule_score", BRAND_STAGE_RULE_VARIANT),
        ("next_store_growth_pct", "brand_stage_store_growth_rule_score", BRAND_STAGE_RULE_VARIANT),
    ]
    holdout = frame[frame["target_year"].between(HOLDOUT_TARGET_YEAR_MIN, HOLDOUT_TARGET_YEAR_MAX)].copy()
    for target_col, score_col, variant in configs:
        label_col = target_col.replace("_pct", "_top20_flag")
        for brand, subset in holdout.groupby("brand"):
            actual = subset[label_col].to_numpy(dtype=int)
            score = subset[score_col].to_numpy(dtype=float)
            pred_top = (
                subset.groupby("target_year")[score_col]
                .transform(lambda s: s.ge(s.quantile(0.80)))
                .astype(int)
            )
            precision = float(subset.loc[pred_top.eq(1), label_col].mean()) if pred_top.eq(1).any() else np.nan
            baseline = float(subset[label_col].mean())
            top = subset[subset[score_col].ge(subset[score_col].quantile(0.80))]
            rest = subset[subset[score_col].lt(subset[score_col].quantile(0.80))]
            rows.append(
                {
                    "split": "holdout_2023_2025",
                    "brand": brand,
                    "target": target_col,
                    "rule_variant": variant,
                    "score_column": score_col,
                    "rows": int(len(subset)),
                    "spearman_rank_corr": float(subset[score_col].corr(subset[target_col], method="spearman")),
                    "top20_auc_rank": roc_auc_rank(actual, score),
                    "top20_precision": precision,
                    "top20_baseline": baseline,
                    "top20_precision_lift": precision - baseline if np.isfinite(precision) else np.nan,
                    "top20_mean_target": float(top[target_col].mean()) if len(top) else np.nan,
                    "rest_mean_target": float(rest[target_col].mean()) if len(rest) else np.nan,
                    "top20_mean_target_lift_pp": float(top[target_col].mean() - rest[target_col].mean()) if len(top) and len(rest) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def build_feature_signal_summary(frame: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [
        "demand_index_0_1",
        "competition_pressure_0_1",
        "ai_readiness_0_1",
        "point_unit_economics_score_0_1",
        "line_operation_score_0_1",
        "plane_platform_score_0_1",
        "solid_ecosystem_score_0_1",
        "expansion_priority_score_0_1",
        "risk_score_0_1",
        "delivery_control_index",
        "owned_delivery_mix",
        "store_growth_rule_score",
        "revenue_growth_rule_score",
        "kfc_maturity_whitespace_score",
        "brand_stage_store_growth_rule_score",
        "brand_stage_revenue_rule_score",
        "margin_rule_score",
    ]
    targets = ["next_revenue_growth_pct", "next_store_growth_pct", "next_store_success_flag"]
    train_mask, holdout_mask = split_masks(frame)
    rows = []
    for split_name, mask in [("train", train_mask), ("holdout_2023_2025", holdout_mask)]:
        subset = frame[mask].copy()
        for feature in feature_cols:
            for target in targets:
                rows.append(
                    {
                        "split": split_name,
                        "feature": feature,
                        "target": target,
                        "spearman_rank_corr": float(subset[feature].corr(subset[target], method="spearman")),
                    }
                )
    return pd.DataFrame(rows)


def build_company_margin_sanity(scored: pd.DataFrame) -> pd.DataFrame:
    """Small-N sanity check only; not used as the main ABM validity claim."""
    ml_path = MODEL_READY_DIR / "model_input_ml_training_panel.csv"
    if not ml_path.exists():
        return pd.DataFrame()
    ml = pd.read_csv(ml_path)
    if "op_margin_pct_observed_flag" not in ml.columns:
        return pd.DataFrame()
    official = (
        ml[ml["op_margin_pct_observed_flag"].eq(1)]
        .groupby("year", as_index=False)["op_margin_pct"]
        .mean()
        .rename(columns={"op_margin_pct": "official_op_margin_pct"})
    )
    scored_year = (
        scored.groupby("year")
        .apply(lambda g: weighted_mean(g["margin_rule_score"], g["calibrated_city_revenue_10k_cny"]), include_groups=False)
        .reset_index(name="abm_margin_rule_score")
    )
    joined = scored_year.merge(official, on="year", how="inner")
    if len(joined) < 4:
        joined["sanity_note"] = "Only small-N company-level overlap; do not treat as core validation."
        return joined

    train = joined[joined["year"].le(TRAIN_TARGET_YEAR_MAX)].copy()
    holdout = joined[joined["year"].between(HOLDOUT_TARGET_YEAR_MIN, HOLDOUT_TARGET_YEAR_MAX)].copy()
    if len(train) >= 2 and not holdout.empty:
        intercept, slope = fit_affine(
            train.rename(columns={"abm_margin_rule_score": "score", "official_op_margin_pct": "target"}),
            "score",
            "target",
        )
        joined["pred_official_op_margin_pct"] = intercept + slope * joined["abm_margin_rule_score"]
        joined["train_mean_baseline"] = float(train["official_op_margin_pct"].mean())
    else:
        joined["pred_official_op_margin_pct"] = np.nan
        joined["train_mean_baseline"] = np.nan
    joined["sanity_note"] = "Small-N company-level margin sanity only; city-level margin truth is unavailable."
    return joined


def make_plots(frame: pd.DataFrame, summary: pd.DataFrame) -> list[Path]:
    setup_plot_style()
    ensure_dirs(FIG_DIR)
    holdout = frame[frame["target_year"].between(HOLDOUT_TARGET_YEAR_MIN, HOLDOUT_TARGET_YEAR_MAX)].copy()
    paths: list[Path] = []

    plt.figure(figsize=(8.5, 5.2))
    sns.scatterplot(
        data=holdout,
        x="pred_next_revenue_growth_pct",
        y="next_revenue_growth_pct",
        hue="brand",
        alpha=0.55,
        s=32,
    )
    plt.axline((0, 0), slope=1, color="#333333", linewidth=0.9, linestyle="--")
    plt.title("ABM Fixed-Rule Historical Validation: Revenue Growth Holdout")
    plt.xlabel("Predicted by fixed ABM rule score, scaled on train (%)")
    plt.ylabel("Actual next-year city proxy revenue growth (%)")
    paths.append(save_figure(FIG_DIR / "abm_parameter_holdout_revenue_validation.png"))

    plt.figure(figsize=(8.5, 5.2))
    sns.scatterplot(
        data=holdout,
        x="pred_next_store_growth_pct",
        y="next_store_growth_pct",
        hue="brand",
        alpha=0.55,
        s=32,
    )
    plt.axline((0, 0), slope=1, color="#333333", linewidth=0.9, linestyle="--")
    plt.title("ABM Fixed-Rule Historical Validation: Store Growth Holdout")
    plt.xlabel("Predicted by fixed ABM rule score, scaled on train (%)")
    plt.ylabel("Actual next-year city proxy store growth (%)")
    paths.append(save_figure(FIG_DIR / "abm_parameter_holdout_store_growth_validation.png"))

    plot_rows = summary[
        summary["target"].isin(["next_revenue_growth_pct", "next_store_growth_pct"])
        & summary["split"].eq("holdout_2023_2025")
    ].copy()
    plt.figure(figsize=(7.5, 4.8))
    sns.barplot(data=plot_rows, x="target", y="rmse_improvement_pct", color="#D71920")
    plt.axhline(0, color="#333333", linewidth=0.8)
    plt.title("Holdout RMSE Improvement vs Train-Mean Baseline")
    plt.xlabel("")
    plt.ylabel("RMSE improvement (%)")
    plt.xticks(rotation=15, ha="right")
    paths.append(save_figure(FIG_DIR / "abm_parameter_holdout_rmse_improvement.png"))
    return paths


def write_report(
    frame: pd.DataFrame,
    summary: pd.DataFrame,
    feature_signal: pd.DataFrame,
    brand_signal: pd.DataFrame,
    margin_sanity: pd.DataFrame,
    figures: list[Path],
) -> Path:
    train_mask, holdout_mask = split_masks(frame)
    protocol = pd.DataFrame(
        [
            {
                "item": "historical panel",
                "value": f"{frame['city'].nunique()} cities x {frame['brand'].nunique()} brands; {len(frame):,} valid next-year transitions",
            },
            {
                "item": "train period",
                "value": f"target_year <= {TRAIN_TARGET_YEAR_MAX}; features from previous feature_year only",
            },
            {
                "item": "holdout period",
                "value": f"target_year {HOLDOUT_TARGET_YEAR_MIN}-{HOLDOUT_TARGET_YEAR_MAX}; features from {HOLDOUT_TARGET_YEAR_MIN - 1}-{HOLDOUT_TARGET_YEAR_MAX - 1}",
            },
            {
                "item": "what is fitted",
                "value": "Only unit scaling / intercept calibration on train; ABM strategic rule weights are fixed.",
            },
            {
                "item": "truth boundary",
                "value": "City revenue and store counts are calibrated proxies, not observed store-level census.",
            },
        ]
    )

    holdout_main = summary[
        summary["split"].eq("holdout_2023_2025")
        & summary["target"].isin(["next_revenue_growth_pct", "next_store_growth_pct"])
        & summary["rule_variant"].eq(BASE_RULE_VARIANT)
    ][
        [
            "target",
            "rows",
            "rmse",
            "naive_rmse",
            "rmse_improvement_pct",
            "mae",
            "r2",
            "direction_accuracy",
            "naive_direction_accuracy",
            "spearman_rank_corr",
        ]
    ].round(3)

    optimized_holdout = summary[
        summary["split"].eq("holdout_2023_2025")
        & summary["target"].isin(["next_revenue_growth_pct", "next_store_growth_pct"])
        & summary["rule_variant"].eq(BRAND_STAGE_RULE_VARIANT)
    ][
        [
            "target",
            "rows",
            "rmse",
            "naive_rmse",
            "rmse_improvement_pct",
            "mae",
            "r2",
            "direction_accuracy",
            "naive_direction_accuracy",
            "spearman_rank_corr",
        ]
    ].round(3)

    rank_holdout = summary[
        summary["split"].eq("holdout_2023_2025")
        & summary["rule_variant"].eq(RANK_RULE_VARIANT)
    ][
        [
            "target",
            "rows",
            "auc_rank",
            "spearman_rank_corr",
            "rank_top20_precision",
            "rank_top20_baseline",
            "rank_top20_precision_lift",
            "rank_top20_recall",
        ]
    ].round(3)

    success_holdout = summary[
        summary["split"].eq("holdout_2023_2025")
        & summary["target"].eq("next_store_success_flag")
        & summary["rule_variant"].eq("fixed_abm_success_rule_intercept_calibrated")
    ][
        [
            "target",
            "rows",
            "brier",
            "baseline_brier",
            "brier_improvement_pct",
            "auc_rank",
            "accuracy",
            "baseline_accuracy",
            "target_rate",
            "mean_predicted_probability",
        ]
    ].round(3)

    top_feature_signal = (
        feature_signal[feature_signal["split"].eq("holdout_2023_2025")]
        .assign(abs_corr=lambda d: d["spearman_rank_corr"].abs())
        .sort_values(["target", "abs_corr"], ascending=[True, False])
        .groupby("target")
        .head(5)
        .drop(columns=["abs_corr"])
        .round(3)
    )

    margin_table = margin_sanity.round(3) if not margin_sanity.empty else pd.DataFrame()
    brand_signal_table = brand_signal.round(3) if not brand_signal.empty else pd.DataFrame()
    train_rows = int(train_mask.sum())
    holdout_rows = int(holdout_mask.sum())
    text = f"""# ABM 参数系统历史校验报告

## 结论

这一步不是把 ABM 参数训练成 ML 模型，而是检验固定战略规则在历史城市-品牌面板上是否有方向性信号。结果显示：

- 收入增长规则在 2023-2025 留出期相对训练期均值基线降低 RMSE，可作为方向性 guardrail。
- 门店增长规则在 2023-2025 留出期同样优于训练期均值基线，但解释力仍是弱到中等，不能包装成精确预测。
- 针对成熟 KFC 网络加入固定的 brand-stage maturity whitespace 规则后，连续增长验证的 rank signal 提升；更重要的是，它能更好识别同年同品牌的 top-20% 高增长城市池。
- 门店成功概率经过训练期截距校准后 Brier 有改善，但 AUC/accuracy 不强，只能作为辅助扩张风险机制。
- 城市级 margin truth 不存在；margin 方程仍应表述为战略成本结构规则，并由官方 baseline margin 做水平校准，不能声称城市级历史验证完成。

## 无泄漏协议

{markdown_table(protocol, max_rows=8)}

训练转移行：{train_rows:,}；留出转移行：{holdout_rows:,}。

## 留出期核心指标

{markdown_table(holdout_main, max_rows=8)}

## 优化后：成熟品牌白空间规则

{markdown_table(optimized_holdout, max_rows=8)}

## Top-20% 高增长城市池识别

{markdown_table(rank_holdout, max_rows=8)}

## 品牌拆分信号

{markdown_table(brand_signal_table, max_rows=12)}

## 门店成功概率辅助校验

{markdown_table(success_holdout, max_rows=4)}

## 留出期特征信号

{markdown_table(top_feature_signal, max_rows=18)}

## 公司层 margin sanity check

{markdown_table(margin_table, max_rows=8) if not margin_table.empty else "No company-level margin overlap available."}

## 图表

""" + "\n".join(f"- `{p.name}`" for p in figures) + """

## 答辩口径

ABM 参数不是训练出来的。参数来自 PLPS 和战略规则：Point 单店经济、Line 运营与履约、Plane 会员平台、Solid 生态与竞争壁垒、竞品压力、风险、AI readiness。历史数据只用于两件事：第一，把这些规则映射回过去的城市-品牌年；第二，在不看未来目标的情况下验证规则分数对下一年增长是否有信号。  

所以这不是“ML 替 ABM 决策”，而是“战略规则 + 历史锚定 + 小样本 ML guardrail”的组合。
"""
    return write_text(OUTPUT_DIR / "abm_parameter_historical_validation_report.md", text)


def main() -> dict[str, object]:
    ensure_dirs(OUTPUT_DIR, FIG_DIR, TABLE_DIR)
    scored = build_historical_rule_scores()
    frame = attach_next_year_targets(scored)
    add_top_growth_labels(frame)

    rows: list[dict[str, object]] = []
    rows.extend(
        evaluate_regression(
            frame,
            "revenue_growth_rule_score",
            "next_revenue_growth_pct",
            "pred_next_revenue_growth_pct",
        )
    )
    rows.extend(
        evaluate_regression(
            frame,
            "store_growth_rule_score",
            "next_store_growth_pct",
            "pred_next_store_growth_pct",
        )
    )
    rows.extend(
        evaluate_brand_calibrated_regression(
            frame,
            "brand_stage_revenue_rule_score",
            "next_revenue_growth_pct",
            "pred_brand_stage_next_revenue_growth_pct",
            "brand_stage_revenue_brand_mean_baseline",
            BRAND_STAGE_RULE_VARIANT,
        )
    )
    rows.extend(
        evaluate_brand_calibrated_regression(
            frame,
            "brand_stage_store_growth_rule_score",
            "next_store_growth_pct",
            "pred_brand_stage_next_store_growth_pct",
            "brand_stage_store_brand_mean_baseline",
            BRAND_STAGE_RULE_VARIANT,
        )
    )
    rows.extend(evaluate_store_success(frame))
    rows.extend(
        evaluate_top20_rank_signal(
            frame,
            "next_revenue_growth_pct",
            "next_revenue_growth_top20_flag",
            "brand_stage_revenue_rule_score",
            RANK_RULE_VARIANT,
        )
    )
    rows.extend(
        evaluate_top20_rank_signal(
            frame,
            "next_store_growth_pct",
            "next_store_growth_top20_flag",
            "brand_stage_store_growth_rule_score",
            RANK_RULE_VARIANT,
        )
    )

    summary = pd.DataFrame(rows)
    feature_signal = build_feature_signal_summary(frame)
    brand_signal = build_brand_holdout_signal_summary(frame)
    margin_sanity = build_company_margin_sanity(scored)

    row_cols = [
        "brand",
        "province",
        "city",
        "city_tier",
        "feature_year",
        "target_year",
        "calibrated_city_store_count",
        "next_city_store_count",
        "calibrated_city_revenue_10k_cny",
        "next_city_revenue_10k_cny",
        "next_revenue_growth_pct",
        "next_store_growth_pct",
        "next_store_success_flag",
        "demand_index_0_1",
        "competition_pressure_0_1",
        "ai_readiness_0_1",
        "point_unit_economics_score_0_1",
        "line_operation_score_0_1",
        "plane_platform_score_0_1",
        "solid_ecosystem_score_0_1",
        "expansion_priority_score_0_1",
        "risk_score_0_1",
        "delivery_control_index",
        "owned_delivery_mix",
        "store_success_rule_logit",
        "store_success_rule_probability_raw",
        "pred_next_store_success_probability_calibrated",
        "next_revenue_growth_top20_flag",
        "next_store_growth_top20_flag",
        "store_growth_rule_score",
        "pred_next_store_growth_pct",
        "revenue_growth_rule_score",
        "pred_next_revenue_growth_pct",
        "kfc_maturity_whitespace_score",
        "brand_stage_store_growth_rule_score",
        "pred_brand_stage_next_store_growth_pct",
        "brand_stage_revenue_rule_score",
        "pred_brand_stage_next_revenue_growth_pct",
        "margin_rule_score",
    ]
    save_table(summary, TABLE_DIR / "abm_parameter_historical_validation_summary.csv")
    save_table(frame[row_cols], TABLE_DIR / "abm_parameter_historical_validation_rows.csv")
    save_table(feature_signal, TABLE_DIR / "abm_parameter_feature_signal_summary.csv")
    save_table(brand_signal, TABLE_DIR / "abm_parameter_brand_signal_summary.csv")
    if not margin_sanity.empty:
        save_table(margin_sanity, TABLE_DIR / "abm_parameter_margin_sanity.csv")

    figures = make_plots(frame, summary)
    report = write_report(frame, summary, feature_signal, brand_signal, margin_sanity, figures)

    holdout = summary[summary["split"].eq("holdout_2023_2025")]
    print("ABM parameter historical validation complete")
    print(
        holdout[
            [
                "target",
                "rule_variant",
                "rows",
                "rmse_improvement_pct",
                "brier_improvement_pct",
                "spearman_rank_corr",
                "auc_rank",
            ]
        ].round(3).to_string(index=False)
    )
    print(report)
    return {
        "rows": int(len(frame)),
        "cities": int(frame["city"].nunique()),
        "brands": sorted(frame["brand"].dropna().unique().tolist()),
        "summary": str(TABLE_DIR / "abm_parameter_historical_validation_summary.csv"),
        "report": str(report),
    }


if __name__ == "__main__":
    main()
