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
    weighted_mean,
    write_json,
    write_text,
)


OUTPUT_DIR = MANIFEST_DIR / "ABM"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"


SCENARIOS = {
    "baseline_2026": {
        "label": "Baseline 2026",
        "ai_investment": 0.20,
        "membership_push": 0.00,
        "expansion_speed": 0.80,
        "lower_tier_push": 0.00,
        "pizza_hut_deal": 0.00,
        "price_war": 0.00,
        "delivery_cost_shock": 0.00,
    },
    "ai_store_ops": {
        "label": "AI store ops",
        "ai_investment": 0.48,
        "membership_push": 0.08,
        "expansion_speed": 0.86,
        "lower_tier_push": 0.03,
        "pizza_hut_deal": 0.00,
        "price_war": 0.00,
        "delivery_cost_shock": 0.00,
    },
    "membership_personalization": {
        "label": "Membership personalization",
        "ai_investment": 0.34,
        "membership_push": 0.35,
        "expansion_speed": 0.84,
        "lower_tier_push": 0.00,
        "pizza_hut_deal": 0.00,
        "price_war": 0.00,
        "delivery_cost_shock": 0.00,
    },
    "lower_tier_franchise_expansion": {
        "label": "Lower-tier expansion",
        "ai_investment": 0.26,
        "membership_push": 0.05,
        "expansion_speed": 1.22,
        "lower_tier_push": 0.32,
        "pizza_hut_deal": 0.00,
        "price_war": 0.00,
        "delivery_cost_shock": 0.00,
    },
    "pizza_hut_ownership_close": {
        "label": "Pizza Hut ownership closes",
        "ai_investment": 0.30,
        "membership_push": 0.08,
        "expansion_speed": 0.96,
        "lower_tier_push": 0.06,
        "pizza_hut_deal": 1.00,
        "price_war": 0.00,
        "delivery_cost_shock": 0.00,
    },
    "price_war_stress": {
        "label": "Price-war stress",
        "ai_investment": 0.22,
        "membership_push": 0.02,
        "expansion_speed": 0.58,
        "lower_tier_push": 0.00,
        "pizza_hut_deal": 0.00,
        "price_war": 1.00,
        "delivery_cost_shock": 0.00,
    },
    "delivery_cost_shock": {
        "label": "Delivery-cost shock",
        "ai_investment": 0.24,
        "membership_push": 0.04,
        "expansion_speed": 0.68,
        "lower_tier_push": 0.00,
        "pizza_hut_deal": 0.00,
        "price_war": 0.00,
        "delivery_cost_shock": 1.00,
    },
    "combined_bi_strategy": {
        "label": "Combined BI strategy",
        "ai_investment": 0.58,
        "membership_push": 0.36,
        "expansion_speed": 1.34,
        "lower_tier_push": 0.28,
        "pizza_hut_deal": 0.80,
        "price_war": 0.00,
        "delivery_cost_shock": 0.00,
    },
}


TIER_EXPANSION_MULTIPLIER = {
    "一线": 0.70,
    "新一线": 0.92,
    "二线": 1.05,
    "三线": 1.18,
    "四线": 1.28,
    "五线": 1.38,
}


ZERO_CALIBRATION = {"revenue_growth_offset": 0.0, "margin_offset_pp": 0.0}


def sigmoid(x: pd.Series | np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def prepare_agents() -> pd.DataFrame:
    path = MODEL_READY_DIR / "model_input_abm_city_brand_panel.csv"
    agents = pd.read_csv(path)
    agents["agent_id"] = agents["record_id"]
    agents["current_store_count"] = agents["calibrated_city_store_count"].astype(float)
    agents["current_revenue_10k_cny"] = agents["calibrated_city_revenue_10k_cny"].astype(float)
    agents["current_ai_capability"] = agents["ai_readiness_0_1"].clip(0.0, 1.0)
    agents["tier_multiplier"] = agents["city_tier"].map(TIER_EXPANSION_MULTIPLIER).fillna(1.0)
    agents["brand_scale"] = np.where(agents["brand"].eq("KFC"), 1.55, 0.72)
    agents["base_store_revenue_10k_cny"] = (
        agents["estimated_store_revenue_cny_m_annual"].clip(lower=0.1) * 100.0
    )
    return agents


def load_calibration_targets() -> dict[str, float | str]:
    ml_path = MODEL_READY_DIR / "model_input_ml_training_panel.csv"
    ml = pd.read_csv(ml_path)
    revenue_obs = ml[
        ml["year"].isin([2024, 2025]) & ml["total_revenues_usd_m_observed_flag"].eq(1)
    ].copy()
    annual_revenue = revenue_obs.groupby("year")["total_revenues_usd_m"].sum()
    if {2024, 2025}.issubset(set(annual_revenue.index)):
        target_growth_pct = float((annual_revenue.loc[2025] / annual_revenue.loc[2024] - 1.0) * 100.0)
        growth_note = "2025 observed annual revenue vs 2024 observed annual revenue"
    else:
        target_growth_pct = float(ml["system_sales_growth_pct"].dropna().tail(4).mean())
        growth_note = "fallback: trailing observed system sales growth"

    margin_obs = ml[
        ml["year"].isin([2024, 2025]) & ml["op_margin_pct_observed_flag"].eq(1)
    ].copy()
    target_margin_pct = float(margin_obs.sort_values("period").tail(4)["op_margin_pct"].mean())
    return {
        "target_revenue_growth_pct": target_growth_pct,
        "target_op_margin_pct": target_margin_pct,
        "growth_anchor_note": growth_note,
        "margin_anchor_note": "mean of latest four observed quarters in 2024-2025",
    }


def simulate_strategy(
    base_agents: pd.DataFrame,
    scenario_id: str,
    years: list[int] | None = None,
    random_state: int | None = None,
    modifiers: dict[str, float] | None = None,
    calibration: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if years is None:
        years = [2026, 2027, 2028]
    scenario = SCENARIOS[scenario_id]
    modifiers = modifiers or {}
    calibration = calibration or ZERO_CALIBRATION
    rng = np.random.default_rng(random_state)
    state = base_agents.copy()
    rows = []

    ai_response = modifiers.get("ai_response", 1.0)
    competition_response = modifiers.get("competition_response", 1.0)
    cost_inflation = modifiers.get("cost_inflation", 1.0)
    demand_noise_scale = modifiers.get("demand_noise_scale", 0.0)
    revenue_growth_offset = float(calibration.get("revenue_growth_offset", 0.0))
    margin_offset_pp = float(calibration.get("margin_offset_pp", 0.0))

    for step, year in enumerate(years, start=1):
        stores = state["current_store_count"].clip(lower=0.0)
        ai = state["current_ai_capability"].clip(0.0, 1.0)
        digital_orders_proxy = (
            state["daily_orders_per_store_proxy"].clip(lower=1.0)
            * np.maximum(stores, 1.0)
            * (state["digital_order_share_pct"].fillna(90.0) / 100.0)
        )
        ai_delta = (
            0.012 * np.log1p(digital_orders_proxy) * (1.0 - ai)
            + scenario["ai_investment"] * 0.055 * ai_response * (1.0 - ai)
            - 0.018 * ai
        )
        state["current_ai_capability"] = (ai + ai_delta).clip(0.0, 1.0)
        ai_next = state["current_ai_capability"]

        tier_push = state["tier_multiplier"] * (1.0 + scenario["lower_tier_push"] * (state["tier_multiplier"] - 1.0))
        brand_is_ph = state["brand"].eq("Pizza Hut").astype(float)
        brand_is_kfc = state["brand"].eq("KFC").astype(float)
        deal_boost = scenario["pizza_hut_deal"] * brand_is_ph

        success_z = (
            -1.28
            + 2.15 * state["expansion_priority_score_0_1"]
            + 0.82 * state["point_unit_economics_score_0_1"]
            + 0.72 * state["line_operation_score_0_1"]
            + 0.62 * state["plane_platform_score_0_1"]
            + 0.42 * state["solid_ecosystem_score_0_1"]
            + 0.78 * ai_next
            + 0.18 * scenario["membership_push"]
            + 0.20 * deal_boost
            - 1.55 * state["competition_pressure_0_1"] * competition_response * (1.0 + 0.28 * scenario["price_war"])
            - 0.92 * state["risk_score_0_1"]
            - 0.18 * scenario["delivery_cost_shock"]
        )
        success_probability = sigmoid(success_z).clip(0.02, 0.96)

        market_potential = (
            (0.78 + 0.30 * state["city_population_m"].clip(lower=0.1))
            * tier_push
            * state["brand_scale"]
            * (1.0 + 0.18 * state["demand_index_0_1"])
        )
        expected_new_stores = (
            market_potential
            * scenario["expansion_speed"]
            * success_probability
            * (1.0 + 0.08 * brand_is_kfc + 0.10 * deal_boost)
        )
        expected_new_stores = np.maximum(expected_new_stores, 0.0)

        brand_base_growth = 0.024 * brand_is_kfc + 0.010 * brand_is_ph
        digital_fit = 0.028 * ai_next * state["plane_platform_score_0_1"]
        membership_fit = 0.018 * scenario["membership_push"] * state["plane_platform_score_0_1"]
        line_efficiency = 0.020 * ai_next * state["line_operation_score_0_1"]
        lower_tier_growth = 0.010 * scenario["lower_tier_push"] * (state["tier_multiplier"] - 1.0).clip(lower=0.0)
        ph_deal_growth = 0.016 * deal_boost
        stress_drag = 0.022 * scenario["price_war"] + 0.014 * scenario["delivery_cost_shock"]
        competition_drag = 0.020 * state["competition_pressure_0_1"] * competition_response
        risk_drag = 0.010 * state["risk_score_0_1"]
        noise = rng.normal(0.0, demand_noise_scale, size=len(state)) if demand_noise_scale > 0 else 0.0
        revenue_growth = (
            brand_base_growth
            + digital_fit
            + membership_fit
            + line_efficiency
            + lower_tier_growth
            + ph_deal_growth
            - stress_drag
            - competition_drag
            - risk_drag
            + noise
            + revenue_growth_offset
        ).clip(-0.12, 0.16)

        new_store_revenue = expected_new_stores * state["base_store_revenue_10k_cny"] * (0.56 + 0.12 * success_probability)
        next_revenue = state["current_revenue_10k_cny"] * (1.0 + revenue_growth) + new_store_revenue

        margin = (
            6.4
            + 3.2 * state["point_unit_economics_score_0_1"]
            + 2.4 * state["line_operation_score_0_1"]
            + 1.7 * state["plane_platform_score_0_1"]
            + 1.8 * ai_next
            + 1.05 * scenario["ai_investment"] * state["line_operation_score_0_1"] * ai_response
            + 0.85 * scenario["membership_push"] * state["plane_platform_score_0_1"]
            + 1.35 * deal_boost
            - 2.7 * state["competition_pressure_0_1"] * competition_response
            - 1.65 * state["risk_score_0_1"]
            - 1.10 * scenario["delivery_cost_shock"] * cost_inflation
            - 0.82 * scenario["price_war"]
            + margin_offset_pp
        ).clip(3.2, 22.0)

        state["current_store_count"] = stores + expected_new_stores
        state["current_revenue_10k_cny"] = next_revenue.clip(lower=0.0)

        result = state[
            [
                "agent_id",
                "brand",
                "province",
                "city",
                "city_tier",
                "current_store_count",
                "current_revenue_10k_cny",
                "current_ai_capability",
                "point_unit_economics_score_0_1",
                "line_operation_score_0_1",
                "plane_platform_score_0_1",
                "solid_ecosystem_score_0_1",
                "competition_pressure_0_1",
                "risk_score_0_1",
            ]
        ].copy()
        result["scenario_id"] = scenario_id
        result["scenario_label"] = scenario["label"]
        result["year"] = year
        result["expected_net_new_stores"] = expected_new_stores
        result["store_success_probability"] = success_probability
        result["revenue_growth_pct"] = revenue_growth * 100.0
        result["op_margin_pct"] = margin
        result["op_profit_10k_cny"] = result["current_revenue_10k_cny"] * margin / 100.0
        rows.append(result)

    agent_results = pd.concat(rows, ignore_index=True)
    summary = summarize_results(agent_results)
    return agent_results, summary


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in results.groupby(["scenario_id", "scenario_label", "year", "brand"], sort=False):
        scenario_id, scenario_label, year, brand = keys
        revenue = group["current_revenue_10k_cny"].sum()
        profit = group["op_profit_10k_cny"].sum()
        stores = group["current_store_count"].sum()
        rows.append(
            {
                "scenario_id": scenario_id,
                "scenario_label": scenario_label,
                "year": int(year),
                "brand": brand,
                "total_revenue_10k_cny": revenue,
                "total_revenue_cny_b": revenue / 100000.0,
                "op_profit_cny_b": profit / 100000.0,
                "op_margin_pct": 100.0 * profit / revenue if revenue > 0 else np.nan,
                "total_store_count": stores,
                "net_new_store_count": group["expected_net_new_stores"].sum(),
                "store_success_rate": weighted_mean(
                    group["store_success_probability"], group["current_store_count"].clip(lower=1.0)
                ),
                "average_ai_capability": weighted_mean(
                    group["current_ai_capability"], group["current_store_count"].clip(lower=1.0)
                ),
                "average_competition_pressure": weighted_mean(
                    group["competition_pressure_0_1"], group["current_store_count"].clip(lower=1.0)
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_company_result(agent_result: pd.DataFrame) -> dict[str, float]:
    weights = agent_result["current_revenue_10k_cny"].clip(lower=1.0)
    revenue = float(agent_result["current_revenue_10k_cny"].sum())
    profit = float(agent_result["op_profit_10k_cny"].sum())
    return {
        "model_revenue_growth_pct": weighted_mean(agent_result["revenue_growth_pct"], weights),
        "model_op_margin_pct": 100.0 * profit / revenue if revenue > 0 else np.nan,
    }


def build_baseline_calibration(base_agents: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    targets = load_calibration_targets()
    raw_result, _ = simulate_strategy(
        base_agents,
        "baseline_2026",
        years=[2026],
        random_state=20260620,
        calibration=ZERO_CALIBRATION,
    )
    raw_metrics = summarize_company_result(raw_result)
    calibration = {
        "revenue_growth_offset": (
            float(targets["target_revenue_growth_pct"]) - raw_metrics["model_revenue_growth_pct"]
        )
        / 100.0,
        "margin_offset_pp": float(targets["target_op_margin_pct"]) - raw_metrics["model_op_margin_pct"],
    }
    calibrated_result, _ = simulate_strategy(
        base_agents,
        "baseline_2026",
        years=[2026],
        random_state=20260620,
        calibration=calibration,
    )
    calibrated_metrics = summarize_company_result(calibrated_result)
    report = pd.DataFrame(
        [
            {
                "calibration_target": "revenue_growth_pct",
                "observed_anchor": float(targets["target_revenue_growth_pct"]),
                "pre_calibration_model": raw_metrics["model_revenue_growth_pct"],
                "post_calibration_model": calibrated_metrics["model_revenue_growth_pct"],
                "offset_applied": calibration["revenue_growth_offset"] * 100.0,
                "anchor_note": targets["growth_anchor_note"],
            },
            {
                "calibration_target": "op_margin_pct",
                "observed_anchor": float(targets["target_op_margin_pct"]),
                "pre_calibration_model": raw_metrics["model_op_margin_pct"],
                "post_calibration_model": calibrated_metrics["model_op_margin_pct"],
                "offset_applied": calibration["margin_offset_pp"],
                "anchor_note": targets["margin_anchor_note"],
            },
        ]
    )
    return calibration, report


def build_strategy_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    terminal = summary[summary["year"].eq(summary["year"].max())].copy()
    baseline = terminal[terminal["scenario_id"].eq("baseline_2026")][
        ["brand", "total_revenue_cny_b", "op_margin_pct", "store_success_rate", "net_new_store_count"]
    ].rename(
        columns={
            "total_revenue_cny_b": "baseline_revenue_cny_b",
            "op_margin_pct": "baseline_op_margin_pct",
            "store_success_rate": "baseline_success_rate",
            "net_new_store_count": "baseline_net_new_store_count",
        }
    )
    merged = terminal.merge(baseline, on="brand", how="left")
    merged["revenue_lift_vs_baseline_pct"] = (
        merged["total_revenue_cny_b"] / merged["baseline_revenue_cny_b"] - 1.0
    ) * 100.0
    merged["op_margin_lift_vs_baseline_pp"] = merged["op_margin_pct"] - merged["baseline_op_margin_pct"]
    merged["success_lift_vs_baseline_pp"] = (
        merged["store_success_rate"] - merged["baseline_success_rate"]
    ) * 100.0
    merged["net_new_store_lift_vs_baseline"] = (
        merged["net_new_store_count"] - merged["baseline_net_new_store_count"]
    )
    merged["strategy_score"] = (
        0.38 * merged["revenue_lift_vs_baseline_pct"].clip(lower=-5, upper=12) / 12.0
        + 0.34 * merged["op_margin_lift_vs_baseline_pp"].clip(lower=-2, upper=4) / 4.0
        + 0.28 * merged["success_lift_vs_baseline_pp"].clip(lower=-5, upper=12) / 12.0
    )
    return merged.sort_values(["brand", "strategy_score"], ascending=[True, False])


def run_sensitivity(base_agents: pd.DataFrame, calibration: dict[str, float]) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(20260620)
    for scenario_id in ["baseline_2026", "combined_bi_strategy", "price_war_stress", "delivery_cost_shock"]:
        for run_id in range(160):
            modifiers = {
                "ai_response": rng.normal(1.0, 0.12),
                "competition_response": rng.normal(1.0, 0.16),
                "cost_inflation": rng.normal(1.0, 0.14),
                "demand_noise_scale": 0.012,
            }
            _, summary = simulate_strategy(
                base_agents,
                scenario_id,
                random_state=int(rng.integers(0, 10_000_000)),
                modifiers=modifiers,
                calibration=calibration,
            )
            terminal = summary[summary["year"].eq(2028)].copy()
            terminal["run_id"] = run_id
            terminal["ai_response"] = modifiers["ai_response"]
            terminal["competition_response"] = modifiers["competition_response"]
            terminal["cost_inflation"] = modifiers["cost_inflation"]
            rows.append(terminal)
    sensitivity = pd.concat(rows, ignore_index=True)
    return sensitivity


def make_plots(summary: pd.DataFrame, comparison: pd.DataFrame, sensitivity: pd.DataFrame, base_agents: pd.DataFrame) -> list[Path]:
    setup_plot_style()
    ensure_dirs(FIG_DIR)
    paths = []

    terminal = summary[summary["year"].eq(2028)].copy()
    order = [
        "baseline_2026",
        "ai_store_ops",
        "membership_personalization",
        "lower_tier_franchise_expansion",
        "pizza_hut_ownership_close",
        "combined_bi_strategy",
        "price_war_stress",
        "delivery_cost_shock",
    ]
    terminal["scenario_id"] = pd.Categorical(terminal["scenario_id"], order, ordered=True)

    plt.figure(figsize=(11, 5.5))
    sns.barplot(data=terminal, x="scenario_id", y="op_margin_pct", hue="brand", palette=["#D71920", "#4B78A8"])
    plt.xticks(rotation=35, ha="right")
    plt.title("ABM-PLPS 2028 Operating Margin by Strategy")
    plt.xlabel("")
    plt.ylabel("Operating margin (%)")
    paths.append(save_figure(FIG_DIR / "abm_2028_margin_by_strategy.png"))

    plt.figure(figsize=(11, 5.5))
    sns.barplot(
        data=comparison[comparison["scenario_id"].ne("baseline_2026")],
        x="scenario_id",
        y="revenue_lift_vs_baseline_pct",
        hue="brand",
        palette=["#D71920", "#4B78A8"],
    )
    plt.axhline(0, color="#333333", linewidth=0.8)
    plt.xticks(rotation=35, ha="right")
    plt.title("ABM-PLPS 2028 Revenue Lift vs Baseline")
    plt.xlabel("")
    plt.ylabel("Revenue lift (%)")
    paths.append(save_figure(FIG_DIR / "abm_2028_revenue_lift_vs_baseline.png"))

    success_matrix = terminal.pivot_table(
        index="scenario_label", columns="brand", values="store_success_rate", aggfunc="mean"
    )
    plt.figure(figsize=(8, 5.5))
    sns.heatmap(success_matrix, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.25, vmax=0.80)
    plt.title("Store Success Probability by Strategy")
    plt.xlabel("")
    plt.ylabel("")
    paths.append(save_figure(FIG_DIR / "abm_store_success_heatmap.png"))

    plps = base_agents.groupby("brand")[
        [
            "point_unit_economics_score_0_1",
            "line_operation_score_0_1",
            "plane_platform_score_0_1",
            "solid_ecosystem_score_0_1",
        ]
    ].mean()
    plps.columns = ["Point", "Line", "Plane", "Solid"]
    plps_long = plps.reset_index().melt(id_vars="brand", var_name="PLPS layer", value_name="score")
    plt.figure(figsize=(8.5, 5.2))
    sns.barplot(data=plps_long, x="PLPS layer", y="score", hue="brand", palette=["#D71920", "#4B78A8"])
    plt.ylim(0, 1)
    plt.title("PLPS Layer Strength from ABM Input")
    plt.xlabel("")
    plt.ylabel("Relative index (0-1)")
    paths.append(save_figure(FIG_DIR / "abm_plps_layer_scores.png"))

    terminal_sens = sensitivity[sensitivity["year"].eq(2028)]
    plt.figure(figsize=(10.5, 5.2))
    sns.boxplot(
        data=terminal_sens[terminal_sens["scenario_id"].isin(["baseline_2026", "combined_bi_strategy", "price_war_stress"])],
        x="scenario_id",
        y="op_margin_pct",
        hue="brand",
        palette=["#D71920", "#4B78A8"],
    )
    plt.xticks(rotation=20, ha="right")
    plt.title("ABM Monte Carlo Sensitivity: 2028 Operating Margin")
    plt.xlabel("")
    plt.ylabel("Operating margin (%)")
    paths.append(save_figure(FIG_DIR / "abm_sensitivity_margin_distribution.png"))

    top_cities = (
        base_agents.sort_values("expansion_priority_score_0_1", ascending=False)
        .head(30)
        .copy()
    )
    top_cities["label"] = top_cities["brand"] + "-" + top_cities["province"] + "-" + top_cities["city"]
    plt.figure(figsize=(10.5, 7.2))
    sns.scatterplot(
        data=top_cities,
        x="competition_pressure_0_1",
        y="expansion_priority_score_0_1",
        size="calibrated_city_store_count",
        hue="brand",
        palette=["#D71920", "#4B78A8"],
        sizes=(50, 500),
        alpha=0.78,
    )
    plt.title("Top City-Brand Expansion Candidates")
    plt.xlabel("Competition pressure (0-1)")
    plt.ylabel("Expansion priority (0-1)")
    paths.append(save_figure(FIG_DIR / "abm_city_expansion_candidates.png"))

    return paths


def write_report(
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    sensitivity: pd.DataFrame,
    calibration_report: pd.DataFrame,
    figures: list[Path],
) -> Path:
    terminal = summary[summary["year"].eq(2028)].copy()
    terminal_rank = comparison[
        [
            "brand",
            "scenario_label",
            "total_revenue_cny_b",
            "op_margin_pct",
            "store_success_rate",
            "revenue_lift_vs_baseline_pct",
            "op_margin_lift_vs_baseline_pp",
            "strategy_score",
        ]
    ].copy()
    terminal_rank = terminal_rank.round(3)
    sens_summary = (
        sensitivity[sensitivity["year"].eq(2028)]
        .groupby(["scenario_label", "brand"])[["op_margin_pct", "total_revenue_cny_b", "store_success_rate"]]
        .quantile([0.1, 0.5, 0.9])
        .reset_index()
        .rename(columns={"level_2": "quantile"})
    )
    text = f"""# ABM-PLPS 实验报告

## 实验定位

本实验把每个城市-品牌行视为一个 `StoreAgent`，用 Point-Line-Plane-Solid 四层分数驱动需求、成本、竞争压力、AI 能力学习和扩张决策。城市级门店与收入仍是模型输入代理变量，不作为真实 census。

## Baseline 校准

先用 2024-2025 官方观察字段把 baseline 的 2026 起点校准到真实公司级增长和 operating margin 附近，再用同一组 offset 跑全部战略情景。这样战略比较不依赖手写外部顺风。

{markdown_table(calibration_report.round(4), max_rows=4)}

## 关键输出

{markdown_table(terminal_rank, max_rows=16)}

## 敏感性检验

下表给出 2028 年核心策略在 AI response、competition response、cost inflation 和 demand noise 下的 10%/50%/90% 分位数。

{markdown_table(sens_summary.round(3), max_rows=24)}

## 可视化文件

""" + "\n".join(f"- `{p.name}`" for p in figures) + """

## 答辩口径

- ABM 的作用不是声明城市级真实门店结果，而是把课程 KSF 变成可交互的因果规则。
- `combined_bi_strategy` 应作为 pitch 主线：AI store ops 提升 Line，membership personalization 强化 Plane，lower-tier expansion 只在成功概率足够高的城市放量。
- `price_war_stress` 与 `delivery_cost_shock` 是防守场景，用于展示策略在外部冲击下的韧性。
"""
    return write_text(OUTPUT_DIR / "abm_experiment_report.md", text)


def main() -> dict[str, str]:
    ensure_dirs(OUTPUT_DIR, FIG_DIR, TABLE_DIR)
    base_agents = prepare_agents()
    calibration, calibration_report = build_baseline_calibration(base_agents)

    all_agent_results = []
    all_summaries = []
    for scenario_id in SCENARIOS:
        result, summary = simulate_strategy(base_agents, scenario_id, calibration=calibration)
        all_agent_results.append(result)
        all_summaries.append(summary)

    agent_results = pd.concat(all_agent_results, ignore_index=True)
    summary = pd.concat(all_summaries, ignore_index=True)
    comparison = build_strategy_comparison(summary)
    sensitivity = run_sensitivity(base_agents, calibration)
    sens_terminal = sensitivity[sensitivity["year"].eq(2028)]
    grp = sens_terminal.groupby(["scenario_id", "scenario_label", "brand"])
    metrics_cols = ["op_margin_pct", "total_revenue_cny_b", "store_success_rate"]
    agg_base = grp[metrics_cols].agg(["mean", "std", "min", "max"]).reset_index()
    agg_base.columns = [
        "_".join([str(x) for x in col if str(x)]) if isinstance(col, tuple) else str(col)
        for col in agg_base.columns
    ]
    # Compute P10/P50/P90 and merge into a flat summary table
    q_rows = []
    for (sid, slabel, brand), g in grp:
        row = {"scenario_id": sid, "scenario_label": slabel, "brand": brand}
        for q, label in [(0.1, "p10"), (0.5, "p50"), (0.9, "p90")]:
            for col in metrics_cols:
                row[f"{col}_{label}"] = float(g[col].quantile(q))
        q_rows.append(row)
    q_df = pd.DataFrame(q_rows)
    sensitivity_summary = agg_base.merge(q_df, on=["scenario_id", "scenario_label", "brand"], how="left")

    save_table(agent_results, TABLE_DIR / "abm_city_brand_agent_results.csv")
    save_table(calibration_report, TABLE_DIR / "abm_calibration_report.csv")
    save_table(summary, TABLE_DIR / "abm_strategy_yearly_summary.csv")
    save_table(comparison, TABLE_DIR / "abm_2028_strategy_comparison.csv")
    save_table(sensitivity, TABLE_DIR / "abm_monte_carlo_runs.csv")
    save_table(sensitivity_summary, TABLE_DIR / "abm_monte_carlo_summary.csv")

    figures = make_plots(summary, comparison, sensitivity, base_agents)
    report = write_report(summary, comparison, sensitivity, calibration_report, figures)
    meta = {
        "module": "ABM-PLPS",
        "input_rows": int(len(base_agents)),
        "agent_result_rows": int(len(agent_results)),
        "scenarios": list(SCENARIOS.keys()),
        "calibration": calibration,
        "report": str(report),
        "figures": [str(p) for p in figures],
    }
    write_json(OUTPUT_DIR / "abm_run_metadata.json", meta)
    print("ABM-PLPS experiment complete")
    print(f"agent rows={len(agent_results)} summary rows={len(summary)}")
    print(report)
    return meta


if __name__ == "__main__":
    main()
