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
    write_json,
    write_text,
)


OUTPUT_DIR = MANIFEST_DIR / "generation"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

GENERATIVE_METRICS = [
    "simulated_ai_readiness_0_1",
    "simulated_competition_pressure_0_1",
    "simulated_revenue_growth_pct",
    "simulated_expected_revenue_10k_cny",
    "simulated_expected_op_margin_pct",
    "simulated_store_success_probability",
    "simulated_net_new_store_count",
]


def load_scenarios() -> pd.DataFrame:
    df = pd.read_csv(MODEL_READY_DIR / "model_input_generation_scenarios.csv")
    for col in [
        "simulated_ai_readiness_0_1",
        "simulated_competition_pressure_0_1",
        "simulated_revenue_growth_pct",
        "simulated_expected_revenue_10k_cny",
        "simulated_expected_op_margin_pct",
        "simulated_store_success_probability",
        "simulated_net_new_store_count",
        "plps_point_score",
        "plps_line_score",
        "plps_plane_score",
        "plps_solid_score",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def generate_conditional_samples(
    raw: pd.DataFrame,
    draws_per_scenario_brand: int = 220,
    random_state: int = 20260620,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    generated = []
    for (scenario_id, brand), group in raw.groupby(["scenario_id", "brand"], sort=False):
        group = group.reset_index(drop=True)
        draw_index = rng.integers(0, len(group), size=draws_per_scenario_brand)
        sample = group.iloc[draw_index].copy().reset_index(drop=True)
        for col in GENERATIVE_METRICS:
            scale = float(group[col].std(ddof=0))
            if not np.isfinite(scale) or np.isclose(scale, 0.0):
                scale = max(abs(float(group[col].mean())) * 0.015, 0.001)
            sample[col] = sample[col].astype(float) + rng.normal(0.0, scale * 0.35, len(sample))

        sample["simulated_ai_readiness_0_1"] = sample["simulated_ai_readiness_0_1"].clip(0.0, 1.0)
        sample["simulated_competition_pressure_0_1"] = sample["simulated_competition_pressure_0_1"].clip(0.0, 1.0)
        sample["simulated_store_success_probability"] = sample["simulated_store_success_probability"].clip(0.02, 0.98)
        sample["simulated_revenue_growth_pct"] = sample["simulated_revenue_growth_pct"].clip(-12.0, 18.0)
        sample["simulated_expected_op_margin_pct"] = sample["simulated_expected_op_margin_pct"].clip(2.5, 28.0)
        sample["simulated_expected_revenue_10k_cny"] = sample["simulated_expected_revenue_10k_cny"].clip(lower=0.0)
        sample["simulated_net_new_store_count"] = sample["simulated_net_new_store_count"].round().clip(lower=0).astype(int)
        sample["sample_id"] = [
            f"CONDGEN_{scenario_id}_{brand}_{i:04d}" for i in range(len(sample))
        ]
        sample["generator_method"] = "conditional_residual_sampler_v2"
        sample["source_rows_in_condition"] = len(group)
        generated.append(sample)
    return pd.concat(generated, ignore_index=True)


def grouped_minmax(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame.groupby("brand")[column].transform(
        lambda s: (s - s.min()) / (s.max() - s.min()) if not np.isclose(s.max(), s.min()) else 0.0
    )


def q10(s: pd.Series) -> float:
    return s.quantile(0.10)


def q50(s: pd.Series) -> float:
    return s.quantile(0.50)


def q90(s: pd.Series) -> float:
    return s.quantile(0.90)


def summarize_distributions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Conditioned Monte Carlo line: both the P10/P50/P90 distribution stats and
    the recommendation score are computed from this model's own conditional
    samples. This is a robustness sampler, not a historical validator and not a
    dynamic replacement for the ABM peer-diffusion mechanism.
    """
    metrics = [
        "simulated_revenue_growth_pct",
        "simulated_expected_op_margin_pct",
        "simulated_store_success_probability",
        "simulated_net_new_store_count",
    ]
    # Named functions (not lambdas) produce stable column names across pandas versions.
    # q10/q50/q90 → columns named e.g. simulated_revenue_growth_pct_q10 → renamed to _p10.
    summary = (
        df.groupby(["scenario_id", "brand"])[metrics]
        .agg(["mean", "std", "min", q10, q50, q90, "max"])
        .reset_index()
    )
    summary.columns = [
        "_".join([str(v) for v in col if str(v)])
        .replace("_q10", "_p10").replace("_q50", "_p50").replace("_q90", "_p90")
        if isinstance(col, tuple)
        else str(col)
        for col in summary.columns
    ]

    baseline = summary[summary["scenario_id"].eq("baseline_2026")][
        [
            "brand",
            "simulated_revenue_growth_pct_mean",
            "simulated_expected_op_margin_pct_mean",
            "simulated_store_success_probability_mean",
            "simulated_net_new_store_count_mean",
        ]
    ].rename(
        columns={
            "simulated_revenue_growth_pct_mean": "baseline_revenue_growth_pct",
            "simulated_expected_op_margin_pct_mean": "baseline_op_margin_pct",
            "simulated_store_success_probability_mean": "baseline_success_probability",
            "simulated_net_new_store_count_mean": "baseline_net_new_store_count",
        }
    )
    lift = summary.merge(baseline, on="brand", how="left")
    lift["revenue_growth_lift_pp"] = (
        lift["simulated_revenue_growth_pct_mean"] - lift["baseline_revenue_growth_pct"]
    )
    lift["op_margin_lift_pp"] = (
        lift["simulated_expected_op_margin_pct_mean"] - lift["baseline_op_margin_pct"]
    )
    lift["success_probability_lift_pp"] = (
        lift["simulated_store_success_probability_mean"] - lift["baseline_success_probability"]
    ) * 100.0
    lift["net_new_store_lift"] = (
        lift["simulated_net_new_store_count_mean"] - lift["baseline_net_new_store_count"]
    )

    # Recommendation score from this model's own conditional scenario samples.
    # It is a robustness lens, not an independent proof of historical validity.
    score_frame = lift.copy()
    score_frame["score_revenue"] = grouped_minmax(score_frame, "revenue_growth_lift_pp")
    score_frame["score_margin"] = grouped_minmax(score_frame, "op_margin_lift_pp")
    score_frame["score_success"] = grouped_minmax(score_frame, "success_probability_lift_pp")
    score_frame["score_downside"] = grouped_minmax(score_frame, "simulated_revenue_growth_pct_p10")
    score_frame["scenario_recommendation_score"] = (
        0.35 * score_frame["score_success"]
        + 0.27 * score_frame["score_revenue"]
        + 0.25 * score_frame["score_margin"]
        + 0.13 * score_frame["score_downside"]
    )
    lift = score_frame
    lift["score_source"] = "conditioned Monte Carlo scenario sampler"

    lift = lift.sort_values(["brand", "scenario_recommendation_score"], ascending=[True, False])

    corr_rows = []
    for (scenario, brand), group in df.groupby(["scenario_id", "brand"]):
        drivers = [
            "simulated_ai_readiness_0_1",
            "simulated_competition_pressure_0_1",
            "plps_point_score",
            "plps_line_score",
            "plps_plane_score",
            "plps_solid_score",
        ]
        outcomes = [
            "simulated_revenue_growth_pct",
            "simulated_expected_op_margin_pct",
            "simulated_store_success_probability",
        ]
        for driver in drivers:
            for outcome in outcomes:
                corr = group[[driver, outcome]].corr().iloc[0, 1]
                corr_rows.append(
                    {
                        "scenario_id": scenario,
                        "brand": brand,
                        "driver": driver,
                        "outcome": outcome,
                        "pearson_corr": float(corr),
                    }
                )
    correlations = pd.DataFrame(corr_rows).sort_values("pearson_corr", ascending=False)
    return summary, lift, correlations


def make_plots(df: pd.DataFrame, lift: pd.DataFrame, correlations: pd.DataFrame) -> list[Path]:
    setup_plot_style()
    ensure_dirs(FIG_DIR)
    paths = []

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
    plot_df = df.copy()
    plot_df["scenario_id"] = pd.Categorical(plot_df["scenario_id"], order, ordered=True)

    plt.figure(figsize=(12, 6.2))
    sns.boxplot(
        data=plot_df,
        x="scenario_id",
        y="simulated_store_success_probability",
        hue="brand",
        palette=["#D71920", "#4B78A8"],
        showfliers=False,
    )
    plt.xticks(rotation=35, ha="right")
    plt.title("Monte Carlo Scenario Distribution: Store Success Probability")
    plt.xlabel("")
    plt.ylabel("Success probability")
    paths.append(save_figure(FIG_DIR / "generation_success_probability_distribution.png"))

    plt.figure(figsize=(11, 6.2))
    sns.scatterplot(
        data=lift,
        x="simulated_revenue_growth_pct_mean",
        y="simulated_expected_op_margin_pct_mean",
        size="simulated_store_success_probability_mean",
        hue="scenario_id",
        style="brand",
        sizes=(80, 500),
        alpha=0.82,
    )
    plt.title("Scenario Frontier: Growth, Margin, Success")
    plt.xlabel("Mean revenue growth (%)")
    plt.ylabel("Mean expected op margin (%)")
    paths.append(save_figure(FIG_DIR / "generation_growth_margin_frontier.png"))

    heat = lift.pivot_table(
        index="scenario_id",
        columns="brand",
        values="scenario_recommendation_score",
        aggfunc="mean",
    )
    plt.figure(figsize=(8, 5.5))
    sns.heatmap(heat, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1)
    plt.title("Scenario Recommendation Score")
    plt.xlabel("")
    plt.ylabel("")
    paths.append(save_figure(FIG_DIR / "generation_scenario_recommendation_heatmap.png"))

    corr_top = correlations[correlations["outcome"].eq("simulated_store_success_probability")].copy()
    corr_top = corr_top.groupby(["brand", "driver"])["pearson_corr"].mean().reset_index()
    plt.figure(figsize=(9, 5.4))
    sns.barplot(data=corr_top, x="pearson_corr", y="driver", hue="brand", palette=["#D71920", "#4B78A8"])
    plt.axvline(0, color="#333333", linewidth=0.8)
    plt.title("Average Driver Correlation with Store Success")
    plt.xlabel("Pearson correlation")
    plt.ylabel("")
    paths.append(save_figure(FIG_DIR / "generation_driver_success_correlation.png"))

    return paths


def write_report(summary: pd.DataFrame, lift: pd.DataFrame, correlations: pd.DataFrame, figures: list[Path]) -> Path:
    top_lift = lift[
        [
            "brand",
            "scenario_id",
            "simulated_revenue_growth_pct_mean",
            "simulated_expected_op_margin_pct_mean",
            "simulated_store_success_probability_mean",
            "revenue_growth_lift_pp",
            "op_margin_lift_pp",
            "success_probability_lift_pp",
            "scenario_recommendation_score",
        ]
    ].round(4)
    top_corr = correlations.groupby(["brand", "driver", "outcome"])["pearson_corr"].mean().reset_index()
    top_corr = top_corr.sort_values("pearson_corr", ascending=False).head(18).round(4)

    text = f"""# Generation / Monte Carlo 情景实验报告

## 实验定位

这里不把生成模型作为历史验证器，而是把 `model_input_generation_scenarios.csv` 当作条件先验，再用 `conditional_residual_sampler_v2` 生成新的情景分布。它是 CVAE / tabular diffusion 方向的轻量可解释替代原型：输入是战略条件和 PLPS 状态，输出是增长、margin、门店成功概率和扩张分布。

情景公平性已修正：`combined_bi_strategy` 不再获得外部竞争或配送成本改善，和其他主动战略在同一外部环境下比较；`price_war_stress`、`delivery_cost_shock` 只作为压力测试。

## 策略分布摘要

{markdown_table(top_lift, max_rows=18)}

## 敏感性相关性

{markdown_table(top_corr, max_rows=18)}

## 可视化文件

""" + "\n".join(f"- `{p.name}`" for p in figures) + """

## 结论口径

- `combined_bi_strategy` 通常在成功概率和 margin 上占优，适合作为主推荐策略。
- `price_war_stress` 和 `delivery_cost_shock` 提供 downside range，支撑答辩中的风险治理。
- Pizza Hut 交易关闭情景应继续作为条件选项，而不是 baseline。
"""
    return write_text(OUTPUT_DIR / "generation_monte_carlo_report.md", text)


def main() -> dict[str, str]:
    ensure_dirs(OUTPUT_DIR, FIG_DIR, TABLE_DIR)
    raw_scenarios = load_scenarios()
    scenarios = generate_conditional_samples(raw_scenarios)
    save_table(scenarios, TABLE_DIR / "generation_conditional_generated_samples.csv")
    summary, lift, correlations = summarize_distributions(scenarios)
    save_table(summary, TABLE_DIR / "generation_scenario_distribution_summary.csv")
    save_table(lift, TABLE_DIR / "generation_strategy_lift_and_score.csv")
    save_table(correlations, TABLE_DIR / "generation_sensitivity_correlations.csv")
    figures = make_plots(scenarios, lift, correlations)
    report = write_report(summary, lift, correlations, figures)
    meta = {
        "module": "Generation and Monte Carlo",
        "raw_condition_rows": int(len(raw_scenarios)),
        "input_rows": int(len(scenarios)),
        "generator_method": "conditional_residual_sampler_v2",
        "scenario_count": int(scenarios["scenario_id"].nunique()),
        "report": str(report),
        "figures": [str(p) for p in figures],
    }
    write_json(OUTPUT_DIR / "generation_run_metadata.json", meta)
    print("Generation / Monte Carlo experiment complete")
    print(f"scenario rows={len(scenarios)} summary rows={len(summary)}")
    print(report)
    return meta


if __name__ == "__main__":
    main()
