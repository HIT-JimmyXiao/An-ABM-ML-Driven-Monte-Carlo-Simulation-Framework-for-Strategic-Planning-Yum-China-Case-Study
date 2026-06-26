from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.experiment_utils import (
    MANIFEST_DIR,
    MODEL_READY_DIR,
    ensure_dirs,
    markdown_table,
    save_table,
    write_text,
)


OUTPUT_DIR = MANIFEST_DIR / "generation"
TABLE_DIR = OUTPUT_DIR / "tables"

WEIGHTS = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 15.0, 20.0]
TIER_EXP_MULT = {"一线": 0.70, "新一线": 0.92, "二线": 1.05, "三线": 1.18, "四线": 1.28, "五线": 1.38}
BRAND_SCALE_NORM = {"KFC": 1.0, "Pizza Hut": 0.72 / 1.55}
METRICS = [
    "simulated_revenue_growth_pct",
    "simulated_expected_op_margin_pct",
    "simulated_store_success_probability",
    "simulated_net_new_store_count",
]


def grouped_minmax(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame.groupby("brand")[column].transform(
        lambda s: (s - s.min()) / (s.max() - s.min()) if not np.isclose(s.max(), s.min()) else 0.0
    )


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    samples = pd.read_csv(TABLE_DIR / "generation_conditional_generated_samples.csv")
    params = pd.read_csv(MODEL_READY_DIR / "model_input_generation_scenario_parameters.csv")
    abm = pd.read_csv(MANIFEST_DIR / "ABM" / "tables" / "abm_2028_strategy_comparison.csv")
    samples = samples.merge(
        params[["scenario_id", "franchise_expansion_delta"]],
        on="scenario_id",
        how="left",
    )
    abm = abm[abm["scenario_id"].ne("baseline_2026")].copy()
    abm["abm_rank"] = abm.groupby("brand")["strategy_score"].rank(ascending=False, method="dense").astype(int)
    return samples, abm[["brand", "scenario_id", "abm_rank", "strategy_score"]]


def add_peer_diffusion_base(samples: pd.DataFrame) -> pd.DataFrame:
    df = samples.copy()
    df["tier_mult"] = df["city_tier"].map(TIER_EXP_MULT).fillna(1.0)
    df["brand_scale_norm"] = df["brand"].map(BRAND_SCALE_NORM).fillna(0.7)
    df["lower_tier_exposure"] = (df["tier_mult"] - 1.0).clip(lower=0.0)
    df["peer_success_signal"] = df.groupby(["scenario_id", "brand", "city_tier"])[
        "simulated_store_success_probability"
    ].transform("mean")
    df["peer_boost_gate"] = ((df["peer_success_signal"] - 0.58) / (0.96 - 0.58)).clip(0.0, 1.0)
    df["peer_diffusion_base"] = (
        df["franchise_expansion_delta"].fillna(0.0)
        * df["lower_tier_exposure"]
        * df["peer_boost_gate"]
        * df["brand_scale_norm"]
        * (0.55 + 0.45 * df["plps_solid_score"].fillna(0.5))
    )
    return df


def apply_peer_diffusion(df: pd.DataFrame, weight: float) -> pd.DataFrame:
    adjusted = df.copy()
    effect = adjusted["peer_diffusion_base"] * weight
    adjusted["simulated_store_success_probability"] = (
        adjusted["simulated_store_success_probability"] + 0.55 * effect
    ).clip(0.02, 0.98)
    adjusted["simulated_revenue_growth_pct"] = (
        adjusted["simulated_revenue_growth_pct"] + 14.0 * effect
    ).clip(-12.0, 18.0)
    adjusted["simulated_expected_op_margin_pct"] = (
        adjusted["simulated_expected_op_margin_pct"]
        + 1.10 * effect
        - 0.20 * effect * adjusted["simulated_competition_pressure_0_1"]
    ).clip(2.5, 28.0)
    adjusted["simulated_net_new_store_count"] = (
        adjusted["simulated_net_new_store_count"]
        + np.rint(8.0 * effect * np.log1p(adjusted["base_store_count"].clip(lower=0)))
    ).clip(lower=0).astype(int)
    return adjusted


def score_generation(frame: pd.DataFrame) -> pd.DataFrame:
    summary = frame.groupby(["scenario_id", "brand"])[METRICS].mean().reset_index()
    baseline = summary[summary["scenario_id"].eq("baseline_2026")][["brand", *METRICS]].rename(
        columns={
            "simulated_revenue_growth_pct": "baseline_revenue_growth_pct",
            "simulated_expected_op_margin_pct": "baseline_op_margin_pct",
            "simulated_store_success_probability": "baseline_success_probability",
            "simulated_net_new_store_count": "baseline_net_new_store_count",
        }
    )
    lift = summary.merge(baseline, on="brand", how="left")
    lift["revenue_growth_lift_pp"] = lift["simulated_revenue_growth_pct"] - lift["baseline_revenue_growth_pct"]
    lift["op_margin_lift_pp"] = lift["simulated_expected_op_margin_pct"] - lift["baseline_op_margin_pct"]
    lift["success_probability_lift_pp"] = (
        lift["simulated_store_success_probability"] - lift["baseline_success_probability"]
    ) * 100.0
    lift["net_new_store_lift"] = lift["simulated_net_new_store_count"] - lift["baseline_net_new_store_count"]
    p10 = (
        frame.groupby(["scenario_id", "brand"])["simulated_revenue_growth_pct"]
        .quantile(0.10)
        .reset_index(name="simulated_revenue_growth_pct_p10")
    )
    lift = lift.merge(p10, on=["scenario_id", "brand"], how="left")
    lift = lift[lift["scenario_id"].ne("baseline_2026")].copy()
    lift["score_revenue"] = grouped_minmax(lift, "revenue_growth_lift_pp")
    lift["score_margin"] = grouped_minmax(lift, "op_margin_lift_pp")
    lift["score_success"] = grouped_minmax(lift, "success_probability_lift_pp")
    lift["score_downside"] = grouped_minmax(lift, "simulated_revenue_growth_pct_p10")
    lift["scenario_recommendation_score"] = (
        0.35 * lift["score_success"]
        + 0.27 * lift["score_revenue"]
        + 0.25 * lift["score_margin"]
        + 0.13 * lift["score_downside"]
    )
    lift["generation_rank"] = (
        lift.groupby("brand")["scenario_recommendation_score"].rank(ascending=False, method="dense").astype(int)
    )
    return lift


def run_sensitivity(samples: pd.DataFrame, abm_ranks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    summary_rows = []
    for weight in WEIGHTS:
        scored = score_generation(apply_peer_diffusion(samples, weight))
        scored["peer_diffusion_weight"] = weight
        scored = scored.merge(abm_ranks, on=["brand", "scenario_id"], how="left")
        scored["rank_gap_vs_abm"] = scored["generation_rank"] - scored["abm_rank"]
        scored["abs_rank_gap_vs_abm"] = scored["rank_gap_vs_abm"].abs()
        rows.append(scored)

        kfc = scored[scored["brand"].eq("KFC")]
        lower = kfc[kfc["scenario_id"].eq("lower_tier_franchise_expansion")].iloc[0]
        combined = kfc[kfc["scenario_id"].eq("combined_bi_strategy")].iloc[0]
        membership = kfc[kfc["scenario_id"].eq("membership_personalization")].iloc[0]
        summary_rows.append(
            {
                "peer_diffusion_weight": weight,
                "avg_abs_rank_gap_vs_abm": float(scored["abs_rank_gap_vs_abm"].mean()),
                "max_abs_rank_gap_vs_abm": int(scored["abs_rank_gap_vs_abm"].max()),
                "kfc_combined_rank": int(combined["generation_rank"]),
                "kfc_lower_tier_rank": int(lower["generation_rank"]),
                "kfc_lower_tier_score": float(lower["scenario_recommendation_score"]),
                "kfc_membership_rank": int(membership["generation_rank"]),
                "kfc_membership_score": float(membership["scenario_recommendation_score"]),
            }
        )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(summary_rows)


def write_report(detail: pd.DataFrame, summary: pd.DataFrame) -> Path:
    base = summary[summary["peer_diffusion_weight"].eq(0.0)].iloc[0]
    moderate = summary[summary["peer_diffusion_weight"].eq(3.0)].iloc[0]
    threshold = summary[summary["kfc_lower_tier_rank"].le(2)].head(1)
    threshold_text = (
        "No tested weight moves KFC lower-tier expansion to #2."
        if threshold.empty
        else f"KFC lower-tier expansion reaches #2 only at weight {threshold.iloc[0]['peer_diffusion_weight']:.1f}."
    )
    kfc_rows = detail[
        detail["brand"].eq("KFC")
        & detail["peer_diffusion_weight"].isin([0.0, 3.0, 15.0])
        & detail["scenario_id"].isin(
            ["combined_bi_strategy", "membership_personalization", "lower_tier_franchise_expansion", "ai_store_ops"]
        )
    ][
        [
            "peer_diffusion_weight",
            "scenario_id",
            "generation_rank",
            "abm_rank",
            "scenario_recommendation_score",
            "revenue_growth_lift_pp",
            "op_margin_lift_pp",
            "success_probability_lift_pp",
        ]
    ].round(3)

    text = f"""# Generation vs ABM Rank Gap Diagnostic

## Purpose

This diagnostic checks whether the KFC `lower_tier_franchise_expansion` rank gap can be closed by adding an ABM-style same-tier franchise diffusion proxy to the conditioned Monte Carlo samples.

The experiment does not overwrite the official Generation output. It is a sensitivity test for whether the rank gap is a missing-mechanism issue or a difference that should be disclosed.

## Peer Diffusion Proxy

For each generated sample, the proxy is:

`franchise_expansion_delta * lower_tier_exposure * same_tier_success_gate * brand_scale * solid_score`

It mirrors the ABM logic where lower-tier expansion is amplified by city tier, same-tier success signals, KFC's larger QSR scale, and ecosystem readiness.

## Result

- At weight 0.0, KFC lower-tier expansion rank is #{int(base['kfc_lower_tier_rank'])}; the average absolute ABM-vs-Generation rank gap is {base['avg_abs_rank_gap_vs_abm']:.2f}.
- At a moderate weight 3.0, KFC lower-tier expansion improves to #{int(moderate['kfc_lower_tier_rank'])}; the average absolute rank gap improves to {moderate['avg_abs_rank_gap_vs_abm']:.2f}.
- {threshold_text}

This means a conservative one-shot Generation adjustment explains part of the gap, but fully forcing #2 would require a very large diffusion multiplier. The cleaner interpretation is to keep the ABM/Generation divergence visible: ABM is the dynamic emergence model; Generation is a conditioned uncertainty sampler.

## KFC Sensitivity Snapshot

{markdown_table(kfc_rows, max_rows=20)}

## Conclusion

Do not tune the official Generation ranking just to match ABM. The project should claim cross-model agreement only for the primary recommendation, `combined_bi_strategy`, and should frame KFC lower-tier expansion as an ABM-emergence option rather than a cross-model second-best recommendation.
"""
    return write_text(OUTPUT_DIR / "generation_abm_rank_gap_diagnostic.md", text)


def main() -> dict[str, str]:
    ensure_dirs(OUTPUT_DIR, TABLE_DIR)
    samples, abm_ranks = load_inputs()
    samples = add_peer_diffusion_base(samples)
    detail, summary = run_sensitivity(samples, abm_ranks)
    save_table(detail, TABLE_DIR / "generation_peer_diffusion_rank_sensitivity.csv")
    save_table(summary, TABLE_DIR / "generation_peer_diffusion_rank_summary.csv")
    report = write_report(detail, summary)
    print("Generation rank-gap diagnostic complete")
    print(report)
    return {"report": str(report)}


if __name__ == "__main__":
    main()
