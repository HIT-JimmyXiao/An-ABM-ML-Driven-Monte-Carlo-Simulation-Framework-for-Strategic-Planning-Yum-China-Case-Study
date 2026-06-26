from __future__ import annotations

from datetime import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.experiment_utils import FINAL_DIR, MANIFEST_DIR, ensure_dirs, markdown_table, save_table, write_text


SCRIPTS = [
    SRC_DIR / "ABM" / "run_abm_true.py",
    SRC_DIR / "ABM" / "validate_abm_parameter_system.py",
    SRC_DIR / "ML" / "run_ml_baseline.py",
    SRC_DIR / "generation" / "run_generation_monte_carlo.py",
    SRC_DIR / "generation" / "diagnose_generation_rank_gap.py",
]
DASHBOARD_SCRIPT = SRC_DIR / "dashboard" / "build_sandbox_dashboard.py"
SCRIPT_TIMEOUT_SECONDS = {
    "ABM/run_abm_true.py": 1200,
    "ABM/validate_abm_parameter_system.py": 120,
    "ML/run_ml_baseline.py": 240,
    "generation/run_generation_monte_carlo.py": 180,
    "generation/diagnose_generation_rank_gap.py": 120,
    "dashboard/build_sandbox_dashboard.py": 120,
}


def tail_text(text: str, limit: int = 1600) -> str:
    text = text or ""
    return text[-limit:] if len(text) > limit else text


def text_or_empty(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def safe_print(text: str, stream=None) -> None:
    stream = stream or sys.stdout
    encoding = stream.encoding or "utf-8"
    safe_text = (text or "").encode(encoding, errors="replace").decode(encoding, errors="replace")
    print(safe_text, file=stream)


def script_key(path: Path) -> str:
    return str(path.relative_to(SRC_DIR)).replace("\\", "/")


def script_timeout(path: Path) -> int:
    env_timeout = os.environ.get("EXPERIMENT_SCRIPT_TIMEOUT_SECONDS")
    if env_timeout:
        return int(env_timeout)
    return SCRIPT_TIMEOUT_SECONDS.get(script_key(path), 240)


def run_script(path: Path) -> dict[str, object]:
    print(f"\n=== running {path.name} ===")
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    timeout_seconds = script_timeout(path)
    try:
        proc = subprocess.run(
            [sys.executable, str(path)],
            cwd=str(FINAL_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.perf_counter() - t0, 3)
        stdout = text_or_empty(exc.stdout)
        stderr = text_or_empty(exc.stderr)
        if stdout:
            safe_print(stdout)
        timeout_msg = f"Timed out after {timeout_seconds} seconds"
        safe_print(timeout_msg, stream=sys.stderr)
        if stderr:
            safe_print(stderr, stream=sys.stderr)
        return {
            "script": script_key(path),
            "status": "timeout",
            "returncode": -9,
            "started_at": started,
            "elapsed_seconds": elapsed,
            "timeout_seconds": timeout_seconds,
            "stdout_tail": tail_text(stdout),
            "stderr_tail": tail_text((stderr + "\n" + timeout_msg).strip()),
        }
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 3)
        return {
            "script": script_key(path),
            "status": "failed_to_start",
            "returncode": -1,
            "started_at": started,
            "elapsed_seconds": elapsed,
            "timeout_seconds": timeout_seconds,
            "stdout_tail": "",
            "stderr_tail": tail_text(repr(exc)),
        }
    elapsed = round(time.perf_counter() - t0, 3)
    if proc.stdout:
        safe_print(proc.stdout)
    if proc.stderr:
        safe_print(proc.stderr, stream=sys.stderr)
    return {
        "script": script_key(path),
        "status": "ok" if proc.returncode == 0 else "failed",
        "returncode": int(proc.returncode),
        "started_at": started,
        "elapsed_seconds": elapsed,
        "timeout_seconds": timeout_seconds,
        "stdout_tail": tail_text(proc.stdout),
        "stderr_tail": tail_text(proc.stderr),
    }


def build_failure_report(run_status: list[dict[str, object]]) -> Path:
    status_df = pd.DataFrame(run_status)
    failed = status_df[status_df["status"].ne("ok")].copy()
    text = f"""# Experiment Run Failure Report

The experiment pipeline stopped before rebuilding all downstream outputs. Do not treat dashboard files as refreshed for this run unless every row below is `ok`.

## Failed Step

{markdown_table(failed, max_rows=8)}

## Full Status

{markdown_table(status_df, max_rows=12)}

## Recovery

Fix the failed script, then rerun `src/run_all_experiments.py`. The status table is saved at `manifest/experiment_run_status.csv`.
"""
    return write_text(MANIFEST_DIR / "experiment_failure_report.md", text)


def read_outputs() -> dict[str, pd.DataFrame]:
    outputs = {
        "abm": pd.read_csv(MANIFEST_DIR / "ABM" / "tables" / "abm_2028_strategy_comparison.csv"),
        "abm_validation": pd.read_csv(MANIFEST_DIR / "ABM" / "tables" / "abm_parameter_historical_validation_summary.csv"),
        "ml": pd.read_csv(MANIFEST_DIR / "ML" / "tables" / "ml_validation_metrics.csv"),
        "generation": pd.read_csv(MANIFEST_DIR / "generation" / "tables" / "generation_strategy_lift_and_score.csv"),
    }
    rank_gap_path = MANIFEST_DIR / "generation" / "tables" / "generation_peer_diffusion_rank_summary.csv"
    outputs["rank_gap"] = pd.read_csv(rank_gap_path) if rank_gap_path.exists() else pd.DataFrame()
    return outputs


def build_agent_trace(outputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    abm = outputs["abm"]
    abm_validation = outputs["abm_validation"]
    ml = outputs["ml"]
    generation = outputs["generation"]
    rank_gap = outputs.get("rank_gap", pd.DataFrame())
    optimized_abm_variant = "fixed_abm_brand_stage_maturity_whitespace_brand_calibrated"
    rank_abm_variant = "fixed_abm_brand_stage_maturity_whitespace_rank_top20"
    best_abm = (
        abm[abm["scenario_id"].ne("baseline_2026")]
        .sort_values(["brand", "strategy_score"], ascending=[True, False])
        .groupby("brand")
        .head(1)
    )
    best_ml = ml.sort_values(["target", "rmse", "mae"]).groupby("target").head(1)
    best_generation = (
        generation[generation["scenario_id"].ne("baseline_2026")]
        .sort_values(["brand", "scenario_recommendation_score"], ascending=[True, False])
        .groupby("brand")
        .head(1)
    )
    abm_holdout = abm_validation[
        abm_validation["split"].eq("holdout_2023_2025")
        & abm_validation["target"].isin(["next_revenue_growth_pct", "next_store_growth_pct"])
        & abm_validation["rule_variant"].eq(optimized_abm_variant)
    ].copy()
    if abm_holdout.empty:
        abm_holdout = abm_validation[
            abm_validation["split"].eq("holdout_2023_2025")
            & abm_validation["target"].isin(["next_revenue_growth_pct", "next_store_growth_pct"])
        ].copy()
    abm_rank_holdout = abm_validation[
        abm_validation["split"].eq("holdout_2023_2025")
        & abm_validation["rule_variant"].eq(rank_abm_variant)
    ].copy()
    rows = [
        {
            "agent": "Data Agent",
            "input": "model_ready CSV files and gap/fill report",
            "action": "checked model-ready inputs and truth-level boundaries",
            "output": "True ABM 400 city-brand agents + 200 competitors + 200 consumer pools + 1 government, ML 29 rows, generation 9600 rows",
        },
        {
            "agent": "KSF Agent",
            "input": "PLPS theory and mid-term KSFs",
            "action": "mapped Point-Line-Plane-Solid layers to model variables",
            "output": "unit economics, operation, platform and ecosystem scores",
        },
        {
            "agent": "Simulation Agent",
            "input": "True Mesa city-brand agents, consumer pools, competitor archetypes, owned-delivery control and government shocks",
            "action": "ran 2026-2028 macro-emergence simulation and repeated sensitivity checks",
            "output": "; ".join(
                f"{r.brand}: {r.scenario_label} score={r.strategy_score:.3f}"
                for r in best_abm.itertuples()
            ),
        },
        {
            "agent": "ABM Rule Validation Agent",
            "input": "2010-2025 city-brand-year historical proxy panel",
            "action": "replayed fixed PLPS / competition / delivery / mature-brand whitespace rules with no future targets and checked 2023-2025 directional/rank holdout signal, not point forecasting",
            "output": "; ".join(
                f"{r.target}: RMSE improvement={r.rmse_improvement_pct:.1f}%, Spearman={r.spearman_rank_corr:.2f}"
                for r in abm_holdout.itertuples()
            )
            + (
                "; rank top20 "
                + "; ".join(
                    f"{r.target}: AUC={r.auc_rank:.2f}, precision={r.rank_top20_precision:.1%}/{r.rank_top20_baseline:.1%}"
                    for r in abm_rank_holdout.itertuples()
                )
                if not abm_rank_holdout.empty
                else ""
            ),
        },
        {
            "agent": "Validation Agent",
            "input": "official observed ML targets",
            "action": "ran rolling small-sample backtests and assigned validity tiers",
            "output": "; ".join(
                f"{r.target}: {r.model} {getattr(r, 'validity_tier', '')} rmse={r.rmse:.3f}"
                for r in best_ml.itertuples()
            ),
        },
        {
            "agent": "Scenario Agent",
            "input": "conditional Monte Carlo samples",
            "action": "estimated upside/downside distributions",
            "output": "; ".join(
                f"{r.brand}: {r.scenario_id} score={r.scenario_recommendation_score:.3f}"
                for r in best_generation.itertuples()
            ),
        },
        {
            "agent": "Rank Gap Diagnostic Agent",
            "input": "ABM ranks, conditioned Monte Carlo ranks and ABM-style peer diffusion sensitivity",
            "action": "tested whether KFC lower-tier rank gap closes under conservative same-tier diffusion weights",
            "output": (
                "KFC lower-tier reaches Generation #2 only at peer diffusion weight "
                f"{rank_gap[rank_gap['kfc_lower_tier_rank'].le(2)].iloc[0].peer_diffusion_weight:.1f}"
                if not rank_gap.empty and not rank_gap[rank_gap["kfc_lower_tier_rank"].le(2)].empty
                else "KFC lower-tier rank gap does not close under tested peer diffusion weights"
            ),
        },
        {
            "agent": "Strategy Agent",
            "input": "ABM, ML and Monte Carlo outputs",
            "action": "selected pitch-ready strategic priorities",
            "output": "combined BI strategy as main line; stress scenarios as defense; Pizza Hut deal as conditional option",
        },
        {
            "agent": "Defense Agent",
            "input": "gap/fill report and validation metrics",
            "action": "separated observed validation targets from proxy scenario inputs",
            "output": "validity uses official observed flags; city-level data remains scenario input only",
        },
    ]
    return pd.DataFrame(rows)


def build_summary_report(outputs: dict[str, pd.DataFrame], agent_trace: pd.DataFrame) -> Path:
    abm = outputs["abm"]
    abm_validation = outputs["abm_validation"]
    ml = outputs["ml"]
    generation = outputs["generation"]
    rank_gap = outputs.get("rank_gap", pd.DataFrame())
    optimized_abm_variant = "fixed_abm_brand_stage_maturity_whitespace_brand_calibrated"
    rank_abm_variant = "fixed_abm_brand_stage_maturity_whitespace_rank_top20"

    abm_top = (
        abm[abm["scenario_id"].ne("baseline_2026")]
        .sort_values(["brand", "strategy_score"], ascending=[True, False])
        .groupby("brand")
        .head(3)
        [
            [
                "brand",
                "scenario_label",
                "total_revenue_cny_b",
                "op_margin_pct",
                "store_success_rate",
                "revenue_lift_vs_baseline_pct",
                "op_margin_lift_vs_baseline_pp",
                "avg_delivery_control_index",
                "avg_owned_delivery_mix",
                "strategy_score",
            ]
        ]
        .round(3)
    )
    ml_best = (
        ml.sort_values(["target", "rmse", "mae"])
        .groupby("target")
        .head(1)[
            [
                "target",
                "model",
                "validity_tier",
                "n_predictions",
                "observed_rows",
                "rmse",
                "naive_rmse",
                "mae",
                "direction_accuracy",
            ]
        ]
        .round(3)
    )
    abm_hist_holdout = (
        abm_validation[
            abm_validation["split"].eq("holdout_2023_2025")
            & (
                (
                    abm_validation["target"].isin(["next_revenue_growth_pct", "next_store_growth_pct"])
                    & abm_validation["rule_variant"].eq(optimized_abm_variant)
                )
                | (
                    abm_validation["target"].str.contains("top20", na=False)
                    & abm_validation["rule_variant"].eq(rank_abm_variant)
                )
                | (
                    abm_validation["target"].eq("next_store_success_flag")
                    & abm_validation["rule_variant"].eq("fixed_abm_success_rule_intercept_calibrated")
                )
            )
        ][
            [
                "target",
                "rule_variant",
                "rows",
                "rmse",
                "naive_rmse",
                "rmse_improvement_pct",
                "brier",
                "baseline_brier",
                "brier_improvement_pct",
                "spearman_rank_corr",
                "auc_rank",
                "rank_top20_precision",
                "rank_top20_baseline",
                "rank_top20_precision_lift",
            ]
        ]
        .round(3)
    )
    abm_hist_holdout = abm_hist_holdout.where(pd.notna(abm_hist_holdout), "")
    generation_top = (
        generation[generation["scenario_id"].ne("baseline_2026")]
        .sort_values(["brand", "scenario_recommendation_score"], ascending=[True, False])
        .groupby("brand")
        .head(3)
        [
            [
                "brand",
                "scenario_id",
                "simulated_revenue_growth_pct_mean",
                "simulated_expected_op_margin_pct_mean",
                "simulated_store_success_probability_mean",
                "revenue_growth_lift_pp",
                "op_margin_lift_pp",
                "scenario_recommendation_score",
            ]
        ]
        .round(3)
    )
    rank_gap_summary = (
        rank_gap[
            [
                "peer_diffusion_weight",
                "avg_abs_rank_gap_vs_abm",
                "max_abs_rank_gap_vs_abm",
                "kfc_lower_tier_rank",
                "kfc_lower_tier_score",
                "kfc_membership_rank",
                "kfc_membership_score",
            ]
        ]
        .round(3)
        if not rank_gap.empty
        else pd.DataFrame()
    )

    text = f"""# Final Experiment Summary

## What Was Run

- True Mesa ABM-PLPS: 400 city-brand agents + 200 competitor agents + 200 consumer-pool agents + government shock agent, 8 strategy scenarios, 2026-2028 dynamics, repeated sensitivity checks.
- ML baseline: rolling/expanding small-sample validation on official observed targets, with validity tiers rather than overclaimed prediction accuracy.
- Generation / Monte Carlo: conditional scenario distributions for upside/downside pitch support.
- Rank gap diagnostic: peer-diffusion sensitivity test for the ABM-vs-Generation KFC lower-tier divergence.
- AI agent pipeline prototype: Data -> KSF -> Simulation -> Validation -> Scenario -> Rank Gap Diagnostic -> Strategy -> Defense trace.

## ABM Strategy Ranking

Local note: `total_revenue_cny_b` is a city-store simulation proxy, not an official financial forecast. Use lift%, margin lift and strategy score for pitch claims.

{markdown_table(abm_top, max_rows=8)}

## ABM Parameter Historical Validation

{markdown_table(abm_hist_holdout, max_rows=8)}

## ML Validation Best Models

{markdown_table(ml_best, max_rows=8)}

## Monte Carlo Scenario Ranking

{markdown_table(generation_top, max_rows=8)}

## ABM vs Generation Rank Gap Diagnostic

{markdown_table(rank_gap_summary, max_rows=12)}

## Agent Pipeline Trace

{markdown_table(agent_trace, max_rows=10)}

## Deliverables

- `manifest/ABM/abm_experiment_report.md`
- `manifest/ABM/tables/abm_true_emergence_metrics.csv`
- `manifest/ML/ml_baseline_report.md`
- `manifest/generation/generation_monte_carlo_report.md`
- `manifest/generation/generation_abm_rank_gap_diagnostic.md`
- `manifest/ai_agent_pipeline_report.md`
- `manifest/pitch_visual_index.html`
- `manifest/dashboard/sandbox_data.js`

## Use Boundary

ABM parameters are fixed strategic rules, not ML-trained coefficients. Historical ABM validation only checks directional signal on calibrated city-brand proxy targets with no future leakage. Historical validity is supported only where the ML rolling backtest earns a usable or strong validity tier on official observed targets. ABM absolute revenue is a simulation proxy; use lift% and ranking rather than treating `total_revenue_cny_b` as an official financial forecast.
"""
    return write_text(MANIFEST_DIR / "experiment_summary.md", text)


def build_agent_report(agent_trace: pd.DataFrame) -> Path:
    text = f"""# AI Agent Pipeline Prototype

This file documents the implemented project-level agent pipeline. It is deterministic and auditable rather than a hidden black-box LLM run.

{markdown_table(agent_trace, max_rows=10)}

## Defense Wording

The ABM agents simulate the business system. The AI-agent pipeline coordinates data checking, KSF mapping, simulation, validation, scenario interpretation, strategy selection and defense preparation.
"""
    return write_text(MANIFEST_DIR / "ai_agent_pipeline_report.md", text)


def build_visual_index() -> Path:
    image_groups = {
        "ABM-PLPS": [
            "ABM/figures/abm_2028_margin_by_strategy.png",
            "ABM/figures/abm_2028_revenue_lift_vs_baseline.png",
            "ABM/figures/abm_store_success_heatmap.png",
            "ABM/figures/abm_plps_layer_scores.png",
            "ABM/figures/abm_sensitivity_margin_distribution.png",
            "ABM/figures/abm_city_expansion_candidates.png",
        ],
        "ML Validity": [
            "ML/figures/ml_rolling_actual_vs_predicted.png",
            "ML/figures/ml_backtest_rmse.png",
            "ML/figures/ml_observed_data_coverage.png",
            "ML/figures/ml_feature_importance.png",
        ],
        "Generation / Monte Carlo": [
            "generation/figures/generation_success_probability_distribution.png",
            "generation/figures/generation_growth_margin_frontier.png",
            "generation/figures/generation_scenario_recommendation_heatmap.png",
            "generation/figures/generation_driver_success_correlation.png",
        ],
    }
    sections = []
    for title, images in image_groups.items():
        cards = "\n".join(
            f'<figure><img src="{img}" alt="{Path(img).stem}"><figcaption>{Path(img).stem}</figcaption></figure>'
            for img in images
        )
        sections.append(f"<section><h2>{title}</h2><div class=\"grid\">{cards}</div></section>")
    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Yum China BI Strategy Experiment Visual Index</title>
  <style>
    :root { --ink:#17202a; --muted:#64748b; --line:#d8dee9; --bg:#f7f9fb; --panel:#ffffff; --red:#d71920; }
    body { margin:0; font-family: Arial, Helvetica, sans-serif; background:var(--bg); color:var(--ink); }
    header { padding:28px 36px 18px; background:#ffffff; border-bottom:1px solid var(--line); }
    h1 { margin:0 0 8px; font-size:26px; }
    p { margin:0; color:var(--muted); line-height:1.5; }
    section { padding:24px 36px; }
    h2 { margin:0 0 16px; font-size:20px; border-left:5px solid var(--red); padding-left:10px; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:18px; }
    figure { margin:0; background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px; }
    img { width:100%; height:auto; display:block; }
    figcaption { margin-top:8px; color:var(--muted); font-size:13px; }
    footer { padding:18px 36px 32px; color:var(--muted); }
  </style>
</head>
<body>
  <header>
    <h1>Yum China / KFC China BI Strategy Experiment Visual Index</h1>
    <p>Static index for pitch-ready ABM, ML validity, and Monte Carlo visuals. Open this file locally after running <code>src/run_all_experiments.py</code>.</p>
  </header>
""" + "\n".join(sections) + """
  <footer>Validity uses official observed targets; city-level simulation data is scenario input only.</footer>
</body>
</html>
"""
    return write_text(MANIFEST_DIR / "pitch_visual_index.html", html)


def main() -> None:
    ensure_dirs(MANIFEST_DIR)
    run_status: list[dict[str, object]] = []
    for script in SCRIPTS:
        status = run_script(script)
        run_status.append(status)
        save_table(pd.DataFrame(run_status), MANIFEST_DIR / "experiment_run_status.csv")
        if status["status"] != "ok":
            report = build_failure_report(run_status)
            safe_print(f"Experiment script failed: {status['script']}. See {report}", stream=sys.stderr)
            raise SystemExit(1)
    outputs = read_outputs()
    agent_trace = build_agent_trace(outputs)
    save_table(agent_trace, MANIFEST_DIR / "ai_agent_pipeline_trace.csv")
    build_agent_report(agent_trace)
    build_summary_report(outputs, agent_trace)
    status = run_script(DASHBOARD_SCRIPT)
    run_status.append(status)
    save_table(pd.DataFrame(run_status), MANIFEST_DIR / "experiment_run_status.csv")
    if status["status"] != "ok":
        report = build_failure_report(run_status)
        safe_print(f"Dashboard script failed: {status['script']}. See {report}", stream=sys.stderr)
        raise SystemExit(1)
    print("\nAll experiments complete.")
    print(MANIFEST_DIR / "experiment_summary.md")
    print(MANIFEST_DIR / "pitch_visual_index.html")


if __name__ == "__main__":
    main()
