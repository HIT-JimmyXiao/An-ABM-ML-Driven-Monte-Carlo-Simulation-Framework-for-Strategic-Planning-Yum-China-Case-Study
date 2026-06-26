from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifest"


# 1. Generation: p10 column naming correct + conditioned scenario ranking
gen = pd.read_csv(MANIFEST / "generation" / "tables" / "generation_strategy_lift_and_score.csv")
p10_col = [c for c in gen.columns if "p10" in c]
print("=== GEN: p10 columns:", p10_col[:3])
top = gen[gen.scenario_id != "baseline_2026"].sort_values(
    ["brand","scenario_recommendation_score"], ascending=[True,False]).groupby("brand").head(1)
print("Top scenario:", top[["brand","scenario_id","scenario_recommendation_score","score_source"]].to_string(index=False))

# 2. ML: direction accuracy values (correctness check with new formula)
ml = pd.read_csv(MANIFEST / "ML" / "tables" / "ml_validation_metrics.csv")
print("\n=== ML direction_accuracy:")
print(ml[["target","model","direction_accuracy","rmse"]].sort_values(["target","rmse"]).to_string(index=False))

# 3. ABM consistency
abm = pd.read_csv(MANIFEST / "ABM" / "tables" / "abm_2028_strategy_comparison.csv")
print("\n=== ABM #1 per brand:")
print(abm[abm.scenario_id!="baseline_2026"].sort_values(
    ["brand","strategy_score"], ascending=[True,False]).groupby("brand").head(1)[
    ["brand","scenario_id","strategy_score","op_margin_pct","revenue_lift_vs_baseline_pct"]].to_string(index=False))

# 3b. ABM historical directional/rank validation
abm_val = pd.read_csv(MANIFEST / "ABM" / "tables" / "abm_parameter_historical_validation_summary.csv")
optimized_variant = "fixed_abm_brand_stage_maturity_whitespace_brand_calibrated"
rank_variant = "fixed_abm_brand_stage_maturity_whitespace_rank_top20"
opt = abm_val[
    (abm_val["split"] == "holdout_2023_2025")
    & (abm_val["rule_variant"] == optimized_variant)
    & (abm_val["target"].isin(["next_revenue_growth_pct", "next_store_growth_pct"]))
]
rank = abm_val[
    (abm_val["split"] == "holdout_2023_2025")
    & (abm_val["rule_variant"] == rank_variant)
]
print("\n=== ABM optimized historical validation:")
print(opt[["target","rmse_improvement_pct","spearman_rank_corr","direction_accuracy"]].round(3).to_string(index=False))
print("\n=== ABM top20 rank-pool validation:")
print(rank[["target","auc_rank","rank_top20_precision","rank_top20_baseline","rank_top20_precision_lift"]].round(3).to_string(index=False))
assert len(opt) == 2 and (opt["rmse_improvement_pct"] > 0).all()
assert len(rank) == 2 and (rank["auc_rank"] > 0.65).all()

# 4. ABM MC summary has correct long-form quantile structure
mc = pd.read_csv(MANIFEST / "ABM" / "tables" / "abm_monte_carlo_summary.csv")
level_col = "quantile" if "quantile" in mc.columns else "level_7"
expected_rows = mc["scenario_id"].nunique() * mc["brand"].nunique() * mc[level_col].nunique()
print("\n=== ABM MC summary rows:", len(mc), f"(expected {expected_rows} = scenarios x brands x quantiles)")
print("Quantiles:", sorted(mc[level_col].round(1).unique().tolist()))
print(
    "Quantile metrics all non-null:",
    mc[["op_margin_pct", "total_revenue_cny_b", "store_success_rate"]].notna().all().all(),
)

# 5. Experiment run status
st = pd.read_csv(MANIFEST / "experiment_run_status.csv")
print("\n=== Run status:")
print(st[["script","status","returncode","elapsed_seconds"]].to_string(index=False))
