# Final Experiment Summary

## What Was Run

- True Mesa ABM-PLPS: 400 city-brand agents + 200 competitor agents + 200 consumer-pool agents + government shock agent, 8 strategy scenarios, 2026-2028 dynamics, repeated sensitivity checks.
- ML baseline: rolling/expanding small-sample validation on official observed targets, with validity tiers rather than overclaimed prediction accuracy.
- Generation / Monte Carlo: conditional scenario distributions for upside/downside pitch support.
- Rank gap diagnostic: peer-diffusion sensitivity test for the ABM-vs-Generation KFC lower-tier divergence.
- AI agent pipeline prototype: Data -> KSF -> Simulation -> Validation -> Scenario -> Rank Gap Diagnostic -> Strategy -> Defense trace.

## ABM Strategy Ranking

Local note: `total_revenue_cny_b` is a city-store simulation proxy, not an official financial forecast. Use lift%, margin lift and strategy score for pitch claims.

| brand | scenario_label | total_revenue_cny_b | op_margin_pct | store_success_rate | revenue_lift_vs_baseline_pct | op_margin_lift_vs_baseline_pp | avg_delivery_control_index | avg_owned_delivery_mix | strategy_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KFC | Combined BI strategy | 155.158 | 12.69 | 0.837 | 7.601 | 1.088 | 0.746 | 0.378 | 0.406 |
| KFC | Lower-tier expansion | 151.405 | 11.796 | 0.811 | 4.999 | 0.194 | 0.735 | 0.372 | 0.185 |
| KFC | Membership personalization | 145.665 | 12.148 | 0.828 | 1.018 | 0.546 | 0.738 | 0.373 | 0.129 |
| Pizza Hut | Combined BI strategy | 36.566 | 8.889 | 0.512 | 9.064 | 1.552 | 0.433 | 0.179 | 0.624 |
| Pizza Hut | Pizza Hut ownership closes | 35.399 | 8.721 | 0.491 | 5.584 | 1.384 | 0.429 | 0.177 | 0.451 |
| Pizza Hut | Membership personalization | 33.85 | 7.568 | 0.457 | 0.964 | 0.23 | 0.429 | 0.177 | 0.128 |

## ABM Parameter Historical Validation

| target | rule_variant | rows | rmse | naive_rmse | rmse_improvement_pct | brier | baseline_brier | brier_improvement_pct | spearman_rank_corr | auc_rank | rank_top20_precision | rank_top20_baseline | rank_top20_precision_lift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| next_revenue_growth_pct | fixed_abm_brand_stage_maturity_whitespace_brand_calibrated | 1176 | 29.193 | 32.328 | 9.697 |  |  |  | 0.241 |  |  |  |  |
| next_store_growth_pct | fixed_abm_brand_stage_maturity_whitespace_brand_calibrated | 1176 | 28.158 | 31.244 | 9.877 |  |  |  | 0.265 |  |  |  |  |
| next_store_success_flag | fixed_abm_success_rule_intercept_calibrated | 1176 |  |  |  | 0.189 | 0.209 | 9.352 |  | 0.519 |  |  |  |
| next_revenue_growth_top20_flag | fixed_abm_brand_stage_maturity_whitespace_rank_top20 | 1176 |  |  |  |  |  |  | 0.192 | 0.697 | 0.441 | 0.201 | 0.24 |
| next_store_growth_top20_flag | fixed_abm_brand_stage_maturity_whitespace_rank_top20 | 1176 |  |  |  |  |  |  | 0.217 | 0.736 | 0.47 | 0.213 | 0.258 |

## ML Validation Best Models

| target | model | validity_tier | n_predictions | observed_rows | rmse | naive_rmse | mae | direction_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| op_margin_pct | random_forest | usable_directional | 4 | 9 | 2.77 | 4.848 | 2.411 | 0.667 |
| operating_profit_usd_m | random_forest | strong_directional | 10 | 18 | 87.13 | 164.548 | 75.036 | 0.889 |
| restaurant_margin_pct | random_forest | strong_directional | 10 | 18 | 2.222 | 3.762 | 1.749 | 0.889 |
| same_store_sales_growth_pct | naive_last_observed | baseline_only | 11 | 19 | 4.671 | 4.671 | 3.273 | 0.1 |
| total_revenues_usd_m | random_forest | strong_directional | 12 | 20 | 288.492 | 381.936 | 242.073 | 0.818 |

## Monte Carlo Scenario Ranking

| brand | scenario_id | simulated_revenue_growth_pct_mean | simulated_expected_op_margin_pct_mean | simulated_store_success_probability_mean | revenue_growth_lift_pp | op_margin_lift_pp | scenario_recommendation_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KFC | combined_bi_strategy | 4.079 | 11.928 | 0.688 | 1.47 | 0.62 | 0.998 |
| KFC | membership_personalization | 3.708 | 11.757 | 0.686 | 1.099 | 0.449 | 0.882 |
| KFC | ai_store_ops | 3.112 | 11.518 | 0.658 | 0.503 | 0.21 | 0.472 |
| Pizza Hut | combined_bi_strategy | 2.446 | 8.915 | 0.411 | 1.47 | 1.862 | 1.0 |
| Pizza Hut | pizza_hut_ownership_close | 1.282 | 8.478 | 0.378 | 0.306 | 1.425 | 0.505 |
| Pizza Hut | ai_store_ops | 1.652 | 7.522 | 0.386 | 0.676 | 0.469 | 0.501 |

## ABM vs Generation Rank Gap Diagnostic

| peer_diffusion_weight | avg_abs_rank_gap_vs_abm | max_abs_rank_gap_vs_abm | kfc_lower_tier_rank | kfc_lower_tier_score | kfc_membership_rank | kfc_membership_score |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 0.714 | 3 | 5 | 0.359 | 2 | 0.882 |
| 0.5 | 0.714 | 3 | 5 | 0.366 | 2 | 0.848 |
| 1.0 | 0.714 | 3 | 5 | 0.376 | 2 | 0.819 |
| 2.0 | 0.714 | 3 | 5 | 0.391 | 2 | 0.769 |
| 3.0 | 0.571 | 2 | 3 | 0.403 | 2 | 0.727 |
| 5.0 | 0.429 | 2 | 3 | 0.42 | 2 | 0.657 |
| 8.0 | 0.429 | 2 | 3 | 0.445 | 2 | 0.58 |
| 12.0 | 0.429 | 2 | 3 | 0.465 | 2 | 0.51 |
| 15.0 | 0.286 | 2 | 2 | 0.472 | 3 | 0.465 |
| 20.0 | 0.286 | 2 | 2 | 0.488 | 3 | 0.411 |

## Agent Pipeline Trace

| agent | input | action | output |
| --- | --- | --- | --- |
| Data Agent | model_ready CSV files and gap/fill report | checked model-ready inputs and truth-level boundaries | True ABM 400 city-brand agents + 200 competitors + 200 consumer pools + 1 government, ML 29 rows, generation 9600 rows |
| KSF Agent | PLPS theory and mid-term KSFs | mapped Point-Line-Plane-Solid layers to model variables | unit economics, operation, platform and ecosystem scores |
| Simulation Agent | True Mesa city-brand agents, consumer pools, competitor archetypes, owned-delivery control and government shocks | ran 2026-2028 macro-emergence simulation and repeated sensitivity checks | KFC: Combined BI strategy score=0.406; Pizza Hut: Combined BI strategy score=0.624 |
| ABM Rule Validation Agent | 2010-2025 city-brand-year historical proxy panel | replayed fixed PLPS / competition / delivery / mature-brand whitespace rules with no future targets and checked 2023-2025 directional/rank holdout signal, not point forecasting | next_revenue_growth_pct: RMSE improvement=9.7%, Spearman=0.24; next_store_growth_pct: RMSE improvement=9.9%, Spearman=0.27; rank top20 next_revenue_growth_top20_flag: AUC=0.70, precision=44.1%/20.1%; next_store_growth_top20_flag: AUC=0.74, precision=47.0%/21.3% |
| Validation Agent | official observed ML targets | ran rolling small-sample backtests and assigned validity tiers | op_margin_pct: random_forest usable_directional rmse=2.770; operating_profit_usd_m: random_forest strong_directional rmse=87.130; restaurant_margin_pct: random_forest strong_directional rmse=2.222; same_store_sales_growth_pct: naive_last_observed baseline_only rmse=4.671; total_revenues_usd_m: random_forest strong_directional rmse=288.492 |
| Scenario Agent | conditional Monte Carlo samples | estimated upside/downside distributions | KFC: combined_bi_strategy score=0.998; Pizza Hut: combined_bi_strategy score=1.000 |
| Rank Gap Diagnostic Agent | ABM ranks, conditioned Monte Carlo ranks and ABM-style peer diffusion sensitivity | tested whether KFC lower-tier rank gap closes under conservative same-tier diffusion weights | KFC lower-tier reaches Generation #2 only at peer diffusion weight 15.0 |
| Strategy Agent | ABM, ML and Monte Carlo outputs | selected pitch-ready strategic priorities | combined BI strategy as main line; stress scenarios as defense; Pizza Hut deal as conditional option |
| Defense Agent | gap/fill report and validation metrics | separated observed validation targets from proxy scenario inputs | validity uses official observed flags; city-level data remains scenario input only |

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
