# AI Agent Pipeline Prototype

This file documents the implemented project-level agent pipeline. It is deterministic and auditable rather than a hidden black-box LLM run.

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

## Defense Wording

The ABM agents simulate the business system. The AI-agent pipeline coordinates data checking, KSF mapping, simulation, validation, scenario interpretation, strategy selection and defense preparation.
