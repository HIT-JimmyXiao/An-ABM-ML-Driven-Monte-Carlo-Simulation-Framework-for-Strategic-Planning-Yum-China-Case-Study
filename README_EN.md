# An ABM-ML-Monte Carlo Framework for Strategic Planning on Yum China

> Public-release repository of a strategy-and-business-intelligence final project: ABM-PLPS strategy sandbox, historical ML validity guardrails, Monte Carlo uncertainty analysis, and a static dashboard.

[中文 README](README.md)

## Author

- Xiao Jingming (Jimmy Xiao)
- B.S. in Data Science, Harbin Institute of Technology
- Graduate researcher in spatial omics, Westlake University
- Interests: machine learning, multimodal systems, computational biology, and interpretable simulation

## What This Repository Does

This repository is not a store-level forecasting claim. It is a transparent strategic simulation framework for comparing strategy bundles, checking historical directional validity, and presenting uncertainty-aware strategic recommendations.

## Data and Modeling Scale

- `data/model_ready/master_city_brand_year_panel.csv`: 6,400 rows / 71 columns
- `data/model_ready/model_input_abm_city_brand_panel.csv`: 400 rows / 94 columns
- `data/model_ready/model_input_ml_training_panel.csv`: 29 rows / 69 columns
- `data/model_ready/model_input_generation_scenarios.csv`: 9,600 rows / 24 columns
- `manifest/generation/tables/generation_conditional_generated_samples.csv`: 3,520 generated rows

Model stack:

- True Mesa ABM-PLPS: 400 Yum city-brand agents + 200 competitor agents + 200 consumer pools + 1 government agent
- ML baseline: rolling / expanding validation on official observed targets
- Monte Carlo: 8 strategic scenarios for upside/downside and frontier analysis

## Key Results

### ABM main recommendation

| Brand | Main recommendation | Revenue lift vs baseline | OP margin lift | Success rate | Strategy score |
| --- | --- | ---: | ---: | ---: | ---: |
| KFC | Combined BI strategy | +7.60% | +1.09pp | 0.837 | 0.406 |
| Pizza Hut | Combined BI strategy | +9.06% | +1.55pp | 0.512 | 0.624 |

### ML validity highlights

| Target | Best model | Validity tier | RMSE | Direction accuracy |
| --- | --- | --- | ---: | ---: |
| `op_margin_pct` | Random Forest | usable_directional | 2.770 | 0.667 |
| `operating_profit_usd_m` | Random Forest | strong_directional | 87.130 | 0.889 |
| `restaurant_margin_pct` | Random Forest | strong_directional | 2.222 | 0.889 |
| `total_revenues_usd_m` | Random Forest | strong_directional | 288.492 | 0.818 |

### Monte Carlo highlights

| Brand | Best scenario | Recommendation score |
| --- | --- | ---: |
| KFC | `combined_bi_strategy` | 0.998 |
| Pizza Hut | `combined_bi_strategy` | 1.000 |

## Quick Start

```powershell
pip install -r requirements.txt
python src/run_all_experiments.py
```

Then open:

```text
manifest/pitch_visual_index.html
```

## Acknowledgements

This project directly used or benefited from the following open-source projects:

- [Mesa](https://mesa.readthedocs.io/) for ABM infrastructure
- [Apache ECharts](https://echarts.apache.org/) for the dashboard runtime and China map rendering
- [deck.gl](https://deck.gl/) for early-stage map and interaction references
- [AgentScript](https://agentscript.org/) for browser-side ABM prototyping references
- [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), and [scikit-learn](https://scikit-learn.org/) for data and ML workflow support

## Release Notes

- The large ABM agent table is published as `manifest/ABM/tables/abm_city_brand_agent_results.csv.gz`
- Redundant TIFF files are excluded
- Only the minimal ECharts runtime needed by the dashboard is vendored
- Internal collaboration files and local machine traces were removed from the public package

More details are documented in [OPEN_SOURCE_SCOPE.md](OPEN_SOURCE_SCOPE.md).
