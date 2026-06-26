# An ABM-ML Driven Monte Carlo Simulation Framework for Strategic Planning

> Public release of a strategy-simulation course project for Yum China: ABM-PLPS causal sandbox, ML validity guardrails, Monte Carlo uncertainty analysis, and a static ECharts dashboard.

[English README](README_EN.md)

<p align="center">
  <img src="manifest/dashboard/sandbox_dashboard_screenshot.png" alt="Yum China strategy sandbox dashboard" width="96%">
</p>

## Overview

This repository packages the public-release version of a final project built around Yum China strategic planning. The goal is not to claim store-level ground truth prediction. The goal is to build a transparent strategic simulation stack that can:

- compare strategy bundles in a unified ABM sandbox
- use official historical observations as validity guardrails
- show upside/downside uncertainty with Monte Carlo generation
- present the evidence chain in a shareable offline dashboard

Public release maintainer: **Xiao Jingming**.

## Highlights

- `ABM-PLPS`: city-brand agents, competitor agents, consumer pools, and government shocks are linked into a strategic emergence sandbox.
- `ML validity`: official observed quarterly indicators are used for rolling validation instead of using simulated data to validate simulated data.
- `Monte Carlo`: conditional scenario generation exposes risk-return tradeoffs instead of only point estimates.
- `Dashboard`: `manifest/pitch_visual_index.html` is a zero-build static deliverable that can be opened locally after the data package exists.

## Repository Layout

```text
project-root/
├── README.md
├── README_EN.md
├── OPEN_SOURCE_SCOPE.md          # what was included, compressed, or omitted
├── LICENSE
├── requirements.txt
├── data/                         # raw, intermediate, model_ready, and data scripts
├── src/                          # experiment runners and dashboard builder
├── manifest/                     # reports, tables, figures, and static dashboard
├── presentation/                 # final deck and presentation overview image
└── template/
    └── echarts-master/           # minimal vendored runtime: echarts.min.js + china.js
```

## Quick Start

Run from the repository root:

```powershell
pip install -r requirements.txt
python src/run_all_experiments.py
```

Then open:

```text
manifest/pitch_visual_index.html
```

Useful outputs:

- `manifest/experiment_summary.md`
- `manifest/ABM/abm_experiment_report.md`
- `manifest/ML/ml_baseline_report.md`
- `manifest/generation/generation_monte_carlo_report.md`
- `presentation/Yum_China_BI_Strategy_2026_Final_Deck.pptx`

## Open-Source Packaging Notes

- The largest ABM raw table is published as `manifest/ABM/tables/abm_city_brand_agent_results.csv.gz` so the repository stays within GitHub file-size limits.
- Redundant TIFF exports were omitted because PNG, SVG, and PDF versions are already included.
- Only the ECharts files actually required by the static dashboard are vendored into `template/echarts-master/`.
- Internal collaboration materials, course administration files, and machine-local path details were excluded or sanitized.

See [OPEN_SOURCE_SCOPE.md](OPEN_SOURCE_SCOPE.md) for the full release note.

## Data Boundary

This repository keeps a strict distinction between three evidence layers:

- `official observations`: company-level historical indicators used for validity and calibration
- `constrained estimates`: city or market proxy variables used as model inputs, not as truth claims
- `scenario simulation`: strategy shocks, AI inputs, price-war stress, and success probabilities used only for strategic reasoning

If you need the field-level rationale, start from:

- `data/README.md`
- `data/data_gap_and_fill_report.csv`
- `data/source_register.csv`

## Citation and License

If you use this repository in research, teaching, or derivative work, cite the repository and describe the boundary between observed data and simulated scenario outputs clearly.

This public-release package is distributed under the MIT License.
