# An ABM-ML Driven Monte Carlo Simulation Framework for Strategic Planning

> Public-release repository for a Yum China case study combining ABM-PLPS, historical ML validation, Monte Carlo scenario generation, and a static dashboard.

[中文说明](README.md)

## Overview

This repository is the open-source packaging of a strategy-and-business-intelligence final project. It is designed as a transparent strategic simulation framework rather than a store-level forecasting claim.

Core components:

- `ABM-PLPS` for causal strategy sandboxing at the city-brand level
- `ML validity` for guardrail-style historical checks on official observations
- `Monte Carlo` for upside/downside and risk-return analysis
- `ECharts dashboard` for offline presentation and visual review

Maintainer of this public release: **Xiao Jingming**.

## Quick Start

```powershell
pip install -r requirements.txt
python src/run_all_experiments.py
```

Open the static dashboard:

```text
manifest/pitch_visual_index.html
```

## Repository Structure

```text
project-root/
├── data/
├── src/
├── manifest/
├── presentation/
└── template/echarts-master/
```

## Release Notes

- `manifest/ABM/tables/abm_city_brand_agent_results.csv.gz` is compressed for GitHub compatibility.
- Redundant TIFF figure exports are excluded because lighter PNG/SVG/PDF copies are already provided.
- Internal teamwork files and local machine traces are not part of this public package.
- Only the minimal ECharts runtime required by the dashboard is vendored.

Additional packaging details are documented in [OPEN_SOURCE_SCOPE.md](OPEN_SOURCE_SCOPE.md).

## License

MIT License.
