# Source Guide

Run from the repository root:

```powershell
python src/run_all_experiments.py
```

The runner executes:

- `ABM/run_abm_true.py`
- `ABM/validate_abm_parameter_system.py`
- `ML/run_ml_baseline.py`
- `generation/run_generation_monte_carlo.py`
- `generation/diagnose_generation_rank_gap.py`
- `dashboard/build_sandbox_dashboard.py`

Outputs are written to:

- `manifest/ABM`
- `manifest/ML`
- `manifest/generation`
- `manifest/experiment_summary.md`
- `manifest/experiment_run_status.csv`
- `manifest/dashboard/sandbox_data.js`
- `manifest/pitch_visual_index.html`

Historical validity uses official observed flags in `data/model_ready/model_input_ml_training_panel.csv`. City-level ABM and Monte Carlo outputs are strategic simulation artifacts, not observed store census records.

## Dashboard

To rebuild only the dashboard package:

```powershell
python src/dashboard/build_sandbox_dashboard.py
```

Then open:

```text
manifest/pitch_visual_index.html
```

The dashboard is a zero-build static frontend and depends on the minimal vendored ECharts files under `template/echarts-master`.
