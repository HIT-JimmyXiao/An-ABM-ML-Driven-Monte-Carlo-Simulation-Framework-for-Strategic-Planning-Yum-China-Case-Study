# Open-Source Scope

This folder is a curated public-release package derived from the working `final` project directory.

## Included

- full `data/` assets used for the released modeling workflow
- `src/` experiment runners and dashboard builder
- `manifest/` reports, figures, tables, and the static dashboard
- `presentation/` final deck and overview image
- the minimal ECharts runtime files required to open the dashboard offline

## Curated Adjustments

- `manifest/ABM/tables/abm_city_brand_agent_results.csv` is shipped as `abm_city_brand_agent_results.csv.gz` because the raw CSV exceeds GitHub's single-file limit.
- Redundant TIFF figure exports were omitted. Equivalent PNG, SVG, and PDF versions remain in the repository.
- `manifest/experiment_run_status.csv` was sanitized to remove machine-local paths.
- Dashboard payload fields containing internal team-assignment data were removed from the public bundle.
- `data/src/data_assets.py` was restored from a stored patch-text artifact into a valid Python source file for the release package.

## Excluded

- internal teamwork and division-of-labor folders
- course administration or grading files
- backup HTML artifacts
- unused large template repositories such as full `deck.gl` and `AgentScript` mirrors

## Reproducibility Note

The repository keeps the released data, code, reports, and presentation assets aligned, but some internal course-process materials were intentionally excluded because they are not required to understand, run, or audit the public-facing framework.
