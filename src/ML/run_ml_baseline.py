from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.experiment_utils import (
    MANIFEST_DIR,
    MODEL_READY_DIR,
    direction_accuracy,
    ensure_dirs,
    markdown_table,
    regression_metrics,
    save_figure,
    save_table,
    setup_plot_style,
    write_json,
    write_text,
)


OUTPUT_DIR = MANIFEST_DIR / "ML"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"


TARGETS = [
    "total_revenues_usd_m",
    "operating_profit_usd_m",
    "op_margin_pct",
    "restaurant_margin_pct",
    "same_store_sales_growth_pct",
]


BASE_FEATURES = [
    "time_index",
    "quarter_number",
    "quarter_sin",
    "quarter_cos",
    "net_new_stores",
    "franchise_share_new_stores_pct",
    "total_store_count",
    "kfc_store_count",
    "pizza_hut_store_count",
    "delivery_sales_growth_pct",
    "delivery_sales_mix_pct",
    "digital_order_share_pct",
    "total_members_m",
    "active_members_m",
    "member_sales_share_pct",
    "gdp_100m_cny",
    "gdp_per_capita_cny",
    "covid_shock_flag",
    "reopening_recovery_flag",
    "ai_strategy_era_flag",
    "qsmart_after_announcement_flag",
]


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(MODEL_READY_DIR / "model_input_ml_training_panel.csv")
    df = df.sort_values(["year", "quarter_number"]).reset_index(drop=True)
    df["time_index"] = np.arange(len(df), dtype=float)
    df["quarter_sin"] = np.sin(2 * np.pi * df["quarter_number"] / 4.0)
    df["quarter_cos"] = np.cos(2 * np.pi * df["quarter_number"] / 4.0)
    for col in BASE_FEATURES + TARGETS:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def build_models(random_state: int = 20260620) -> dict[str, object]:
    # VarianceThreshold(1e-4) drops near-constant features before scaling,
    # preventing StandardScaler from producing extreme z-scores on very small
    # training windows (e.g., 8 rows) which caused RMSE ~ 10^15 for restaurant_margin.
    return {
        "naive_last_observed": None,
        "ridge": Pipeline([
            ("vt", VarianceThreshold(threshold=1e-4)),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=2.0)),
        ]),
        "elastic_net": Pipeline([
            ("vt", VarianceThreshold(threshold=1e-4)),
            ("scale", StandardScaler()),
            ("model", ElasticNet(alpha=0.025, l1_ratio=0.22, max_iter=5000)),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=360,
            max_depth=3,
            min_samples_leaf=2,
            random_state=random_state,
        ),
    }


def prepare_xy(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    feature_cols = [c for c in BASE_FEATURES if c in df.columns]
    frame = df[feature_cols + [target]].copy()
    for col in feature_cols:
        frame[col] = frame[col].fillna(frame[col].median())
    y = frame[target].astype(float)
    x = frame[feature_cols].astype(float)
    return x, y, feature_cols


def rolling_backtest(df: pd.DataFrame, target: str, min_train: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    flag = f"{target}_observed_flag"
    if flag not in df.columns:
        return pd.DataFrame(), pd.DataFrame()
    observed_idx = df.index[df[flag].eq(1)].tolist()
    if min_train is None:
        min_train = min(8, max(5, len(observed_idx) // 2))
    if len(observed_idx) <= min_train:
        return pd.DataFrame(), pd.DataFrame()

    x_all, y_all, feature_cols = prepare_xy(df, target)
    predictions = []
    # Instantiate once per target; fit is called fresh each step.
    models = build_models()

    for pos in range(min_train, len(observed_idx)):
        test_idx = observed_idx[pos]
        train_idx = observed_idx[:pos]
        x_train = x_all.loc[train_idx, feature_cols]
        y_train = y_all.loc[train_idx]
        x_test = x_all.loc[[test_idx], feature_cols]
        actual = float(y_all.loc[test_idx])
        previous_actual = float(y_all.loc[observed_idx[pos - 1]])
        period = df.loc[test_idx, "period"]

        # Clipping bounds: training mean ± 5×std, to catch catastrophic overflow
        # while not constraining realistic predictions.
        y_mean = float(y_train.mean())
        y_spread = max(float(y_train.std()), abs(y_mean) * 0.05, 1.0) * 5.0
        clip_lo, clip_hi = y_mean - y_spread, y_mean + y_spread

        for name, model in models.items():
            if name == "naive_last_observed":
                pred = previous_actual
            else:
                model.fit(x_train, y_train)
                pred = float(np.clip(model.predict(x_test)[0], clip_lo, clip_hi))
            predictions.append(
                {
                    "target": target,
                    "period": period,
                    "model": name,
                    "actual": actual,
                    "predicted": pred,
                    "error": pred - actual,
                    "abs_error": abs(pred - actual),
                    "train_observed_rows": len(train_idx),
                }
            )

    pred_df = pd.DataFrame(predictions)
    metric_rows = []
    for (target_name, model_name), group in pred_df.groupby(["target", "model"]):
        metrics = regression_metrics(group["actual"], group["predicted"])
        metrics["direction_accuracy"] = direction_accuracy(group["period"], group["actual"], group["predicted"])
        metrics.update(
            {
                "target": target_name,
                "model": model_name,
                "n_predictions": int(len(group)),
                "observed_rows": int(len(observed_idx)),
            }
        )
        metric_rows.append(metrics)
    return pred_df, pd.DataFrame(metric_rows)


def add_validity_tiers(metrics: pd.DataFrame) -> pd.DataFrame:
    """Classify small-sample ML results as validation evidence, not proof."""
    if metrics.empty:
        return metrics
    out = metrics.copy()
    naive = (
        out[out["model"].eq("naive_last_observed")][["target", "rmse"]]
        .rename(columns={"rmse": "naive_rmse"})
    )
    out = out.merge(naive, on="target", how="left")
    out["beats_naive_rmse"] = out["rmse"] < out["naive_rmse"]

    def classify(row: pd.Series) -> str:
        if row["model"] == "naive_last_observed":
            return "baseline_only"
        enough_obs = int(row["observed_rows"]) >= 18 and int(row["n_predictions"]) >= 10
        beats_naive = bool(row["beats_naive_rmse"])
        da = float(row["direction_accuracy"])
        if not beats_naive:
            return "baseline_only"  # If it cannot beat the naive RMSE, it is not validation evidence.
        if not np.isfinite(da) or da < 0.50:
            return "baseline_only"  # DA below random chance: direction not trustworthy.
        if enough_obs and beats_naive and da >= 0.75:
            return "strong_directional"
        if beats_naive and da >= 0.60 and int(row["n_predictions"]) >= 4:
            return "usable_directional"
        if beats_naive and int(row["n_predictions"]) >= 4:
            return "error_better_but_direction_weak"
        return "weak_or_descriptive"

    out["validity_tier"] = out.apply(classify, axis=1)
    out["sample_warning"] = np.where(
        out["n_predictions"].lt(8),
        "very_small_backtest_window",
        np.where(out["observed_rows"].lt(18), "limited_observed_history", ""),
    )
    return out


def fit_feature_importance(df: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        target_metrics = metrics[metrics["target"].eq(target)].sort_values(["rmse", "mae"])
        if target_metrics.empty:
            continue
        best_model_name = target_metrics.iloc[0]["model"]
        if best_model_name == "naive_last_observed":
            best_model_name = "ridge"
        model = build_models()[best_model_name]
        flag = f"{target}_observed_flag"
        observed = df[df[flag].eq(1)].copy()
        if len(observed) < 6:
            continue
        x, y, feature_cols = prepare_xy(observed, target)
        model.fit(x, y)
        if best_model_name in {"ridge", "elastic_net"}:
            coefficients = model.named_steps["model"].coef_
            importances = np.abs(coefficients)
            signed = coefficients
            # After VarianceThreshold, only a subset of features survive; map back.
            vt_mask = model.named_steps["vt"].get_support()
            active_features = [c for c, keep in zip(feature_cols, vt_mask) if keep]
        elif best_model_name == "random_forest":
            importances = model.feature_importances_
            signed = importances
            active_features = feature_cols
        else:
            continue
        total = float(np.sum(np.abs(importances)))
        for col, imp, coef in zip(active_features, importances, signed):
            rows.append(
                {
                    "target": target,
                    "best_model": best_model_name,
                    "feature": col,
                    "importance": float(imp / total) if total > 0 else 0.0,
                    "signed_effect": float(coef),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["target", "importance"], ascending=[True, False])
    return out


def make_plots(df: pd.DataFrame, predictions: pd.DataFrame, metrics: pd.DataFrame, importances: pd.DataFrame) -> list[Path]:
    setup_plot_style()
    ensure_dirs(FIG_DIR)
    paths = []

    best = metrics.sort_values(["target", "rmse", "mae"]).groupby("target").head(1)
    best_predictions = predictions.merge(best[["target", "model"]], on=["target", "model"], how="inner")

    fig, axes = plt.subplots(len(TARGETS), 1, figsize=(11, 13), sharex=False)
    for ax, target in zip(axes, TARGETS):
        observed = df[df[f"{target}_observed_flag"].eq(1)]
        ax.plot(observed["period"], observed[target], color="#222222", marker="o", label="Actual observed")
        subset = best_predictions[best_predictions["target"].eq(target)]
        if not subset.empty:
            ax.plot(subset["period"], subset["predicted"], color="#D71920", marker="s", label="Rolling prediction")
        ax.set_title(target)
        ax.tick_params(axis="x", rotation=45)
        ax.legend(loc="best")
    paths.append(save_figure(FIG_DIR / "ml_rolling_actual_vs_predicted.png"))

    metric_plot = metrics[metrics["model"].ne("naive_last_observed")].copy()
    metric_plot["label"] = metric_plot["target"] + "\n" + metric_plot["model"]
    plt.figure(figsize=(12, 5.6))
    sns.barplot(data=metric_plot, x="target", y="rmse", hue="model", palette="Set2")
    plt.xticks(rotation=25, ha="right")
    plt.title("Rolling Backtest RMSE by Target and Model")
    plt.xlabel("")
    plt.ylabel("RMSE in target units")
    paths.append(save_figure(FIG_DIR / "ml_backtest_rmse.png"))

    coverage_rows = []
    for target in TARGETS:
        flag = f"{target}_observed_flag"
        coverage_rows.append(
            {
                "target": target,
                "observed": int(df[flag].sum()),
                "filled_or_interpolated": int(len(df) - df[flag].sum()),
            }
        )
    coverage = pd.DataFrame(coverage_rows).melt(id_vars="target", var_name="status", value_name="rows")
    plt.figure(figsize=(10, 5.2))
    sns.barplot(data=coverage, x="target", y="rows", hue="status", palette=["#2A9D8F", "#A8A8A8"])
    plt.xticks(rotation=25, ha="right")
    plt.title("Observed vs Filled Rows by Validation Target")
    plt.xlabel("")
    plt.ylabel("Rows")
    paths.append(save_figure(FIG_DIR / "ml_observed_data_coverage.png"))

    if not importances.empty:
        top_imp = importances.groupby("target").head(8).copy()
        plt.figure(figsize=(11.5, 7.5))
        sns.barplot(data=top_imp, y="feature", x="importance", hue="target", dodge=False, palette="tab10")
        plt.title("Top Feature Importance Across Best Small-Sample Models")
        plt.xlabel("Normalized importance")
        plt.ylabel("")
        paths.append(save_figure(FIG_DIR / "ml_feature_importance.png"))

    return paths


def write_report(df: pd.DataFrame, predictions: pd.DataFrame, metrics: pd.DataFrame, importances: pd.DataFrame, figures: list[Path]) -> Path:
    best = metrics.sort_values(["target", "rmse", "mae"]).groupby("target").head(1).copy()
    best = best[
        [
            "target",
            "model",
            "validity_tier",
            "n_predictions",
            "observed_rows",
            "rmse",
            "naive_rmse",
            "beats_naive_rmse",
            "mae",
            "mape_pct",
            "direction_accuracy",
            "sample_warning",
        ]
    ]
    best = best.round(3)
    tier_counts = (
        metrics[metrics["model"].ne("naive_last_observed")]
        .groupby("validity_tier", as_index=False)
        .size()
        .rename(columns={"size": "model_target_count"})
    )
    coverage = []
    for target in TARGETS:
        flag = f"{target}_observed_flag"
        coverage.append({"target": target, "observed_rows": int(df[flag].sum()), "total_rows": int(len(df))})
    coverage_df = pd.DataFrame(coverage)

    top_features = (
        importances.groupby("target").head(5)[["target", "best_model", "feature", "importance", "signed_effect"]].round(4)
        if not importances.empty
        else pd.DataFrame()
    )

    text = f"""# ML Baseline Validity 实验报告

## 实验定位

ML 线只承担 small-sample historical calibration。模型只在 `*_observed_flag = 1` 的官方观测目标值上做 rolling/expanding backtest；填充字段只作为特征，不作为 validity target。

## 数据覆盖

{markdown_table(coverage_df)}

## 最佳滚动回测结果

{markdown_table(best)}

## 有效性分层

{markdown_table(tier_counts)}

## 关键特征

{markdown_table(top_features, max_rows=25) if not top_features.empty else "No feature importance available."}

## 可视化文件

""" + "\n".join(f"- `{p.name}`" for p in figures) + """

## 结论口径

- Ridge/ElasticNet/RandomForest 是小样本基线，不包装成高精度预测器；`validity_tier` 是对历史校验强度的分层。
- Revenue、operating profit 和 restaurant margin 可作为方向性 guardrail；SSSG 与 op_margin 不能作为强验证结论。
- LSTM/GRU 不作为核心 validity，因为 29 个季度样本无法支撑深度时序模型。

## Direction Accuracy 方法与结论

**定义（已修正）**：`sign(actual[t] − actual[t−1]) == sign(predicted[t] − actual[t−1])`，
即模型预测值与上一期真实值的差，是否与真实变化方向一致。

**Naive baseline 的 DA 恒为 0**：naive 预测 `predicted[t] = actual[t−1]`，
差值恒为 0，sign(0) 永远不等于实际涨跌方向，这是其设计的固有局限，而非计算错误。

**解释方式**：

- `strong_directional`：样本窗口足够、RMSE 击败 naive、DA ≥ 75%，可作为方向性校验。
- `usable_directional`：RMSE 击败 naive 且 DA ≥ 60%，可作为弱方向性支持。
- `error_better_but_direction_weak`：误差优于 naive，但方向性不足，只能说明数值拟合更好。
- `weak_or_descriptive`：不支持有效预测判断，只能作为描述性参考。

因此 ML 线的正确位置是“历史 guardrail”：它帮助排除与历史经营指标明显冲突的战略叙事，但不独立推出战略推荐。
"""
    return write_text(OUTPUT_DIR / "ml_baseline_report.md", text)


def main() -> dict[str, str]:
    ensure_dirs(OUTPUT_DIR, FIG_DIR, TABLE_DIR)
    df = load_panel()
    pred_frames = []
    metric_frames = []
    for target in TARGETS:
        pred, metric = rolling_backtest(df, target)
        if not pred.empty:
            pred_frames.append(pred)
            metric_frames.append(metric)

    predictions = pd.concat(pred_frames, ignore_index=True)
    metrics = pd.concat(metric_frames, ignore_index=True)
    metrics = metrics[["target", "model", "n_predictions", "observed_rows", "rmse", "mae", "mape_pct", "r2", "direction_accuracy"]]
    metrics = add_validity_tiers(metrics)
    metrics = metrics[
        [
            "target",
            "model",
            "n_predictions",
            "observed_rows",
            "rmse",
            "naive_rmse",
            "beats_naive_rmse",
            "mae",
            "mape_pct",
            "r2",
            "direction_accuracy",
            "validity_tier",
            "sample_warning",
        ]
    ]
    importances = fit_feature_importance(df, metrics)

    save_table(predictions, TABLE_DIR / "ml_rolling_predictions.csv")
    save_table(metrics, TABLE_DIR / "ml_validation_metrics.csv")
    save_table(importances, TABLE_DIR / "ml_feature_importance.csv")
    figures = make_plots(df, predictions, metrics, importances)
    report = write_report(df, predictions, metrics, importances, figures)

    meta = {
        "module": "ML baseline",
        "input_rows": int(len(df)),
        "prediction_rows": int(len(predictions)),
        "targets": TARGETS,
        "report": str(report),
        "figures": [str(p) for p in figures],
    }
    write_json(OUTPUT_DIR / "ml_run_metadata.json", meta)
    print("ML baseline experiment complete")
    print(f"prediction rows={len(predictions)} metric rows={len(metrics)}")
    print(report)
    return meta


if __name__ == "__main__":
    main()
