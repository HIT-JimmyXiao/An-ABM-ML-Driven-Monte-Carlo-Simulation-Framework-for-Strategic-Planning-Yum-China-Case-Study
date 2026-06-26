# ML Baseline Validity 实验报告

## 实验定位

ML 线只承担 small-sample historical calibration。模型只在 `*_observed_flag = 1` 的官方观测目标值上做 rolling/expanding backtest；填充字段只作为特征，不作为 validity target。

## 数据覆盖

| target | observed_rows | total_rows |
| --- | --- | --- |
| total_revenues_usd_m | 20 | 29 |
| operating_profit_usd_m | 18 | 29 |
| op_margin_pct | 9 | 29 |
| restaurant_margin_pct | 18 | 29 |
| same_store_sales_growth_pct | 19 | 29 |

## 最佳滚动回测结果

| target | model | validity_tier | n_predictions | observed_rows | rmse | naive_rmse | beats_naive_rmse | mae | mape_pct | direction_accuracy | sample_warning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| op_margin_pct | random_forest | usable_directional | 4 | 9 | 2.77 | 4.848 | True | 2.411 | 26.517 | 0.667 | very_small_backtest_window |
| operating_profit_usd_m | random_forest | strong_directional | 10 | 18 | 87.13 | 164.548 | True | 75.036 | 29.129 | 0.889 |  |
| restaurant_margin_pct | random_forest | strong_directional | 10 | 18 | 2.222 | 3.762 | True | 1.749 | 11.704 | 0.889 |  |
| same_store_sales_growth_pct | naive_last_observed | baseline_only | 11 | 19 | 4.671 | 4.671 | False | 3.273 | 113.333 | 0.1 |  |
| total_revenues_usd_m | random_forest | strong_directional | 12 | 20 | 288.492 | 381.936 | True | 242.073 | 8.194 | 0.818 |  |

## 有效性分层

| validity_tier | model_target_count |
| --- | --- |
| baseline_only | 10 |
| strong_directional | 4 |
| usable_directional | 1 |

## 关键特征

| target | best_model | feature | importance | signed_effect |
| --- | --- | --- | --- | --- |
| op_margin_pct | random_forest | quarter_cos | 0.2499 | 0.2499 |
| op_margin_pct | random_forest | quarter_number | 0.2066 | 0.2066 |
| op_margin_pct | random_forest | quarter_sin | 0.1684 | 0.1684 |
| op_margin_pct | random_forest | member_sales_share_pct | 0.1048 | 0.1048 |
| op_margin_pct | random_forest | digital_order_share_pct | 0.0647 | 0.0647 |
| operating_profit_usd_m | random_forest | member_sales_share_pct | 0.2423 | 0.2423 |
| operating_profit_usd_m | random_forest | quarter_number | 0.1903 | 0.1903 |
| operating_profit_usd_m | random_forest | quarter_cos | 0.1622 | 0.1622 |
| operating_profit_usd_m | random_forest | quarter_sin | 0.1063 | 0.1063 |
| operating_profit_usd_m | random_forest | delivery_sales_mix_pct | 0.052 | 0.052 |
| restaurant_margin_pct | random_forest | member_sales_share_pct | 0.2096 | 0.2096 |
| restaurant_margin_pct | random_forest | quarter_number | 0.1362 | 0.1362 |
| restaurant_margin_pct | random_forest | quarter_cos | 0.1359 | 0.1359 |
| restaurant_margin_pct | random_forest | delivery_sales_mix_pct | 0.1167 | 0.1167 |
| restaurant_margin_pct | random_forest | quarter_sin | 0.076 | 0.076 |
| same_store_sales_growth_pct | ridge | delivery_sales_mix_pct | 0.1654 | -3.5684 |
| same_store_sales_growth_pct | ridge | reopening_recovery_flag | 0.1001 | 2.1588 |
| same_store_sales_growth_pct | ridge | ai_strategy_era_flag | 0.0963 | -2.0782 |
| same_store_sales_growth_pct | ridge | gdp_100m_cny | 0.0848 | 1.8285 |
| same_store_sales_growth_pct | ridge | gdp_per_capita_cny | 0.0831 | 1.7919 |
| total_revenues_usd_m | random_forest | total_store_count | 0.4023 | 0.4023 |
| total_revenues_usd_m | random_forest | digital_order_share_pct | 0.0832 | 0.0832 |
| total_revenues_usd_m | random_forest | time_index | 0.0656 | 0.0656 |
| total_revenues_usd_m | random_forest | delivery_sales_mix_pct | 0.0601 | 0.0601 |
| total_revenues_usd_m | random_forest | active_members_m | 0.06 | 0.06 |

## 可视化文件

- `ml_rolling_actual_vs_predicted.png`
- `ml_backtest_rmse.png`
- `ml_observed_data_coverage.png`
- `ml_feature_importance.png`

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
