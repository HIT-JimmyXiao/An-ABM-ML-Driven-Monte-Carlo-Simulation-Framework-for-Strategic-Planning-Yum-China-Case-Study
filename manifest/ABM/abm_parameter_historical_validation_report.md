# ABM 参数系统历史校验报告

## 结论

这一步不是把 ABM 参数训练成 ML 模型，而是检验固定战略规则在历史城市-品牌面板上是否有方向性信号。结果显示：

- 收入增长规则在 2023-2025 留出期相对训练期均值基线降低 RMSE，可作为方向性 guardrail。
- 门店增长规则在 2023-2025 留出期同样优于训练期均值基线，但解释力仍是弱到中等，不能包装成精确预测。
- 针对成熟 KFC 网络加入固定的 brand-stage maturity whitespace 规则后，连续增长验证的 rank signal 提升；更重要的是，它能更好识别同年同品牌的 top-20% 高增长城市池。
- 门店成功概率经过训练期截距校准后 Brier 有改善，但 AUC/accuracy 不强，只能作为辅助扩张风险机制。
- 城市级 margin truth 不存在；margin 方程仍应表述为战略成本结构规则，并由官方 baseline margin 做水平校准，不能声称城市级历史验证完成。

## 无泄漏协议

| item | value |
| --- | --- |
| historical panel | 200 cities x 2 brands; 5,306 valid next-year transitions |
| train period | target_year <= 2022; features from previous feature_year only |
| holdout period | target_year 2023-2025; features from 2022-2024 |
| what is fitted | Only unit scaling / intercept calibration on train; ABM strategic rule weights are fixed. |
| truth boundary | City revenue and store counts are calibrated proxies, not observed store-level census. |

训练转移行：4,130；留出转移行：1,176。

## 留出期核心指标

| target | rows | rmse | naive_rmse | rmse_improvement_pct | mae | r2 | direction_accuracy | naive_direction_accuracy | spearman_rank_corr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| next_revenue_growth_pct | 1176 | 29.409 | 32.453 | 9.381 | 19.477 | 0.173 | 0.833 | 0.833 | 0.219 |
| next_store_growth_pct | 1176 | 28.647 | 31.382 | 8.716 | 18.847 | 0.161 | 0.744 | 0.752 | 0.212 |

## 优化后：成熟品牌白空间规则

| target | rows | rmse | naive_rmse | rmse_improvement_pct | mae | r2 | direction_accuracy | naive_direction_accuracy | spearman_rank_corr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| next_revenue_growth_pct | 1176 | 29.193 | 32.328 | 9.697 | 19.426 | 0.186 | 0.825 | 0.833 | 0.241 |
| next_store_growth_pct | 1176 | 28.158 | 31.244 | 9.877 | 18.339 | 0.189 | 0.688 | 0.752 | 0.265 |

## Top-20% 高增长城市池识别

| target | rows | auc_rank | spearman_rank_corr | rank_top20_precision | rank_top20_baseline | rank_top20_precision_lift | rank_top20_recall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| next_revenue_growth_top20_flag | 1176 | 0.697 | 0.192 | 0.441 | 0.201 | 0.24 | 0.441 |
| next_store_growth_top20_flag | 1176 | 0.736 | 0.217 | 0.47 | 0.213 | 0.258 | 0.444 |

## 品牌拆分信号

| split | brand | target | rule_variant | score_column | rows | spearman_rank_corr | top20_auc_rank | top20_precision | top20_baseline | top20_precision_lift | top20_mean_target | rest_mean_target | top20_mean_target_lift_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| holdout_2023_2025 | KFC | next_revenue_growth_pct | fixed_abm_rule_affine_unit_scale | revenue_growth_rule_score | 600 | 0.101 | 0.63 | 0.283 | 0.2 | 0.083 | 22.744 | 16.94 | 5.804 |
| holdout_2023_2025 | Pizza Hut | next_revenue_growth_pct | fixed_abm_rule_affine_unit_scale | revenue_growth_rule_score | 576 | 0.283 | 0.81 | 0.543 | 0.201 | 0.342 | 64.284 | 15.849 | 48.435 |
| holdout_2023_2025 | KFC | next_store_growth_pct | fixed_abm_rule_affine_unit_scale | store_growth_rule_score | 600 | 0.124 | 0.665 | 0.317 | 0.207 | 0.11 | 19.348 | 14.493 | 4.854 |
| holdout_2023_2025 | Pizza Hut | next_store_growth_pct | fixed_abm_rule_affine_unit_scale | store_growth_rule_score | 576 | 0.294 | 0.825 | 0.578 | 0.219 | 0.359 | 61.796 | 13.15 | 48.646 |
| holdout_2023_2025 | KFC | next_revenue_growth_pct | fixed_abm_brand_stage_maturity_whitespace_brand_calibrated | brand_stage_revenue_rule_score | 600 | 0.189 | 0.682 | 0.342 | 0.2 | 0.142 | 23.326 | 16.794 | 6.532 |
| holdout_2023_2025 | Pizza Hut | next_revenue_growth_pct | fixed_abm_brand_stage_maturity_whitespace_brand_calibrated | brand_stage_revenue_rule_score | 576 | 0.283 | 0.81 | 0.543 | 0.201 | 0.342 | 64.284 | 15.849 | 48.435 |
| holdout_2023_2025 | KFC | next_store_growth_pct | fixed_abm_brand_stage_maturity_whitespace_brand_calibrated | brand_stage_store_growth_rule_score | 600 | 0.201 | 0.707 | 0.367 | 0.207 | 0.16 | 20.634 | 14.172 | 6.462 |
| holdout_2023_2025 | Pizza Hut | next_store_growth_pct | fixed_abm_brand_stage_maturity_whitespace_brand_calibrated | brand_stage_store_growth_rule_score | 576 | 0.294 | 0.825 | 0.578 | 0.219 | 0.359 | 61.796 | 13.15 | 48.646 |

## 门店成功概率辅助校验

| target | rows | brier | baseline_brier | brier_improvement_pct | auc_rank | accuracy | baseline_accuracy | target_rate | mean_predicted_probability |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| next_store_success_flag | 1176 | 0.189 | 0.209 | 9.352 | 0.519 | 0.753 | 0.752 | 0.752 | 0.747 |

## 留出期特征信号

| split | feature | target | spearman_rank_corr |
| --- | --- | --- | --- |
| holdout_2023_2025 | revenue_growth_rule_score | next_revenue_growth_pct | 0.219 |
| holdout_2023_2025 | brand_stage_store_growth_rule_score | next_revenue_growth_pct | 0.209 |
| holdout_2023_2025 | store_growth_rule_score | next_revenue_growth_pct | 0.207 |
| holdout_2023_2025 | brand_stage_revenue_rule_score | next_revenue_growth_pct | 0.192 |
| holdout_2023_2025 | solid_ecosystem_score_0_1 | next_revenue_growth_pct | -0.181 |
| holdout_2023_2025 | revenue_growth_rule_score | next_store_growth_pct | 0.222 |
| holdout_2023_2025 | brand_stage_store_growth_rule_score | next_store_growth_pct | 0.217 |
| holdout_2023_2025 | store_growth_rule_score | next_store_growth_pct | 0.212 |
| holdout_2023_2025 | brand_stage_revenue_rule_score | next_store_growth_pct | 0.193 |
| holdout_2023_2025 | solid_ecosystem_score_0_1 | next_store_growth_pct | -0.192 |
| holdout_2023_2025 | point_unit_economics_score_0_1 | next_store_success_flag | 0.2 |
| holdout_2023_2025 | delivery_control_index | next_store_success_flag | 0.165 |
| holdout_2023_2025 | ai_readiness_0_1 | next_store_success_flag | 0.154 |
| holdout_2023_2025 | plane_platform_score_0_1 | next_store_success_flag | 0.154 |
| holdout_2023_2025 | owned_delivery_mix | next_store_success_flag | 0.152 |

## 公司层 margin sanity check

| year | abm_margin_rule_score | official_op_margin_pct | sanity_note |
| --- | --- | --- | --- |
| 2024 | 10.31 | 10.1 | Only small-N company-level overlap; do not treat as core validation. |
| 2025 | 10.374 | 10.85 | Only small-N company-level overlap; do not treat as core validation. |

## 图表

- `abm_parameter_holdout_revenue_validation.png`
- `abm_parameter_holdout_store_growth_validation.png`
- `abm_parameter_holdout_rmse_improvement.png`

## 答辩口径

ABM 参数不是训练出来的。参数来自 PLPS 和战略规则：Point 单店经济、Line 运营与履约、Plane 会员平台、Solid 生态与竞争壁垒、竞品压力、风险、AI readiness。历史数据只用于两件事：第一，把这些规则映射回过去的城市-品牌年；第二，在不看未来目标的情况下验证规则分数对下一年增长是否有信号。  

所以这不是“ML 替 ABM 决策”，而是“战略规则 + 历史锚定 + 小样本 ML guardrail”的组合。
