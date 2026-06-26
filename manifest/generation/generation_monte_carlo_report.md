# Generation / Monte Carlo 情景实验报告

## 实验定位

这里不把生成模型作为历史验证器，而是把 `model_input_generation_scenarios.csv` 当作条件先验，再用 `conditional_residual_sampler_v2` 生成新的情景分布。它是 CVAE / tabular diffusion 方向的轻量可解释替代原型：输入是战略条件和 PLPS 状态，输出是增长、margin、门店成功概率和扩张分布。

情景公平性已修正：`combined_bi_strategy` 不再获得外部竞争或配送成本改善，和其他主动战略在同一外部环境下比较；`price_war_stress`、`delivery_cost_shock` 只作为压力测试。

## 策略分布摘要

| brand | scenario_id | simulated_revenue_growth_pct_mean | simulated_expected_op_margin_pct_mean | simulated_store_success_probability_mean | revenue_growth_lift_pp | op_margin_lift_pp | success_probability_lift_pp | scenario_recommendation_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KFC | combined_bi_strategy | 4.0787 | 11.9284 | 0.688 | 1.47 | 0.6203 | 4.3887 | 0.9984 |
| KFC | membership_personalization | 3.7079 | 11.7572 | 0.6863 | 1.0992 | 0.4492 | 4.2255 | 0.8818 |
| KFC | ai_store_ops | 3.1119 | 11.5182 | 0.658 | 0.5032 | 0.2102 | 1.3906 | 0.4719 |
| KFC | pizza_hut_ownership_close | 2.987 | 11.4511 | 0.6564 | 0.3782 | 0.1431 | 1.2357 | 0.419 |
| KFC | lower_tier_franchise_expansion | 3.2395 | 11.3647 | 0.6438 | 0.6308 | 0.0567 | -0.0278 | 0.3587 |
| KFC | delivery_cost_shock | 2.7797 | 11.1106 | 0.6485 | 0.1709 | -0.1975 | 0.4424 | 0.2324 |
| KFC | baseline_2026 | 2.6087 | 11.308 | 0.6441 | 0.0 | 0.0 | 0.0 | 0.2123 |
| KFC | price_war_stress | 2.2932 | 11.1212 | 0.6296 | -0.3155 | -0.1869 | -1.444 | 0.0032 |
| Pizza Hut | combined_bi_strategy | 2.4462 | 8.9152 | 0.4108 | 1.47 | 1.8624 | 5.0507 | 1.0 |
| Pizza Hut | pizza_hut_ownership_close | 1.2817 | 8.4778 | 0.3778 | 0.3055 | 1.425 | 1.7521 | 0.5053 |
| Pizza Hut | ai_store_ops | 1.6523 | 7.5217 | 0.3864 | 0.6762 | 0.469 | 2.6111 | 0.501 |
| Pizza Hut | membership_personalization | 1.4816 | 7.3169 | 0.3887 | 0.5054 | 0.2641 | 2.8409 | 0.4759 |
| Pizza Hut | lower_tier_franchise_expansion | 1.4599 | 7.202 | 0.3682 | 0.4838 | 0.1493 | 0.7923 | 0.3383 |
| Pizza Hut | baseline_2026 | 0.9761 | 7.0528 | 0.3603 | 0.0 | 0.0 | 0.0 | 0.1703 |
| Pizza Hut | delivery_cost_shock | 1.0088 | 6.9208 | 0.3672 | 0.0327 | -0.132 | 0.6976 | 0.1646 |
| Pizza Hut | price_war_stress | 0.5651 | 6.9298 | 0.3496 | -0.4111 | -0.1229 | -1.0651 | 0.005 |

## 敏感性相关性

| brand | driver | outcome | pearson_corr |
| --- | --- | --- | --- |
| Pizza Hut | plps_solid_score | simulated_store_success_probability | 0.823 |
| KFC | plps_solid_score | simulated_store_success_probability | 0.7591 |
| KFC | plps_point_score | simulated_store_success_probability | 0.7048 |
| Pizza Hut | plps_point_score | simulated_store_success_probability | 0.591 |
| KFC | plps_solid_score | simulated_expected_op_margin_pct | 0.3974 |
| KFC | plps_solid_score | simulated_revenue_growth_pct | 0.3632 |
| Pizza Hut | plps_solid_score | simulated_expected_op_margin_pct | 0.3373 |
| KFC | plps_line_score | simulated_store_success_probability | 0.3125 |
| Pizza Hut | plps_solid_score | simulated_revenue_growth_pct | 0.3054 |
| Pizza Hut | simulated_ai_readiness_0_1 | simulated_store_success_probability | 0.2948 |
| KFC | simulated_ai_readiness_0_1 | simulated_store_success_probability | 0.2907 |
| Pizza Hut | plps_line_score | simulated_store_success_probability | 0.2573 |
| Pizza Hut | plps_plane_score | simulated_store_success_probability | 0.2102 |
| KFC | plps_point_score | simulated_revenue_growth_pct | 0.0358 |
| KFC | plps_plane_score | simulated_store_success_probability | -0.0161 |
| KFC | simulated_ai_readiness_0_1 | simulated_revenue_growth_pct | -0.0734 |
| Pizza Hut | simulated_ai_readiness_0_1 | simulated_expected_op_margin_pct | -0.0772 |
| KFC | plps_point_score | simulated_expected_op_margin_pct | -0.0868 |

## 可视化文件

- `generation_success_probability_distribution.png`
- `generation_growth_margin_frontier.png`
- `generation_scenario_recommendation_heatmap.png`
- `generation_driver_success_correlation.png`

## 结论口径

- `combined_bi_strategy` 通常在成功概率和 margin 上占优，适合作为主推荐策略。
- `price_war_stress` 和 `delivery_cost_shock` 提供 downside range，支撑答辩中的风险治理。
- Pizza Hut 交易关闭情景应继续作为条件选项，而不是 baseline。
