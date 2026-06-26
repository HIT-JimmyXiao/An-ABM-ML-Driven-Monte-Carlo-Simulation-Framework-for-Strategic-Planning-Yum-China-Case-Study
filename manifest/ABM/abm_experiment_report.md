# ABM-PLPS 真正 Mesa 智能体实验报告

## 实验定位

本报告使用 Mesa 3.x 框架实现真正的城市市场 ABM，策略主体仍为 400 个 Yum 城市品牌 agent，同时显式加入 200 个竞争者 agent、200 个消费者池 agent 和 1 个政府监管 agent。

这版 `ABM_true` 不再把 `combined_bi_strategy` 当作唯一黑盒组合，而是把五个正向杠杆拆成组件，再与四类压力画像组合：

- 策略组件数：`32`
- 压力画像数：`4`
- 总情景数：`128`

**口径边界**：
- `total_revenue_cny_b` 是城市门店代理口径的仿真收入，用于比较 lift%、排序和机制链条，不等于 YUMC 官方财报预测。
- `strategy_score` 现在优先按“同压力条件下的 baseline”来算，因此它回答的是“在该压力环境里，什么组合最优”，而不是“与无压力 baseline 比谁看起来最亮眼”。

## 组合目录与组合约束

| strategy_combo_label | active_levers | lever_count | execution_focus | execution_complexity | delivery_control_push | price_war_resilience | price_war_exposure | delivery_resilience | delivery_exposure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline strategy | baseline | 0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| AI | ai_store_ops | 1 | 1.0 | 0.0 | 0.1 | 0.22 | 0.0 | 0.3 | 0.0 |
| Delivery | delivery_control_upgrade | 1 | 1.0 | 0.0 | 0.42 | 0.1 | 0.0 | 0.28 | 0.0 |
| Lower-tier | lower_tier_franchise_expansion | 1 | 1.0 | 0.0 | 0.0 | 0.0 | 0.18 | 0.0 | 0.14 |
| Membership | membership_personalization | 1 | 1.0 | 0.0 | 0.04 | 0.18 | 0.0 | 0.08 | 0.0 |
| PH ownership | pizza_hut_ownership_close | 1 | 1.0 | 0.0 | 0.08 | 0.08 | 0.0 | 0.14 | 0.0 |
| AI + Delivery | ai_store_ops, delivery_control_upgrade | 2 | 0.995 | 0.03 | 0.44 | 0.32 | 0.0 | 0.52 | 0.0 |
| AI + Lower-tier | ai_store_ops, lower_tier_franchise_expansion | 2 | 0.989 | 0.06 | 0.1 | 0.22 | 0.18 | 0.3 | 0.14 |
| AI + Membership | ai_store_ops, membership_personalization | 2 | 0.998 | 0.01 | 0.114 | 0.4 | 0.0 | 0.38 | 0.0 |
| AI + PH ownership | ai_store_ops, pizza_hut_ownership_close | 2 | 0.993 | 0.04 | 0.128 | 0.3 | 0.0 | 0.44 | 0.0 |
| Lower-tier + Delivery | lower_tier_franchise_expansion, delivery_control_upgrade | 2 | 0.987 | 0.07 | 0.42 | 0.1 | 0.18 | 0.28 | 0.14 |
| Lower-tier + PH ownership | lower_tier_franchise_expansion, pizza_hut_ownership_close | 2 | 0.986 | 0.08 | 0.08 | 0.08 | 0.18 | 0.14 | 0.14 |
| Membership + Delivery | membership_personalization, delivery_control_upgrade | 2 | 0.996 | 0.02 | 0.434 | 0.28 | 0.0 | 0.36 | 0.0 |
| Membership + Lower-tier | membership_personalization, lower_tier_franchise_expansion | 2 | 0.991 | 0.05 | 0.04 | 0.18 | 0.18 | 0.08 | 0.14 |
| Membership + PH ownership | membership_personalization, pizza_hut_ownership_close | 2 | 0.995 | 0.03 | 0.094 | 0.26 | 0.0 | 0.22 | 0.0 |
| PH ownership + Delivery | pizza_hut_ownership_close, delivery_control_upgrade | 2 | 0.991 | 0.05 | 0.44 | 0.18 | 0.0 | 0.42 | 0.0 |
| AI + Lower-tier + Delivery | ai_store_ops, lower_tier_franchise_expansion, delivery_control_upgrade | 3 | 0.864 | 0.2 | 0.405 | 0.32 | 0.21 | 0.52 | 0.17 |
| AI + Lower-tier + PH ownership | ai_store_ops, lower_tier_franchise_expansion, pizza_hut_ownership_close | 3 | 0.862 | 0.21 | 0.118 | 0.3 | 0.21 | 0.44 | 0.17 |
| AI + Membership + Delivery | ai_store_ops, membership_personalization, delivery_control_upgrade | 3 | 0.873 | 0.15 | 0.405 | 0.48 | 0.03 | 0.52 | 0.03 |
| AI + Membership + Lower-tier | ai_store_ops, membership_personalization, lower_tier_franchise_expansion | 3 | 0.868 | 0.18 | 0.105 | 0.4 | 0.21 | 0.38 | 0.17 |
| AI + Membership + PH ownership | ai_store_ops, membership_personalization, pizza_hut_ownership_close | 3 | 0.871 | 0.16 | 0.131 | 0.48 | 0.03 | 0.52 | 0.03 |
| AI + PH ownership + Delivery | ai_store_ops, pizza_hut_ownership_close, delivery_control_upgrade | 3 | 0.868 | 0.18 | 0.405 | 0.4 | 0.03 | 0.52 | 0.03 |
| Lower-tier + PH ownership + Delivery | lower_tier_franchise_expansion, pizza_hut_ownership_close, delivery_control_upgrade | 3 | 0.86 | 0.22 | 0.405 | 0.18 | 0.21 | 0.42 | 0.17 |
| Membership + Lower-tier + Delivery | membership_personalization, lower_tier_franchise_expansion, delivery_control_upgrade | 3 | 0.866 | 0.19 | 0.399 | 0.28 | 0.21 | 0.36 | 0.17 |
| Membership + Lower-tier + PH ownership | membership_personalization, lower_tier_franchise_expansion, pizza_hut_ownership_close | 3 | 0.864 | 0.2 | 0.086 | 0.26 | 0.21 | 0.22 | 0.17 |
| Membership + PH ownership + Delivery | membership_personalization, pizza_hut_ownership_close, delivery_control_upgrade | 3 | 0.869 | 0.17 | 0.405 | 0.36 | 0.03 | 0.5 | 0.03 |
| AI + Lower-tier + PH ownership + Delivery | ai_store_ops, lower_tier_franchise_expansion, pizza_hut_ownership_close, delivery_control_upgrade | 4 | 0.76 | 0.35 | 0.37 | 0.4 | 0.24 | 0.52 | 0.2 |
| AI + Membership + Lower-tier + Delivery | ai_store_ops, membership_personalization, lower_tier_franchise_expansion, delivery_control_upgrade | 4 | 0.76 | 0.32 | 0.37 | 0.48 | 0.24 | 0.52 | 0.2 |
| AI + Membership + Lower-tier + PH ownership | ai_store_ops, membership_personalization, lower_tier_franchise_expansion, pizza_hut_ownership_close | 4 | 0.76 | 0.33 | 0.119 | 0.48 | 0.24 | 0.52 | 0.2 |
| AI + Membership + PH ownership + Delivery | ai_store_ops, membership_personalization, pizza_hut_ownership_close, delivery_control_upgrade | 4 | 0.76 | 0.3 | 0.37 | 0.48 | 0.06 | 0.52 | 0.06 |
| Membership + Lower-tier + PH ownership + Delivery | membership_personalization, lower_tier_franchise_expansion, pizza_hut_ownership_close, delivery_control_upgrade | 4 | 0.76 | 0.34 | 0.37 | 0.36 | 0.24 | 0.5 | 0.2 |
| Combined BI strategy | ai_store_ops, membership_personalization, lower_tier_franchise_expansion, pizza_hut_ownership_close, delivery_control_upgrade | 5 | 0.76 | 0.36 | 0.361 | 0.48 | 0.27 | 0.52 | 0.23 |

## Baseline 校准

| target | observed_anchor | pre_cal | post_cal | offset | note |
| --- | --- | --- | --- | --- | --- |
| revenue_growth_pct | 4.3324 | 5.2178 | 4.3347 | -0.8853 | 2025 vs 2024 observed annual revenue |
| op_margin_pct | 10.85 | 10.7662 | 10.8501 | 0.0838 | mean of latest 4 observed quarters 2024-2025 |

## 条件 SOTA 结论

- KFC | Compound pressure: `AI + Delivery` (收入 +5.88%，利润率 +1.46pp，score=0.497)
- KFC | Delivery-cost pressure: `AI + Delivery` (收入 +4.41%，利润率 +1.16pp，score=0.377)
- KFC | No pressure: `Lower-tier + Delivery` (收入 +6.16%，利润率 +0.52pp，score=0.299)
- KFC | Price-war pressure: `AI + Membership` (收入 +3.53%，利润率 +1.26pp，score=0.343)
- Pizza Hut | Compound pressure: `AI + PH ownership` (收入 +9.18%，利润率 +1.75pp，score=0.709)
- Pizza Hut | Delivery-cost pressure: `PH ownership + Delivery` (收入 +8.48%，利润率 +1.76pp，score=0.687)
- Pizza Hut | No pressure: `PH ownership + Delivery` (收入 +6.94%，利润率 +1.47pp，score=0.541)
- Pizza Hut | Price-war pressure: `Membership + PH ownership` (收入 +7.63%，利润率 +1.69pp，score=0.620)

## 各压力条件 top-3 组合

| brand | pressure_profile_label | pressure_rank | strategy_combo_label | revenue_lift_vs_pressure_baseline_pct | op_margin_lift_vs_pressure_baseline_pp | success_lift_vs_pressure_baseline_pp | strategy_score | revenue_pressure_drag_vs_same_combo_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KFC | Compound pressure | 1.0 | AI + Delivery | 5.878 | 1.458 | 8.323 | 0.497 | -14.166 |
| KFC | Compound pressure | 2.0 | AI + Membership + Delivery | 5.192 | 1.595 | 8.57 | 0.491 | -14.018 |
| KFC | Compound pressure | 3.0 | AI + Membership | 4.928 | 1.519 | 8.132 | 0.467 | -14.312 |
| KFC | Delivery-cost pressure | 1.0 | AI + Delivery | 4.41 | 1.162 | 6.162 | 0.377 | -1.797 |
| KFC | Delivery-cost pressure | 2.0 | Membership + Delivery | 3.999 | 1.111 | 6.069 | 0.357 | -2.276 |
| KFC | Delivery-cost pressure | 3.0 | PH ownership + Delivery | 4.601 | 0.829 | 5.471 | 0.34 | -2.169 |
| KFC | No pressure | 1.0 | Lower-tier + Delivery | 6.155 | 0.523 | 2.318 | 0.299 | 0.0 |
| KFC | No pressure | 2.0 | Membership + Lower-tier | 5.564 | 0.598 | 2.243 | 0.285 | 0.0 |
| KFC | No pressure | 3.0 | Membership + Lower-tier + Delivery | 4.847 | 0.622 | 2.161 | 0.261 | 0.0 |
| KFC | Price-war pressure | 1.0 | AI + Membership | 3.531 | 1.256 | 5.529 | 0.343 | -12.237 |
| KFC | Price-war pressure | 2.0 | Membership + Delivery | 3.913 | 1.119 | 5.468 | 0.342 | -12.637 |
| KFC | Price-war pressure | 3.0 | AI + Membership + Delivery | 3.488 | 1.263 | 5.479 | 0.341 | -12.193 |
| Pizza Hut | Compound pressure | 1.0 | AI + PH ownership | 9.178 | 1.753 | 13.045 | 0.709 | -15.22 |
| Pizza Hut | Compound pressure | 2.0 | PH ownership + Delivery | 9.191 | 1.636 | 12.765 | 0.699 | -15.842 |
| Pizza Hut | Compound pressure | 3.0 | AI + Membership + PH ownership | 8.861 | 1.737 | 14.284 | 0.697 | -14.628 |
| Pizza Hut | Delivery-cost pressure | 1.0 | PH ownership + Delivery | 8.476 | 1.764 | 12.718 | 0.687 | -2.804 |
| Pizza Hut | Delivery-cost pressure | 2.0 | AI + PH ownership | 7.84 | 1.785 | 11.982 | 0.667 | -2.648 |
| Pizza Hut | Delivery-cost pressure | 3.0 | Membership + PH ownership + Delivery | 7.253 | 1.613 | 12.233 | 0.633 | -2.615 |
| Pizza Hut | No pressure | 1.0 | PH ownership + Delivery | 6.943 | 1.474 | 8.654 | 0.541 | 0.0 |
| Pizza Hut | No pressure | 2.0 | Membership + PH ownership | 6.531 | 1.537 | 8.714 | 0.534 | 0.0 |
| Pizza Hut | No pressure | 3.0 | Lower-tier + PH ownership | 7.751 | 1.363 | 6.885 | 0.521 | 0.0 |
| Pizza Hut | Price-war pressure | 1.0 | Membership + PH ownership | 7.629 | 1.685 | 10.483 | 0.62 | -13.026 |
| Pizza Hut | Price-war pressure | 2.0 | AI + Membership + PH ownership | 7.095 | 1.622 | 10.67 | 0.601 | -12.282 |
| Pizza Hut | Price-war pressure | 3.0 | AI + PH ownership | 7.51 | 1.662 | 9.709 | 0.598 | -12.807 |

## Full Combo 诊断

| brand | pressure_profile_label | top_strategy_combo_label | full_combo_scenario_label | full_combo_gap_score | full_combo_is_best |
| --- | --- | --- | --- | --- | --- |
| KFC | Compound pressure | AI + Delivery | Combined BI strategy / Compound pressure | 0.254 | False |
| KFC | Delivery-cost pressure | AI + Delivery | Combined BI strategy / Delivery-cost pressure | 0.145 | False |
| KFC | No pressure | Lower-tier + Delivery | Combined BI strategy | 0.099 | False |
| KFC | Price-war pressure | AI + Membership | Combined BI strategy / Price-war pressure | 0.141 | False |
| Pizza Hut | Compound pressure | AI + PH ownership | Combined BI strategy / Compound pressure | 0.307 | False |
| Pizza Hut | Delivery-cost pressure | PH ownership + Delivery | Combined BI strategy / Delivery-cost pressure | 0.255 | False |
| Pizza Hut | No pressure | PH ownership + Delivery | Combined BI strategy | 0.148 | False |
| Pizza Hut | Price-war pressure | Membership + PH ownership | Combined BI strategy / Price-war pressure | 0.241 | False |

## 条件前沿 (2028)

| brand | pressure_profile_label | strategy_combo_label | total_revenue_cny_b | op_margin_pct | revenue_lift_vs_pressure_baseline_pct | op_margin_lift_vs_pressure_baseline_pp | strategy_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KFC | Compound pressure | AI + Delivery | 127.619 | 8.472 | 5.878 | 1.458 | 0.497 |
| KFC | Compound pressure | AI + Membership + Delivery | 126.791 | 8.609 | 5.192 | 1.595 | 0.491 |
| KFC | Compound pressure | AI + Membership | 126.473 | 8.533 | 4.928 | 1.519 | 0.467 |
| KFC | Compound pressure | Membership + Delivery | 126.853 | 8.387 | 5.243 | 1.373 | 0.461 |
| KFC | Compound pressure | AI + Membership + PH ownership | 126.688 | 8.396 | 5.106 | 1.382 | 0.457 |
| KFC | Delivery-cost pressure | AI + Delivery | 146.008 | 12.313 | 4.41 | 1.162 | 0.377 |
| KFC | Delivery-cost pressure | Membership + Delivery | 145.434 | 12.262 | 3.999 | 1.111 | 0.357 |
| KFC | Delivery-cost pressure | PH ownership + Delivery | 146.275 | 11.98 | 4.601 | 0.829 | 0.34 |
| KFC | Delivery-cost pressure | AI + Membership + Delivery | 144.504 | 12.35 | 3.334 | 1.199 | 0.333 |
| KFC | Delivery-cost pressure | AI + Membership | 144.188 | 12.304 | 3.108 | 1.153 | 0.318 |
| KFC | No pressure | Lower-tier + Delivery | 153.826 | 12.04 | 6.155 | 0.523 | 0.299 |
| KFC | No pressure | Membership + Lower-tier | 152.97 | 12.114 | 5.564 | 0.598 | 0.285 |
| KFC | No pressure | Membership + Lower-tier + Delivery | 151.93 | 12.138 | 4.847 | 0.622 | 0.261 |
| KFC | No pressure | AI + Lower-tier | 152.622 | 12.056 | 5.325 | 0.539 | 0.242 |
| KFC | No pressure | Lower-tier + PH ownership | 152.823 | 11.773 | 5.463 | 0.257 | 0.238 |
| KFC | Price-war pressure | AI + Membership | 129.536 | 8.636 | 3.531 | 1.256 | 0.343 |
| KFC | Price-war pressure | Membership + Delivery | 130.014 | 8.5 | 3.913 | 1.119 | 0.342 |
| KFC | Price-war pressure | AI + Membership + Delivery | 129.483 | 8.643 | 3.488 | 1.263 | 0.341 |
| KFC | Price-war pressure | AI + Delivery | 130.065 | 8.474 | 3.953 | 1.094 | 0.333 |
| KFC | Price-war pressure | AI + Membership + PH ownership | 129.423 | 8.434 | 3.441 | 1.053 | 0.309 |
| Pizza Hut | Compound pressure | AI + PH ownership | 30.362 | 5.582 | 9.178 | 1.753 | 0.709 |
| Pizza Hut | Compound pressure | PH ownership + Delivery | 30.366 | 5.464 | 9.191 | 1.636 | 0.699 |
| Pizza Hut | Compound pressure | AI + Membership + PH ownership | 30.274 | 5.566 | 8.861 | 1.737 | 0.697 |
| Pizza Hut | Compound pressure | AI + PH ownership + Delivery | 30.222 | 5.448 | 8.672 | 1.619 | 0.681 |

## 敏感性检验 (P10/P50/P90)

| scenario_id | scenario_label | strategy_combo_id | strategy_combo_label | pressure_profile_id | pressure_profile_label | brand | level_7 | op_margin_pct | total_revenue_cny_b | store_success_rate | pct_cities_in_price_war | pct_competitors_in_price_war | avg_competitor_share | avg_consumer_trust_index | avg_delivery_control_index | avg_owned_delivery_mix |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ai_store_ops__delivery_control_upgrade__compound_pressure | AI + Delivery / Compound pressure | ai_store_ops__delivery_control_upgrade | AI + Delivery | compound_pressure | Compound pressure | KFC | 0.1 | 8.134 | 126.429 | 0.784 | 1.0 | 1.0 | 0.386 | 0.482 | 0.812 | 0.426 |
| ai_store_ops__delivery_control_upgrade__compound_pressure | AI + Delivery / Compound pressure | ai_store_ops__delivery_control_upgrade | AI + Delivery | compound_pressure | Compound pressure | KFC | 0.5 | 8.474 | 128.246 | 0.784 | 1.0 | 1.0 | 0.386 | 0.484 | 0.812 | 0.426 |
| ai_store_ops__delivery_control_upgrade__compound_pressure | AI + Delivery / Compound pressure | ai_store_ops__delivery_control_upgrade | AI + Delivery | compound_pressure | Compound pressure | KFC | 0.9 | 8.745 | 129.742 | 0.784 | 1.0 | 1.0 | 0.386 | 0.485 | 0.812 | 0.427 |
| ai_store_ops__delivery_control_upgrade__compound_pressure | AI + Delivery / Compound pressure | ai_store_ops__delivery_control_upgrade | AI + Delivery | compound_pressure | Compound pressure | Pizza Hut | 0.1 | 4.076 | 28.973 | 0.402 | 0.98 | 1.0 | 0.386 | 0.482 | 0.467 | 0.204 |
| ai_store_ops__delivery_control_upgrade__compound_pressure | AI + Delivery / Compound pressure | ai_store_ops__delivery_control_upgrade | AI + Delivery | compound_pressure | Compound pressure | Pizza Hut | 0.5 | 4.308 | 29.551 | 0.402 | 0.98 | 1.0 | 0.386 | 0.484 | 0.467 | 0.204 |
| ai_store_ops__delivery_control_upgrade__compound_pressure | AI + Delivery / Compound pressure | ai_store_ops__delivery_control_upgrade | AI + Delivery | compound_pressure | Compound pressure | Pizza Hut | 0.9 | 4.577 | 29.972 | 0.403 | 0.985 | 1.0 | 0.386 | 0.485 | 0.468 | 0.205 |
| ai_store_ops__delivery_control_upgrade__delivery_cost_pressure | AI + Delivery / Delivery-cost pressure | ai_store_ops__delivery_control_upgrade | AI + Delivery | delivery_cost_pressure | Delivery-cost pressure | KFC | 0.1 | 11.791 | 145.142 | 0.835 | 0.0 | 0.0 | 0.361 | 0.614 | 0.812 | 0.427 |
| ai_store_ops__delivery_control_upgrade__delivery_cost_pressure | AI + Delivery / Delivery-cost pressure | ai_store_ops__delivery_control_upgrade | AI + Delivery | delivery_cost_pressure | Delivery-cost pressure | KFC | 0.5 | 12.181 | 145.486 | 0.835 | 0.0 | 0.0 | 0.361 | 0.623 | 0.812 | 0.427 |
| ai_store_ops__delivery_control_upgrade__delivery_cost_pressure | AI + Delivery / Delivery-cost pressure | ai_store_ops__delivery_control_upgrade | AI + Delivery | delivery_cost_pressure | Delivery-cost pressure | KFC | 0.9 | 12.727 | 148.597 | 0.835 | 0.0 | 0.0 | 0.362 | 0.627 | 0.813 | 0.428 |
| ai_store_ops__delivery_control_upgrade__delivery_cost_pressure | AI + Delivery / Delivery-cost pressure | ai_store_ops__delivery_control_upgrade | AI + Delivery | delivery_cost_pressure | Delivery-cost pressure | Pizza Hut | 0.1 | 7.187 | 33.593 | 0.468 | 0.035 | 0.0 | 0.361 | 0.614 | 0.467 | 0.204 |
| ai_store_ops__delivery_control_upgrade__delivery_cost_pressure | AI + Delivery / Delivery-cost pressure | ai_store_ops__delivery_control_upgrade | AI + Delivery | delivery_cost_pressure | Delivery-cost pressure | Pizza Hut | 0.5 | 7.395 | 33.659 | 0.469 | 0.035 | 0.0 | 0.361 | 0.623 | 0.467 | 0.205 |
| ai_store_ops__delivery_control_upgrade__delivery_cost_pressure | AI + Delivery / Delivery-cost pressure | ai_store_ops__delivery_control_upgrade | AI + Delivery | delivery_cost_pressure | Delivery-cost pressure | Pizza Hut | 0.9 | 8.042 | 34.24 | 0.469 | 0.035 | 0.0 | 0.362 | 0.627 | 0.467 | 0.205 |
| ai_store_ops__membership_personalization__price_war_pressure | AI + Membership / Price-war pressure | ai_store_ops__membership_personalization | AI + Membership | price_war_pressure | Price-war pressure | KFC | 0.1 | 8.369 | 127.9 | 0.79 | 1.0 | 1.0 | 0.385 | 0.479 | 0.792 | 0.424 |
| ai_store_ops__membership_personalization__price_war_pressure | AI + Membership / Price-war pressure | ai_store_ops__membership_personalization | AI + Membership | price_war_pressure | Price-war pressure | KFC | 0.5 | 8.532 | 129.698 | 0.79 | 1.0 | 1.0 | 0.385 | 0.482 | 0.792 | 0.425 |
| ai_store_ops__membership_personalization__price_war_pressure | AI + Membership / Price-war pressure | ai_store_ops__membership_personalization | AI + Membership | price_war_pressure | Price-war pressure | KFC | 0.9 | 8.93 | 132.092 | 0.79 | 1.0 | 1.0 | 0.386 | 0.484 | 0.793 | 0.425 |
| ai_store_ops__membership_personalization__price_war_pressure | AI + Membership / Price-war pressure | ai_store_ops__membership_personalization | AI + Membership | price_war_pressure | Price-war pressure | Pizza Hut | 0.1 | 4.259 | 29.63 | 0.41 | 0.98 | 1.0 | 0.385 | 0.479 | 0.45 | 0.2 |
| ai_store_ops__membership_personalization__price_war_pressure | AI + Membership / Price-war pressure | ai_store_ops__membership_personalization | AI + Membership | price_war_pressure | Price-war pressure | Pizza Hut | 0.5 | 4.452 | 30.121 | 0.411 | 0.98 | 1.0 | 0.385 | 0.482 | 0.451 | 0.2 |
| ai_store_ops__membership_personalization__price_war_pressure | AI + Membership / Price-war pressure | ai_store_ops__membership_personalization | AI + Membership | price_war_pressure | Price-war pressure | Pizza Hut | 0.9 | 4.752 | 30.847 | 0.411 | 0.98 | 1.0 | 0.386 | 0.484 | 0.451 | 0.2 |
| ai_store_ops__pizza_hut_ownership_close__compound_pressure | AI + PH ownership / Compound pressure | ai_store_ops__pizza_hut_ownership_close | AI + PH ownership | compound_pressure | Compound pressure | KFC | 0.1 | 7.814 | 125.459 | 0.768 | 1.0 | 1.0 | 0.385 | 0.469 | 0.785 | 0.404 |
| ai_store_ops__pizza_hut_ownership_close__compound_pressure | AI + PH ownership / Compound pressure | ai_store_ops__pizza_hut_ownership_close | AI + PH ownership | compound_pressure | Compound pressure | KFC | 0.5 | 8.199 | 127.902 | 0.768 | 1.0 | 1.0 | 0.386 | 0.483 | 0.786 | 0.405 |
| ai_store_ops__pizza_hut_ownership_close__compound_pressure | AI + PH ownership / Compound pressure | ai_store_ops__pizza_hut_ownership_close | AI + PH ownership | compound_pressure | Compound pressure | KFC | 0.9 | 8.699 | 128.656 | 0.768 | 1.0 | 1.0 | 0.386 | 0.484 | 0.786 | 0.405 |
| ai_store_ops__pizza_hut_ownership_close__compound_pressure | AI + PH ownership / Compound pressure | ai_store_ops__pizza_hut_ownership_close | AI + PH ownership | compound_pressure | Compound pressure | Pizza Hut | 0.1 | 5.136 | 30.171 | 0.426 | 0.975 | 1.0 | 0.385 | 0.469 | 0.46 | 0.194 |
| ai_store_ops__pizza_hut_ownership_close__compound_pressure | AI + PH ownership / Compound pressure | ai_store_ops__pizza_hut_ownership_close | AI + PH ownership | compound_pressure | Compound pressure | Pizza Hut | 0.5 | 5.46 | 30.663 | 0.426 | 0.975 | 1.0 | 0.386 | 0.483 | 0.46 | 0.195 |
| ai_store_ops__pizza_hut_ownership_close__compound_pressure | AI + PH ownership / Compound pressure | ai_store_ops__pizza_hut_ownership_close | AI + PH ownership | compound_pressure | Compound pressure | Pizza Hut | 0.9 | 6.002 | 30.879 | 0.427 | 0.98 | 1.0 | 0.386 | 0.484 | 0.461 | 0.195 |
| baseline_2026 | Baseline 2026 | baseline_strategy | Baseline strategy | no_pressure | No pressure | KFC | 0.1 | 11.339 | 144.853 | 0.808 | 0.0 | 0.0 | 0.368 | 0.618 | 0.772 | 0.414 |
| baseline_2026 | Baseline 2026 | baseline_strategy | Baseline strategy | no_pressure | No pressure | KFC | 0.5 | 11.705 | 146.87 | 0.808 | 0.0 | 0.0 | 0.368 | 0.619 | 0.772 | 0.414 |
| baseline_2026 | Baseline 2026 | baseline_strategy | Baseline strategy | no_pressure | No pressure | KFC | 0.9 | 11.868 | 148.376 | 0.808 | 0.0 | 0.0 | 0.368 | 0.62 | 0.773 | 0.415 |
| baseline_2026 | Baseline 2026 | baseline_strategy | Baseline strategy | no_pressure | No pressure | Pizza Hut | 0.1 | 7.219 | 33.802 | 0.425 | 0.035 | 0.0 | 0.368 | 0.618 | 0.438 | 0.193 |
| baseline_2026 | Baseline 2026 | baseline_strategy | Baseline strategy | no_pressure | No pressure | Pizza Hut | 0.5 | 7.451 | 34.264 | 0.425 | 0.035 | 0.0 | 0.368 | 0.619 | 0.438 | 0.193 |
| baseline_2026 | Baseline 2026 | baseline_strategy | Baseline strategy | no_pressure | No pressure | Pizza Hut | 0.9 | 7.776 | 34.546 | 0.425 | 0.035 | 0.0 | 0.368 | 0.62 | 0.439 | 0.194 |
| combined_bi_strategy | Combined BI strategy | combined_bi_strategy | Combined BI strategy | no_pressure | No pressure | KFC | 0.1 | 11.917 | 148.814 | 0.822 | 0.0 | 0.0 | 0.355 | 0.625 | 0.798 | 0.428 |
| combined_bi_strategy | Combined BI strategy | combined_bi_strategy | Combined BI strategy | no_pressure | No pressure | KFC | 0.5 | 12.029 | 150.48 | 0.822 | 0.0 | 0.0 | 0.355 | 0.626 | 0.799 | 0.428 |
| combined_bi_strategy | Combined BI strategy | combined_bi_strategy | Combined BI strategy | no_pressure | No pressure | KFC | 0.9 | 12.652 | 150.927 | 0.823 | 0.0 | 0.0 | 0.355 | 0.627 | 0.799 | 0.429 |
| combined_bi_strategy | Combined BI strategy | combined_bi_strategy | Combined BI strategy | no_pressure | No pressure | Pizza Hut | 0.1 | 8.206 | 35.385 | 0.484 | 0.035 | 0.0 | 0.355 | 0.625 | 0.465 | 0.208 |
| combined_bi_strategy | Combined BI strategy | combined_bi_strategy | Combined BI strategy | no_pressure | No pressure | Pizza Hut | 0.5 | 8.304 | 35.604 | 0.484 | 0.035 | 0.0 | 0.355 | 0.626 | 0.465 | 0.208 |
| combined_bi_strategy | Combined BI strategy | combined_bi_strategy | Combined BI strategy | no_pressure | No pressure | Pizza Hut | 0.9 | 8.926 | 35.827 | 0.485 | 0.035 | 0.0 | 0.355 | 0.627 | 0.466 | 0.208 |

## 宏观涌现指标

| brand | scenario_label | market_share_shift_pp | membership_gain_pp | success_rate_gain_pp | peak_price_war_city_pct | competitor_price_cut_peak_pct | consumer_trust_shift_pp | delivery_control_gain_pp | dominant_emergence_mechanism | emergence_strength_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KFC | Membership + Delivery | 1.577 | 6.419 | 3.437 | 0.0 | 0.0 | 2.866 | 3.441 | consumer utility migration | 0.516 |
| KFC | Membership + Lower-tier | 1.876 | 5.954 | 3.369 | 0.0 | 0.0 | 2.595 | 2.738 | consumer utility migration | 0.512 |
| KFC | Membership + Delivery / Delivery-cost pressure | 1.53 | 6.419 | 3.513 | 0.0 | 0.0 | 2.804 | 2.991 | consumer utility migration | 0.508 |
| KFC | AI + Membership | 1.507 | 6.112 | 3.521 | 0.0 | 0.0 | 2.734 | 2.929 | consumer utility migration | 0.505 |
| KFC | Membership + Lower-tier + Delivery | 1.834 | 5.762 | 3.378 | 0.0 | 0.0 | 2.693 | 3.062 | consumer utility migration | 0.503 |
| KFC | AI + Membership + Delivery | 1.513 | 5.791 | 3.542 | 0.0 | 0.0 | 2.767 | 3.125 | consumer utility migration | 0.492 |
| KFC | Membership + PH ownership | 1.465 | 6.092 | 3.534 | 0.0 | 0.0 | 2.827 | 2.843 | consumer utility migration | 0.492 |
| KFC | AI + Membership / Delivery-cost pressure | 1.45 | 6.112 | 3.396 | 0.0 | 0.0 | 2.665 | 2.421 | consumer utility migration | 0.49 |
| Pizza Hut | Membership + PH ownership | 0.674 | 7.985 | 6.087 | 3.5 | 0.0 | 2.827 | 2.48 | trust feedback loop | 0.691 |
| Pizza Hut | Membership + PH ownership / Delivery-cost pressure | 0.628 | 7.985 | 6.0 | 3.5 | 0.0 | 2.749 | 2.112 | trust feedback loop | 0.682 |
| Pizza Hut | Membership + PH ownership + Delivery | 0.625 | 7.198 | 6.07 | 3.5 | 0.0 | 2.853 | 3.158 | trust feedback loop | 0.664 |
| Pizza Hut | AI + Membership + PH ownership | 0.618 | 6.95 | 6.142 | 3.5 | 0.0 | 2.763 | 2.359 | trust feedback loop | 0.664 |
| Pizza Hut | Membership + PH ownership + Delivery / Delivery-cost pressure | 0.611 | 7.198 | 6.024 | 3.5 | 0.0 | 2.796 | 2.886 | trust feedback loop | 0.659 |
| Pizza Hut | PH ownership + Delivery | 0.665 | 6.574 | 6.14 | 3.5 | 0.0 | 2.823 | 3.728 | trust feedback loop | 0.658 |
| Pizza Hut | AI + Membership + PH ownership / Delivery-cost pressure | 0.605 | 6.95 | 6.094 | 3.5 | 0.0 | 2.701 | 2.068 | trust feedback loop | 0.658 |
| Pizza Hut | PH ownership + Delivery / Delivery-cost pressure | 0.637 | 6.573 | 6.094 | 3.5 | 0.0 | 2.764 | 3.443 | trust feedback loop | 0.652 |

## 可视化文件

- `abm_kfc_pressure_combo_heatmap.png`
- `abm_ph_pressure_combo_heatmap.png`
- `abm_pressure_top_strategy_frontier.png`
- `abm_full_combo_gap_by_pressure.png`
- `abm_sensitivity_margin_distribution.png`
- `abm_plps_layer_scores.png`
- `abm_city_expansion_candidates.png`
- `abm_true_emergence_dynamics.png`

## 答辩口径

- 这版 ABM 的核心修正不是“再多加几个场景”，而是把组合逻辑改成组件化，可回答“什么压力下什么组合最好”。
- 组合并非无成本叠加：代码里显式加入了 `execution_focus` 与 `execution_complexity`，避免“策略越多越好”的结构性偏置。
- 压力适配也不是口头解释，而是通过 `price_war_resilience/exposure` 与 `delivery_resilience/exposure` 进入扩张成功率、收入增速与利润率方程。
- 因此 `combined_bi_strategy` 若仍然领先，表示它在该条件下经受了复杂度和压力适配的检验；若不领先，说明更聚焦的组合更有效。
