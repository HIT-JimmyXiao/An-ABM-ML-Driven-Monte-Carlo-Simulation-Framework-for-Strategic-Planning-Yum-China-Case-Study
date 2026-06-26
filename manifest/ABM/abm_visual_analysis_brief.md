# ABM 可视化分析摘要

## 核心结论

- 这组图不再把“全组合空间”和“条件最优故事”混在一张图里讲。
- `abm_strategy_atlas` 负责完整展示组合空间，`abm_winner_storyboard` 负责放大结论，`abm_supporting_evidence` 负责证明 FULL 为什么输。
- 当前可视化把所有非 baseline 组合编码为结构化 chips，而不是长文本堆叠。

## 条件最优组合

### KFC
- No pressure: `Lower-tier + Delivery` | 收入 +6.15% | 利润率 +0.52pp | score=0.299
- Price-war pressure: `AI + Membership` | 收入 +3.53% | 利润率 +1.26pp | score=0.343
- Delivery-cost pressure: `AI + Delivery` | 收入 +4.41% | 利润率 +1.16pp | score=0.377
- Compound pressure: `AI + Delivery` | 收入 +5.88% | 利润率 +1.46pp | score=0.497

### Pizza Hut
- No pressure: `PH ownership + Delivery` | 收入 +6.94% | 利润率 +1.47pp | score=0.541
- Price-war pressure: `Membership + PH ownership` | 收入 +7.63% | 利润率 +1.68pp | score=0.620
- Delivery-cost pressure: `PH ownership + Delivery` | 收入 +8.48% | 利润率 +1.76pp | score=0.687
- Compound pressure: `AI + PH ownership` | 收入 +9.18% | 利润率 +1.75pp | score=0.709


## FULL 组合差距

| brand | pressure_profile_label | top_strategy_combo_label | full_combo_gap_score |
| --- | --- | --- | --- |
| KFC | Compound pressure | AI + Delivery | 0.2543875126989405 |
| KFC | Delivery-cost pressure | AI + Delivery | 0.1446125897873325 |
| KFC | No pressure | Lower-tier + Delivery | 0.0992706264545315 |
| KFC | Price-war pressure | AI + Membership | 0.1413112228609065 |
| Pizza Hut | Compound pressure | AI + PH ownership | 0.3070397591830838 |
| Pizza Hut | Delivery-cost pressure | PH ownership + Delivery | 0.2552361628683932 |
| Pizza Hut | No pressure | PH ownership + Delivery | 0.1482534916282207 |
| Pizza Hut | Price-war pressure | Membership + PH ownership | 0.2409008620812292 |

## 图件清单

- `abm_strategy_atlas.svg/.pdf/.png/.tiff`
- `abm_winner_storyboard.svg/.pdf/.png/.tiff`
- `abm_supporting_evidence.svg/.pdf/.png/.tiff`
