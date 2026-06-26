# ABM_true 汇报精要

## 一句话结论

`ABM_true` 的核心发现不是“策略叠加越多越好”，而是 **5 个战略支柱在不同压力环境下需要重新组合**；在本次 `32 个组合 × 4 个压力画像 = 128 个场景` 的搜索里，`combined_bi_strategy` 在 8 个品牌-压力单元里 **0 次排名第一**。

## 研究设计

- 模型：Mesa 3.x 真正 ABM，`400` 个 Yum 城市品牌 agent + `200` 个竞争者 agent + `200` 个消费者池 agent + `1` 个政府 agent。
- 组合空间：五个正向杠杆组件化后形成 `32` 个策略组合。
- 五大战略：`AI Store Ops`、`Membership Data Intelligence`、`Precision Lower-Tier Expansion`、`Delivery Control Upgrade`、`Pizza Hut Brand Integration`。
- 压力空间：`No pressure`、`Price-war pressure`、`Delivery-cost pressure`、`Compound pressure`。
- 评价口径：`strategy_score` 按“同压力条件下 baseline”比较，因此直接回答“该条件下哪种组合最优”。

## 核心汇报结果

### KFC 条件最优策略

| 压力条件 | 最优组合 | 收入提升 vs 同压力 baseline | 利润率提升 vs 同压力 baseline | 结论 |
| --- | --- | ---: | ---: | --- |
| 无压力 | Lower-tier + Delivery | +6.15% | +0.52pp | 平时优先做高质量扩张 + 履约控制 |
| 价格战压力 | AI + Membership | +3.53% | +1.26pp | 价格战下仍是 AI 提效 + 会员锁客最抗打 |
| 配送成本压力 | AI + Delivery | +4.41% | +1.16pp | 配送成本上行时要把效率和履约一起抓 |
| 复合压力 | AI + Delivery | +5.88% | +1.46pp | 强压环境下，AI + Delivery 是主防守组合 |

### Pizza Hut 条件最优策略

| 压力条件 | 最优组合 | 收入提升 vs 同压力 baseline | 利润率提升 vs 同压力 baseline | 结论 |
| --- | --- | ---: | ---: | --- |
| 无压力 | PH ownership + Delivery | +6.94% | +1.47pp | 平时最优是资产整合 + 履约控制 |
| 价格战压力 | Membership + PH ownership | +7.63% | +1.68pp | 价格战时会员粘性和品牌整合更有效 |
| 配送成本压力 | PH ownership + Delivery | +8.48% | +1.76pp | 配送压力下 Delivery 升级变成显性支柱 |
| 复合压力 | AI + PH ownership | +9.18% | +1.75pp | 复合压力下效率 + 资产整合最强 |

## 最重要的新发现

1. `Delivery Control Upgrade` 不是装饰性第五支柱，而是实质改变最优组合的关键维度。
2. KFC 的胜出组合切换更频繁，说明它更依赖压力适配。
3. Pizza Hut 的胜出逻辑更稳定，核心围绕 `PH ownership` 展开，再按压力决定叠加 `Delivery`、`Membership` 或 `AI`。

## 为什么 Full Combo 没赢

本次模型显式加入了以下两类现实约束，所以 `combined_bi_strategy` 不再天然占优：

1. `execution_focus` 与 `execution_complexity`
杠杆越多，协同摩擦越大，执行越容易分散。

2. 压力适配不是对称的
不同组合在 `price_war_resilience/exposure` 与 `delivery_resilience/exposure` 上表现不同，因此压力环境改变后，最优组合会切换。

## 管理层可直接拿去讲的三句话

1. KFC 不该追求“全都做”，而应在 `Lower-tier + Delivery`、`AI + Membership`、`AI + Delivery` 之间按压力切换。
2. Pizza Hut 的主轴不是单纯扩张，而是围绕 `PH ownership` 做资产整合，再按压力叠加 `Delivery`、`Membership` 或 `AI`。
3. 这版 ABM 的战略意义不在于找一个万能方案，而在于建立“压力-组合匹配表”。

## 模型可信度

- baseline 校准后，收入增速锚点约 `4.335%`，利润率锚点约 `10.850%`。
- `FULL` 相对条件最优组合的 score gap 在 8 个单元里全部为正，平均 gap 约 `0.199`。
- 新引入的 Delivery 杠杆不是口头叙事，而是已经进入 `delivery_mix / self_delivery_control / delivery_control_index` 的动态更新方程。
