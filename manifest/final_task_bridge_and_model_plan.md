# 百胜中国 Final Project 修正版方案

## 1. Final 任务与评分对齐

本项目不是普通案例分析，而是：

1. 用 BI 时代关键成功因素 KSFs 建立公司绩效仿真模型。
2. 用历史真实数据做 validity test。
3. 基于模型结果提出 `BI Strategy 2026` pitch。
4. 能回答 TMT/观众关于变量、模型、AI 技术和战略可行性的追问。

评分映射：

| 评分项 | 交付物 | 防守重点 |
| --- | --- | --- |
| Simulation Model | ABM-PLPS 主模型 + 官方历史校准 | 变量来自课程理论和 mid-term 证据，不是拍脑袋。 |
| AI Technology | LLM Agent 工作流 + ABM 仿真智能体 | 明确区分“AI agent pipeline”和“ABM agent”。 |
| Validity Test | `final/data/model_ready/model_input_ml_training_panel.csv` 官方观测行历史拟合 | 不用模拟数据验证模拟数据，模拟城市表只做情景输入。 |
| Defense | 模型结果到战略建议的链条 | 每个战略建议都能回到模型变量。 |
| Challenge | 针对其他组的模型追问 | 问 KSF、历史验证、AI 是否真有用、战略是否由模型推出。 |

## 2. 与 Mid-Term 的呼应

mid-term 已经完成“百胜中国从连锁餐饮走向 AI-enabled operating system”的叙事。final 不应重复讲故事，而要把故事变成模型。

| Mid-term 论点 | Final 模型化 |
| --- | --- |
| 物理门店规模形成标准化基础 | Point 层：`StoreAgent`、门店密度、单店收入、门店利润率 |
| 供应链、配送和运营流程形成线性协同 | Line 层：供应链效率、配送占比、库存/排班/履约成本 |
| 会员、超级 APP 和数字订单形成私域平台 | Plane 层：会员数、数字订单占比、会员销售占比、个性化能力 |
| 多品牌、AI、供应链和数据形成生态 | Solid 层：品牌组合协同、加盟治理、AI readiness、生态韧性 |
| AI 的价值是同时升 V 降 C | 输出变量：收入增长、同店销售、交易增长、OP margin、restaurant margin |

## 3. 最强课程理论：ABM + PLPS

修正版主线：**用 PLPS 定义仿真层级，用 ABM 表达层级之间的互动。**

### Point：单店层

对象：KFC/Pizza Hut 单店。

关键变量：

- 城市层级、门店面积、门店密度。
- 客流、客单价、配送占比。
- 劳动力效率、库存损耗、租金压力。
- Q-Smart / AI 操作能力。

含义：回答“单店是否赚钱、是否适合继续扩张”。

### Line：价值链层

对象：供应链、配送、门店运营流程。

关键变量：

- 配送销售增长和配送 mix。
- 供应链协同强度。
- AI 排班、库存预测、食品安全巡检。
- 加盟扩张带来的治理成本。

含义：回答“规模扩张是否带来成本效率，还是带来复杂度失控”。

### Plane：平台层

对象：会员平台、数字订单平台、私域渠道。

关键变量：

- 活跃会员、注册会员。
- 数字订单占比。
- 会员销售占比。
- 个性化券和复购提升能力。

含义：回答“百胜是否从卖餐变成经营会员生命周期”。

### Solid：生态层

对象：多品牌组合、供应商、外卖渠道、加盟商、AI 技术伙伴。

关键变量：

- KFC / Pizza Hut / 其他品牌协同。
- 竞品密度。
- 外部冲击：价格战、食安事件、配送成本、消费降级。
- Pizza Hut 品牌所有权交易情景。

含义：回答“百胜是否形成难以模仿的数据-运营-生态复合护城河”。

## 4. 模型优先级修正

原计划三路模型并行风险过高。修正为：

### 主线：ABM-PLPS 仿真

这是必须完成的模型。它最符合课程要求中的 `AI Agent + Simulation Model`，且最容易解释。

核心智能体：

- `StoreAgent`：门店经营主体，对应 Point。
- `ValueChainAgent`：供应链/配送/运营流程，对应 Line。
- `PlatformAgent`：会员和数字订单平台，对应 Plane。
- `EcosystemAgent`：竞争、加盟、外部冲击和品牌组合，对应 Solid。
- `StrategyAgent`：设置 AI 投入、扩张速度、价格策略、Pizza Hut 交易情景。

### 辅线：ML baseline

只做轻量模型，不做复杂 LSTM 起步。

推荐顺序：

1. Ridge / ElasticNet，预测 OP margin / restaurant margin / 同店销售。
2. RandomForest / XGBoost 做非线性对照，但限制树深避免小样本过拟合。
3. Rolling / expanding window 回测，明确展示训练窗口和留出季度。

LSTM/GRU 只放 appendix 或技术 demo，不承担核心 validity。原因是当前真实历史面板只有 29 个公司季度样本，本质是一条短时间序列，直接上深度模型会过拟合且难解释。

### 附录：生成模型

生成模型不作为核心评分路径。最多作为 appendix 或 scenario generator：

- 用 CVAE / Tabular diffusion 生成不同战略下的可能门店结果分布。
- 不用它承担 validity test。
- 不用它回答“AI Agent 具体做了什么”的核心问题。

## 5. 数据层 correction_2 修正

`final/instruction/correction_2.md` 的合理问题已经吸收到数据方案中。核心原则是：**找不到公开真值的数据可以填充，但必须报告填充逻辑、锚点和使用边界。**

### 5.1 当前模型入口

| 模型线 | 文件 | 规模 | 使用方式 |
| --- | --- | ---: | --- |
| 三线共用主表 | `final/data/model_ready/master_city_brand_year_panel.csv` | 6,400 行 / 71 列 | 2010-2025 年城市-品牌长面板，用于趋势、ABM 初始化和情景生成。 |
| ABM-PLPS | `final/data/model_ready/model_input_abm_city_brand_panel.csv` | 400 行 / 94 列 | 2025 年城市-品牌 ABM 输入，含兼容旧字段名、PLPS 分数、竞争压力、AI readiness。 |
| ML baseline | `final/data/model_ready/model_input_ml_training_panel.csv` | 29 行 / 69 列 | 公司季度面板，含 `*_observed_flag` 与 `*_fill_method`。 |
| 生成/Monte Carlo | `final/data/model_ready/model_input_generation_scenarios.csv` | 9,600 行 / 24 列 | 条件情景样本，只做战略推演，不做历史 validity。 |
| 填充报告 | `final/data/data_gap_and_fill_report.csv` | 9 行 / 8 列 | 逐项说明找不到真实数据时怎么填、用什么锚点、能否用于 validity。 |

### 5.2 ML 历史锚点修正

原问题：2019-2023 的 `active_members_m`、`digital_order_share_pct`、`member_sales_share_pct`、`kfc_store_count` 等字段被 2025/2026 的终态值横向填满，导致时间趋势失真。

修正：

- `digital_order_share_pct` 使用 `src/readme.md` 和 PDF 中的 KFC/Pizza Hut 历史锚点，再做品牌加权代理和季度插值。
- `member_sales_share_pct` 使用 2017/2018/2019/2020Q2 的会员销售贡献锚点。
- `delivery_sales_mix_pct` 使用 2017-2020Q2 外卖占比锚点并接入 2025-2026 官方值。
- `kfc_store_count` 与 `pizza_hut_store_count` 的缺失季度使用年度官方门店锚点，而不是后年门店数。
- `active_members_m` 早期没有完全一致的公司 active-member 披露，因此使用 KFC 会员数作为 best available membership activity proxy，并在 `membership_fill_method` 与 `data_gap_and_fill_report.csv` 中报告。

这意味着 ML baseline 可以学习“数字化/会员/门店规模逐步变化”的趋势，而不是学习一个被错误拉平的时间序列。

### 5.3 城市门店数随机性与确定性锚点

公开数据没有真实城市级 KFC/Pizza Hut 门店 census。现在处理方式是：

```text
raw_city_store_count
→ deterministic seeded jitter
→ jittered_city_store_count_pre_calibration
→ calibrate to official national annual brand total
→ calibrated_city_store_count
```

关键字段：

- `city_store_random_seed`：由 year、brand、province、city 固定生成，保证可复现。
- `stochastic_store_jitter_multiplier`：城市门店分配随机扰动倍数。
- `jittered_city_store_count_pre_calibration`：扰动后的城市门店数。
- `jittered_to_official_calibration_factor`：校准回官方全国总量的系数。
- `calibrated_city_store_count`：最终模型使用门店数。

答辩口径：

> We inject deterministic stochasticity at the city-allocation layer to avoid a falsely deterministic city map, but every brand-year total is still calibrated back to official national store-count anchors.

### 5.4 PLPS 分数边界

PLPS 分数不是观测事实，不应被包装成真实测量精度。现在 `model_input_abm_city_brand_panel.csv` 中加入：

- `city_active_members_proxy_m`
- `city_active_member_penetration_proxy`
- `score_truth_level`

`plane_platform_score_0_1` 不再只由品牌固定值决定，而加入城市会员代理和城市线级差异。展示时应称为 relative simulation index，而不是真实绩效指标。

### 5.5 ML 样本规模限制

`model_input_ml_training_panel.csv` 只有 29 个公司季度样本，是单公司单序列。正式实验优先级应为：

1. Ridge / ElasticNet / RandomForest / XGBoost 小样本 baseline。
2. 简单 rolling / expanding window 回测。
3. LSTM/GRU 仅作为技术 demo 或 appendix，不承担核心 validity。

如果需要神经网络路线，可以把 `master_city_brand_year_panel.csv` 做成“城市-品牌-年”的弱监督面板，但必须说明城市级 target 是估算，不可拿它证明历史真实性。

### 5.6 已修正的数据重复问题

`raw_yum_china_official_panel_extended.csv` 中 FY2025 公司层重复业务行已按业务键去重：

```text
period + period_type + year + quarter + entity_level + brand
```

模型读取时也会先去重，避免 2025 年被重复加权。

## 6. 修正后的 ABM 方程

原方程的问题是 AI 能力无上界、死变量、竞争压力未定义。修正如下。

### 6.1 竞争压力

```text
competition_pressure_i =
  w_luckin * norm(luckin_density_i)
+ w_mcd    * norm(mcdonalds_density_i)
+ w_local  * norm(tastien_density_i + wallace_density_i)
+ w_self   * norm(own_brand_density_i)
```

其中 `norm(x)` 将变量缩放到 0-1。`w_*` 是可解释权重，初始值由 Five Forces 和专家判断设定，后续用历史面板校准。

### 6.2 AI 能力有饱和上界

```text
AI_capability_{t+1} =
  AI_capability_t
+ learning_rate * log(1 + digital_orders_t) * (1 - AI_capability_t)
- capability_decay * AI_capability_t
```

`AI_capability` 被限制在 0-1。越接近 1，继续提升越难，符合现实中的边际收益递减。

### 6.3 AI 进入需求和成本

```text
digital_fit_i,t =
  1 + beta_personalization * AI_capability_t * membership_intensity_i

effective_labor_cost_i,t =
  base_labor_cost_i,t * (1 - beta_labor * AI_capability_t)

effective_inventory_loss_i,t =
  base_inventory_loss_i,t * (1 - beta_inventory * AI_capability_t)
```

含义：AI 不只是一个展示变量，它会通过个性化提升需求，通过排班/库存降低成本。

### 6.4 单店需求、收入和利润

```text
demand_i,t =
  base_city_demand_i
* brand_fit_i
* price_value_fit_i
* digital_fit_i,t
* exp(-competition_pressure_i)
* seasonality_t
* shock_t

revenue_i,t = demand_i,t * average_ticket_i,t

store_profit_i,t =
  revenue_i,t
- food_cost_i,t
- effective_labor_cost_i,t
- rent_cost_i,t
- delivery_cost_i,t
- effective_inventory_loss_i,t
- franchise_control_cost_i,t
- AI_capex_i,t
```

### 6.5 输出指标

```text
company_performance_t =
  f(total_revenue_t,
    operating_profit_t,
    op_margin_t,
    restaurant_margin_t,
    same_store_sales_growth_t,
    store_success_rate_t,
    risk_adjusted_growth_t)
```

## 7. AI Agent 概念澄清

这里必须避免混用。

### ABM Agent

ABM agent 是仿真世界中的对象，例如 StoreAgent、PlatformAgent。它们按规则互动，用来模拟公司绩效。

### AI / LLM Agent Pipeline

AI agent pipeline 是项目工作流：

```text
Data Agent
→ KSF Agent
→ Simulation Agent
→ Validation Agent
→ Strategy Agent
→ Defense Agent
```

它的作用：

- 自动读取官方面板和模拟场景。
- 选择 KSF。
- 调用 ABM 参数。
- 运行场景。
- 生成解释和答辩问答。

答辩表述：

> We use ABM agents to represent the business system, and LLM agents to automate data interpretation, KSF selection, simulation execution, validation and strategy explanation.

## 8. Validity Test 修正

不能用模拟数据训练再用模拟数据验证。修正后：

### 真实历史验证数据

使用：

- `final/data/raw/raw_yum_china_official_panel_extended.csv`
- `final/data/model_ready/model_input_ml_training_panel.csv`
- `*_observed_flag = 1` 的官方观测目标值
- `*_fill_method` 和 `final/data/data_gap_and_fill_report.csv` 用来解释特征填充边界

时间跨度：

- ML baseline 使用 2019Q1-2026Q1 的公司季度面板。
- richer official validation 重点落在 2025Q1、2025Q2、2025Q3、2025Q4/FY2025、2026Q1。
- 城市级门店、城市营收、竞品密度不作为真实历史验证目标，只作为 ABM/场景输入。

### 验证目标

优先预测：

- `total_revenues_usd_m`
- `brand_revenues_usd_m`
- `operating_profit_usd_m`
- `op_margin_pct`
- `restaurant_margin_pct`
- `same_store_sales_growth_pct`

### 验证方法

1. 用 2019Q1-2024Q4 做初始 ML baseline 训练，2025-2026 官方观测季度做滚动检验。
2. ABM 参数用官方公司/品牌层目标校准，不用城市模拟结果自证。
3. 指标：MAPE、RMSE、方向准确率、margin error。
4. 若目标字段只有少数官方观测点，明确说这是 `small-sample historical calibration`，并用 Monte Carlo + sensitivity analysis 补充稳健性。

### 模拟数据的使用边界

以下文件只用于场景展开、ABM 初始化和 dashboard，不用于证明 historical validity：

- `final/data/model_ready/master_city_brand_year_panel.csv`
- `final/data/model_ready/model_input_abm_city_brand_panel.csv`
- `final/data/model_ready/model_input_generation_scenarios.csv`

城市门店数、城市营收、PLPS 分数、竞品密度都是 mixed anchor + proxy + seeded simulation 变量。它们可以服务战略推演，但不能包装成真实城市级 census。

## 9. Pizza Hut 收购事实修正

Pizza Hut 品牌所有权交易是 2026-06-16 宣布的待完成交易，不是已经关闭的既成事实。

因此模型中分三种情景：

| 情景 | 处理 |
| --- | --- |
| Baseline | 不计入授权费节省，不假设交易已完成。 |
| Deal closes | 计入 LTM 约 6200 万美元授权费节省潜力，并测试开店门槛下降。 |
| Deal delayed / integration risk | 不计入节省，同时加入整合成本和执行风险。 |

Pitch 中应表述为：

> If the announced Pizza Hut brand ownership transaction closes as planned, it becomes a strategic option rather than a guaranteed baseline.

## 10. 推荐展示路径

1. 课程理论：BI 时代竞争优势来自数据闭环和智能决策。
2. KSF 选择：从 V-C、PLPS、平台、生态、创新和不确定性中抽取变量。
3. 数据层：官方历史面板用于验证，模拟城市表用于场景。
4. 模型层：ABM-PLPS 主模型，ML baseline 辅助，生成模型作为附录。
5. Validity：展示官方历史拟合，不用模拟数据自证。
6. Strategy 2026：AI-controlled expansion、membership intelligence、Pizza Hut conditional turnaround、food-safety and AI-governance trust moat。
7. Defense：每个建议都能追溯到一个 KSF、一个模型变量和一个课程概念。

## 11. 最终战略建议框架

### Strategy 1：AI-controlled Store Expansion

不要只追求门店数，而是用 ABM 预测城市/品牌/竞品密度下的单店成功率。

对应 PLPS：Point + Line。

### Strategy 2：Membership Intelligence Platform

把 2.65 亿以上活跃会员转化为预测需求、个性化优惠和复购提升的 Plane 层能力。

对应 PLPS：Plane。

### Strategy 3：Conditional Pizza Hut Turnaround

Pizza Hut 不作为无条件增长故事，而作为条件情景：若交易关闭，则用授权费节省、菜单创新和轻量门店提高回报率；若延迟，则控制扩张。

对应 PLPS：Point + Solid。

### Strategy 4：Food Safety + AI Governance Trust Moat

用数字溯源、AI 巡检和治理规则把食品安全从风险项变成信任基础设施。

对应 PLPS：Line + Solid。

## 12. 答辩防守口径

Q: 你们的模型为什么不是普通 Excel？

A: Excel 只能静态计算。我们的 ABM-PLPS 模型把门店、价值链、平台和生态作为不同智能体，让竞争压力、AI 能力、会员平台和扩张策略动态互动。LLM Agent 用来自动化数据解释、参数设置、场景运行和策略解释。

Q: 你的 validity test 数据从哪里来？

A: 来自 `final/data/raw/raw_yum_china_official_panel_extended.csv` 和整理后的 `final/data/model_ready/model_input_ml_training_panel.csv`。验证只使用官方观测目标值和 `*_observed_flag`，城市模拟表只用于场景展示，不用于历史有效性证明；找不到公开真值的字段都在 `final/data/data_gap_and_fill_report.csv` 里报告了填充逻辑。

Q: 为什么不把生成模型作为核心？

A: 因为课程评分最看重可解释模型和历史验证。生成模型可以展示场景分布，但不应该替代 ABM 主模型和官方历史验证。

Q: Pizza Hut 收购是否已完成？

A: 没有。我们把它作为 announced transaction scenario，而不是 baseline。模型会展示交易完成、延迟和整合风险三种路径。

## 13. 实验实现与运行结果

实验已跑通，入口命令：

```powershell
python final/src/run_all_experiments.py
```

总控脚本把项目级 AI-agent pipeline 落成可审计流程：

```text
Data Agent
→ KSF Agent
→ Simulation Agent
→ Validation Agent
→ Scenario Agent
→ Strategy Agent
→ Defense Agent
```

核心输出：

| 模块 | 源码 | 报告 | 关键表 | 可视化 |
| --- | --- | --- | --- | --- |
| ABM-PLPS | `final/src/ABM/run_abm_plps.py` | `final/manifest/ABM/abm_experiment_report.md` | `final/manifest/ABM/tables/abm_2028_strategy_comparison.csv` | `final/manifest/ABM/figures/*.png` |
| ML baseline | `final/src/ML/run_ml_baseline.py` | `final/manifest/ML/ml_baseline_report.md` | `final/manifest/ML/tables/ml_validation_metrics.csv` | `final/manifest/ML/figures/*.png` |
| Generation / Monte Carlo | `final/src/generation/run_generation_monte_carlo.py` | `final/manifest/generation/generation_monte_carlo_report.md` | `final/manifest/generation/tables/generation_strategy_lift_and_score.csv` | `final/manifest/generation/figures/*.png` |
| 总控与展示 | `final/src/run_all_experiments.py` | `final/manifest/experiment_summary.md` | `final/manifest/ai_agent_pipeline_trace.csv` | `final/manifest/pitch_visual_index.html` |

前端沙盘已从静态图片索引升级为交互式页面：

| 前端层 | 当前实现 | 说明 |
| --- | --- | --- |
| 仿真核心 | Python ABM-PLPS | 由 `final/src/ABM/run_abm_plps.py` 产出 agent-year 结果；前端读取整理后的结果，不在浏览器里重跑重模型。 |
| 地图渲染 | ECharts China map | 引用 `final/template/echarts-master/dist/echarts.min.js` 与 `test/data/map/js/china.js`，展示省级底色与城市 agent 点。 |
| 指标看板 | ECharts + 原生 HTML/CSS | KPI、策略排名、PLPS 雷达、ML validity、Monte Carlo frontier 和城市表联动。 |
| UI 框架 | 零构建静态 dashboard | 为了能直接打开 `file://` 演示，没有强依赖 React/Tailwind 构建链；视觉上按运营 BI 指挥台重做。 |
| Deck.gl / AgentScript | 已参考模板，暂未作为运行依赖 | Deck.gl 更适合 WebGL 底图/大规模点层，但需要构建或底图集成；本版优先保证可离线打开和中国地图稳定渲染。 |

最新前端修正：

- `pitch_visual_index.html` 已加入 imagegen 生成的战略指挥台主视觉：`final/manifest/dashboard/assets/kfc_strategy_command_banner.png`。
- 地图从普通图表升级为主舞台：深色 ECharts China map、城市 agent 光圈、重点城市网络线、省级指标底色。
- 页面显式区分三条证据链：ABM-PLPS 负责因果沙盘，ML 负责官方历史 validity，Monte Carlo Generator 负责不确定性边界。
- 右侧增加战略主次面板：主推荐、条件选项、增长工具、防守情景分开呈现。
- Monte Carlo Frontier 从右侧窄栏均值散点改为主内容区风险-收益前沿图：显示均值点、收入增长 p10-p90 横向区间、OP margin p10-p90 纵向区间、baseline 参考线和当前情景高亮。

### 13.1 ABM-PLPS 结果

ABM 把 400 个城市-品牌 agent 扩展为 8 个情景 × 3 年 × 400 行，即 9,600 行 agent-year 结果，并输出 Monte Carlo 敏感性检验。

Correction 3 后新增 baseline 校准：先用 2024-2025 官方观察字段把 baseline 2026 起点校准到真实公司级增长和 operating margin 附近，再用同一组 offset 跑全部战略情景。

| 校准目标 | 官方锚点 | 校准前模型 | 校准后模型 | offset |
| --- | ---: | ---: | ---: | ---: |
| revenue growth pct | 4.332 | 3.711 | 4.332 | +0.622 pp |
| OP margin pct | 10.850 | 10.739 | 10.850 | +0.111 pp |

2028 年相对 baseline 的主结果：

| 品牌 | 最优策略 | 收入提升 | OP margin 提升 | 门店成功率 |
| --- | --- | ---: | ---: | ---: |
| KFC | Combined BI strategy | +7.253% | +0.617 pp | 0.784 |
| Pizza Hut | Combined BI strategy | +9.822% | +1.261 pp | 0.438 |

解释：

- KFC 的主增量来自 AI store ops + lower-tier controlled expansion + membership intelligence 的组合。
- Pizza Hut 的 `ownership closes` 情景能显著抬升 margin，但综合增长、成功概率和协同后，`combined_bi_strategy` 更适合作为 pitch 主线。
- `price_war_stress` 与 `delivery_cost_shock` 均产生负 lift，用于展示 downside 和风险治理。

### 13.2 ML validity 结果

ML baseline 只使用 `*_observed_flag = 1` 的官方观测目标做 rolling backtest，输出 188 条滚动预测。

| 目标 | 最佳小样本模型 | 预测点数 | RMSE |
| --- | --- | ---: | ---: |
| `total_revenues_usd_m` | Random Forest | 12 | 289.863 |
| `operating_profit_usd_m` | Random Forest | 10 | 88.676 |
| `op_margin_pct` | Random Forest | 4 | 2.771 |
| `restaurant_margin_pct` | Random Forest | 10 | 2.255 |
| `same_store_sales_growth_pct` | Naive last observed | 11 | 4.671 |

解释：

- 这是 small-sample historical calibration，不包装成高精度预测器。
- 关键解释变量回到门店规模、会员销售贡献、数字订单、配送 mix 和季节性。
- LSTM/GRU 仍只适合 appendix demo；当前 29 个季度样本不足以支撑深度时序模型作为核心 evidence。

### 13.3 Generation / Monte Carlo 结果

Generation 线现在使用 9,600 条条件情景样本作为先验，再用 `conditional_residual_sampler_v2` 生成 3,520 条 Monte Carlo 样本，不用于历史 validity。

情景公平性修正：`combined_bi_strategy` 不再获得负的价格竞争冲击或配送成本冲击；主动战略在同一外部环境下比较，`price_war_stress` 和 `delivery_cost_shock` 只作为压力测试。

| 品牌 | 排名第一情景 | 平均收入增长 | 平均 OP margin | 成功概率 | 推荐分 |
| --- | --- | ---: | ---: | ---: | ---: |
| KFC | `ai_store_ops` | 3.009% | 15.467% | 0.654 | 0.964 |
| Pizza Hut | `combined_bi_strategy` | 1.626% | 12.713% | 0.381 | 0.997 |

这提供了更清晰的模型差异：ABM 作为因果沙盘仍把 `combined_bi_strategy` 作为 KFC/Pizza Hut 主推荐；生成/Monte Carlo 对 KFC 更偏 `ai_store_ops`，说明在不确定性分布里 KFC 的短期 upside 主要来自运营 AI，而 Pizza Hut 的 upside 更依赖组合战略和交易协同。

### 13.4 最终 pitch 口径

主推策略：

> Use BI and AI to control expansion quality, not only expansion speed.

四条建议：

1. AI-controlled Store Expansion：只在 ABM 成功概率高、竞争压力可控、Point/Line 分数足够的城市扩张。
2. Membership Intelligence Platform：用会员、数字订单、个性化能力提升 Plane 层复购和需求预测。
3. Conditional Pizza Hut Turnaround：Pizza Hut ownership close 是条件增益，不作为 baseline；若交易完成，重点释放 margin 与轻量门店扩张。
4. Food Safety + AI Governance Trust Moat：把食品安全、AI 巡检和供应链治理作为 Solid 层韧性。

防守边界：

- 官方历史验证只看 ML baseline 中的 official observed targets。
- ABM 和 Monte Carlo 是战略情景仿真，不声称城市级真实 census。
- 找不到公开真值的数据均在 `final/data/data_gap_and_fill_report.csv` 中报告填充逻辑。
