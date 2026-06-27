# 面向百胜中国战略规划的 ABM-ML-Monte Carlo 模拟框架

> 这是我将《战略与商业智能》课程项目整理为可公开复现实验仓库的版本：用 ABM-PLPS 做战略沙盘，用 ML 做历史有效性 guardrail，用 Monte Carlo 展示不确定性边界，并用静态 dashboard 承载最终展示。

[English README](README_EN.md)

<p align="center">
  <img src="manifest/dashboard/sandbox_dashboard_screenshot.png" alt="Yum China strategy sandbox dashboard" width="96%">
</p>

## 作者信息

- 肖景铭（Xiao Jingming / Jimmy Xiao）
- 哈尔滨工业大学数据科学专业本科，西湖大学时空组学方向研究生
- 研究兴趣：机器学习、深度学习、多模态、计算生物与可解释仿真
- GitHub: [HIT-JimmyXiao](https://github.com/HIT-JimmyXiao)

## 项目定位

这个仓库不是在声称“门店级真实预测”，而是在构建一套**可解释、可答辩、可复现、可展示**的战略模拟框架。它回答的是下面这类问题：

- 当 KFC / Pizza Hut 面临不同竞争压力时，哪类战略组合更优？
- 官方历史观测数据，能否为战略叙事提供方向性 validity，而不是伪装成高精度预测？
- 同一战略在 upside / downside 条件下是否稳健？
- 如何把数据、模型、图表、展示内容整合成一个能直接公开展示的研究型仓库？

## 数据与建模规模

### 1. 数据层

| 层级 | 核心文件 | 规模 | 作用 |
| --- | --- | ---: | --- |
| 长面板主表 | `data/model_ready/master_city_brand_year_panel.csv` | 6,400 行 / 71 列 | 2010-2025 年城市-品牌长面板，用于趋势、ABM 初始化与情景生成 |
| ABM 输入 | `data/model_ready/model_input_abm_city_brand_panel.csv` | 400 行 / 94 列 | 2025 年城市-品牌 ABM 输入 |
| ML 输入 | `data/model_ready/model_input_ml_training_panel.csv` | 29 行 / 69 列 | 官方季度面板，含 `*_observed_flag` 与 `*_fill_method` |
| Monte Carlo 条件先验 | `data/model_ready/model_input_generation_scenarios.csv` | 9,600 行 / 24 列 | 城市-品牌-战略条件情景先验 |
| Monte Carlo 生成样本 | `manifest/generation/tables/generation_conditional_generated_samples.csv` | 3,520 行 | 条件残差采样后的结果，用于风险收益分析 |

### 2. 模型层

| 模块 | 规模 | 说明 |
| --- | ---: | --- |
| True Mesa ABM-PLPS | 400 个城市品牌 agent + 200 个竞争者 agent + 200 个消费者池 agent + 1 个政府 agent | 主战略沙盘 |
| 历史有效性 ML baseline | 5 个官方目标指标 | 用于 rolling / expanding 小样本方向性验证 |
| Monte Carlo | 8 个主情景 | 用于 upside/downside 与风险收益前沿 |

## 核心结果

### 1. ABM 主推荐结果

`Combined BI strategy` 在最终汇报口径中仍是主推荐，但它的价值来自**组合比较后的胜出**，不是预设的结论。

| 品牌 | 主推荐策略 | 收入提升 vs baseline | OP margin 提升 | 门店成功率 | 策略分数 |
| --- | --- | ---: | ---: | ---: | ---: |
| KFC | Combined BI strategy | +7.60% | +1.09pp | 0.837 | 0.406 |
| Pizza Hut | Combined BI strategy | +9.06% | +1.55pp | 0.512 | 0.624 |

更细的 ABM 输出可直接查看：

- `manifest/ABM/abm_executive_briefing.md`
- `manifest/ABM/tables/abm_2028_strategy_comparison.csv`
- `manifest/ABM/figures/abm_strategy_atlas.png`

### 2. ML 历史有效性结果

ML 在这里不是“证明战略一定正确”，而是提供**官方历史观测上的方向性边界**。

| 目标 | 最优模型 | validity tier | RMSE | direction accuracy |
| --- | --- | --- | ---: | ---: |
| `op_margin_pct` | Random Forest | usable_directional | 2.770 | 0.667 |
| `operating_profit_usd_m` | Random Forest | strong_directional | 87.130 | 0.889 |
| `restaurant_margin_pct` | Random Forest | strong_directional | 2.222 | 0.889 |
| `total_revenues_usd_m` | Random Forest | strong_directional | 288.492 | 0.818 |

对应结果文件：

- `manifest/ML/ml_baseline_report.md`
- `manifest/ML/tables/ml_validation_metrics.csv`

### 3. Monte Carlo 不确定性结果

| 品牌 | 最优情景 | recommendation score | 结论 |
| --- | --- | ---: | --- |
| KFC | `combined_bi_strategy` | 0.998 | 在条件生成分布下最稳健 |
| Pizza Hut | `combined_bi_strategy` | 1.000 | 在风险收益权衡下排名第一 |

对应结果文件：

- `manifest/generation/generation_monte_carlo_report.md`
- `manifest/generation/tables/generation_strategy_lift_and_score.csv`

## 仓库结构

```text
project-root/
├── README.md
├── README_EN.md
├── OPEN_SOURCE_SCOPE.md
├── LICENSE
├── requirements.txt
├── data/                         # 原始数据、中间表、model_ready、数据脚本
├── src/                          # ABM / ML / Monte Carlo / dashboard 生成脚本
├── manifest/                     # 报告、图表、表格、静态 dashboard
├── presentation/                 # 最终展示 PPT 与总览图
└── template/
    └── echarts-master/           # dashboard 实际依赖的最小运行时
```

## 快速开始

在仓库根目录运行：

```powershell
pip install -r requirements.txt
python src/run_all_experiments.py
```

然后直接打开：

```text
manifest/pitch_visual_index.html
```

建议优先查看的产物：

- `manifest/experiment_summary.md`
- `manifest/ABM/abm_executive_briefing.md`
- `manifest/ML/ml_baseline_report.md`
- `manifest/generation/generation_monte_carlo_report.md`
- `presentation/Yum_China_BI_Strategy_2026_Final_Deck.pptx`

## 开源致谢

本项目直接使用或在原型阶段显著受益于以下开源项目：

- [Mesa](https://mesa.readthedocs.io/)：ABM 主框架，支撑城市品牌 agent、竞争者 agent 与消费者池 agent 的动态仿真
- [Apache ECharts](https://echarts.apache.org/)：静态 dashboard 的前端图表与中国地图渲染
- [deck.gl](https://deck.gl/)：在前期地图表达与交互形态设计中提供了重要参考
- [AgentScript](https://agentscript.org/)：在浏览器侧 ABM 表达与交互思路上提供了原型参考
- [pandas](https://pandas.pydata.org/)、[NumPy](https://numpy.org/)、[scikit-learn](https://scikit-learn.org/)：数据整理、指标计算与 ML baseline 的基础工具链

如果没有这些开源项目，我很难把一个课程项目整理成现在这种既能讲战略、又能讲建模、还能直接公开展示的形态。

## 使用边界

这个仓库有三条边界必须明确：

- `official observations`：公司级历史观测指标，可用于 validity 与校准
- `constrained estimates`：城市级门店、竞品、单店收入等 proxy，只能作为模型输入，不能当成真实 census
- `scenario simulation`：AI 投入、价格战、配送成本冲击、成功概率等，只用于战略推演

字段级说明建议从以下文件开始：

- `data/README.md`
- `data/data_gap_and_fill_report.csv`
- `data/source_register.csv`

## 公开版说明

- 超过 GitHub 单文件限制的 ABM 大表已压缩为 `manifest/ABM/tables/abm_city_brand_agent_results.csv.gz`
- 冗余 TIFF 图像已移除，保留 PNG / SVG / PDF
- 只保留 dashboard 运行必需的 ECharts 依赖
- 内部协作材料、课程过程文件和本机路径痕迹已在公开版中剔除或清洗

完整公开说明见 [OPEN_SOURCE_SCOPE.md](OPEN_SOURCE_SCOPE.md)。
