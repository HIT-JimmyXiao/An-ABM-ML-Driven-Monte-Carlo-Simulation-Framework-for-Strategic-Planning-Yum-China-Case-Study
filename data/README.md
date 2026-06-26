# 百胜中国 KFC Strategy Simulation 数据目录说明

本目录已经整理为四层：`raw`、`intermediate`、`model_ready`、`src`。后续建模优先读取 `model_ready`，不要再直接从根目录散表读取。

## 1. 现在应该用哪些文件

| 用途 | 首选文件 | 行数 | 缺失 | 说明 |
| --- | --- | ---: | ---: | --- |
| ABM / PLPS 主模型 | `model_ready/model_input_abm_city_brand_panel.csv` | 400 | 0 | 2025 年最新城市-品牌输入，94 列，已补齐之前 54 列方案里的核心字段名。 |
| ML / DL baseline | `model_ready/model_input_ml_training_panel.csv` | 29 | 0 | 2019Q1-2026Q1 公司季度面板，69 列，带 `*_observed_flag` 和 `*_fill_method`。 |
| 生成模型 / Monte Carlo | `model_ready/model_input_generation_scenarios.csv` | 9600 | 0 | 城市-品牌-战略条件先验，不用于历史 validity；实验脚本会再生成 3520 条条件残差样本做 Monte Carlo。 |
| 三线共用历史主表 | `model_ready/master_city_brand_year_panel.csv` | 6400 | 0 | 2010-2025 年、省、市、品牌长面板，71 列；城市门店数有固定种子随机扰动，并按官方全国门店锚点校准。 |
| 情景参数 | `model_ready/model_input_generation_scenario_parameters.csv` | 8 | 0 | baseline、AI store ops、会员个性化、下沉加盟、Pizza Hut 交易等情景控制变量。 |
| 填充报告 | `data_gap_and_fill_report.csv` | 9 | 0 | 报告找不到真实数据时的填充逻辑、锚点、truth level 和 validity 边界。 |
| 文件导航 | `data_catalog.csv` | 32 | 0 | 全部数据文件位置、类别和推荐用途。 |
| 数据质量 | `data_quality_report.csv` | 25 | 0 | CSV 行列数、缺失率和目录类别。 |
| 来源登记 | `source_register.csv` | 43 | 0 | 官方、二级、mid-term、本地脚本来源登记。 |

一句话：**模型读取 `model_ready`，证据追溯看 `raw` 和 `source_register.csv`，复现逻辑看 `src`。**

## 2. 目录结构

```text
data/
├── README.md
├── data_catalog.csv
├── data_gap_and_fill_report.csv
├── data_quality_report.csv
├── data_task_12_completion.csv
├── source_register.csv
├── raw/
│   ├── raw_yum_china_official_panel.csv
│   ├── raw_yum_china_official_panel_extended.csv
│   ├── raw_city_macro_2024.csv
│   ├── raw_province_gdp_per_capita_2024.csv
│   ├── raw_china_national_gdp_2000_2025.csv
│   ├── raw_competitor_market_snapshot.csv
│   ├── raw_yumc_stock_daily.csv
│   └── raw_yumc_stock_yahoo_chart.json
├── intermediate/
│   ├── city_brand_year_panel_uncalibrated_and_calibrated.csv
│   ├── 百胜中国_省市门店_真实GDP人口_2010-2025.csv
│   ├── derived_yumc_stock_quarterly.csv
│   ├── derived_yumc_stock_yearly.csv
│   ├── yum_china_market_high_confidence.csv
│   └── yum_china_market_simulated_filled.csv
├── model_ready/
│   ├── master_city_brand_year_panel.csv
│   ├── model_input_abm_city_brand_panel.csv
│   ├── model_input_ml_training_panel.csv
│   ├── model_input_generation_scenario_parameters.csv
│   └── model_input_generation_scenarios.csv
└── src/
    ├── data_expand.py
    ├── organize_data.py
    ├── data_assets.py
    ├── readme.md
    └── H3_AP202009091409679054_1.pdf
```

已删除：`raw_yumc_stock_daily_stooq.csv`。它是一次失败的 Stooq 下载，内容不是有效股价数据。

## 3. 真实性层级

参考 `src/readme.md` 后，现在按以下口径使用：

| 层级 | 代表字段/文件 | 使用边界 |
| --- | --- | --- |
| 真实锚点 | 官方季度/年度经营数据、KFC/Pizza Hut 全国门店数、2020 省级 KFC/麦当劳分布、省人均 GDP 锚点、人口普查锚点、股价日线 | 用于 validity、校准、答辩来源防守。 |
| 插值/外推 | 年度省人均 GDP、年度省人口、部分数字化/外卖/会员指标 | 可作为特征，但要说明是由真实锚点平滑得到。 |
| 受约束估算 | 城市级 KFC/Pizza Hut 门店数、竞品城市级门店数、单店面积、城市营收、日均订单 | 用于 ABM/生成模型输入，不可当作真实门店 census；具体填充见 `data_gap_and_fill_report.csv`。 |
| 情景模拟 | `model_input_generation_scenarios.csv` 中的战略冲击、AI 投入、预期营收增长、成功概率 | 只用于战略推演和 Monte Carlo，不用于历史验证。 |

关键修正：

- `src/data_expand.py` 原先用三次样条插值 GDP，2010-2020 区间会过冲出负数；现在已改为线性插值，2025 用 2023-2024 增量外推。
- 城市门店数没有公开真值，因此 `organize_data.py` 使用固定种子随机扰动生成 `stochastic_store_jitter_multiplier`，再用 `jittered_to_official_calibration_factor` 校准回官方全国门店总量。随机性存在于城市分配，确定性锚点仍是官方全国总量。
- ML 面板不再把 2025 数字化/会员/门店值横向填满 2019-2023，而是优先使用 `src/readme.md` 和 PDF 中的历史锚点，再插值，并通过 `*_fill_method` 报告填充方式。
- 情景参数已修正为公平比较：`combined_bi_strategy`、`ai_store_ops`、`membership_personalization` 不再获得负的竞争冲击或配送成本冲击；价格战和配送成本只保留在 stress scenario 中。

## 4. 三条模型线字段说明

### 4.1 ABM / PLPS

文件：`model_ready/model_input_abm_city_brand_panel.csv`

重要字段：

| 字段 | 含义 |
| --- | --- |
| `record_id` | ABM 行唯一编号。 |
| `record_level` | 记录粒度，当前为 `brand_city_model_input`。 |
| `brand` | 品牌：`KFC` 或 `Pizza Hut`。 |
| `province` / `city` / `city_tier` | 省、市、城市线级。 |
| `city_brand_store_count` | 当前城市当前品牌校准后门店数。 |
| `raw_city_store_count` | `src/data_expand.py` 原始城市门店估计值，未校准。 |
| `stochastic_store_jitter_multiplier` | 固定种子随机扰动倍数，用于给城市门店分配增加可复现随机性。 |
| `jittered_city_store_count_pre_calibration` | 随机扰动后的城市门店数，校准前中间量。 |
| `jittered_to_official_calibration_factor` | 将扰动后城市分配重新校准到官方全国总量的系数。 |
| `calibrated_city_store_count` | 校准后城市门店数，和 `city_brand_store_count` 对齐。 |
| `province_brand_store_count` | 当前省份当前品牌校准后门店数。 |
| `city_kfc_store_count` / `province_kfc_store_count` | KFC 城市/省份门店数；Pizza Hut 行也保留，用于交叉流量和生态协同。 |
| `city_brand_store_per_100k_pop` | 每 10 万人当前品牌门店数，衡量渗透率/饱和度。 |
| `estimated_store_area_sqm` | 单店面积估算。 |
| `estimated_store_revenue_cny_m_annual` | 单店年营收估算，单位百万元人民币。 |
| `competitive_mcdonalds_store_count` | 麦当劳城市门店数代理。 |
| `competitive_tastien_store_count` | 塔斯汀城市门店数代理。 |
| `competitive_wallace_store_count` | 华莱士城市门店数代理。 |
| `competitive_luckin_store_count` | 瑞幸兼容列；当前城市面板未从 `src` 生成瑞幸城市值，保留为 0，后续可替换。 |
| `competition_pressure_0_1` | 竞争压力，0-1。 |
| `competition_intensity_1_5` | 兼容旧方案的 1-5 竞争强度评分。 |
| `ai_readiness_0_1` | AI 准备度，0-1。 |
| `ai_readiness_score_1_5` | 兼容旧方案的 1-5 AI 准备度评分。 |
| `point_unit_economics_score_0_1` | PLPS Point 层：单店经济性。 |
| `line_operation_score_0_1` | PLPS Line 层：运营/履约能力。 |
| `plane_platform_score_0_1` | PLPS Plane 层：会员与数字平台能力。 |
| `solid_ecosystem_score_0_1` | PLPS Solid 层：生态协同与抗竞争能力。 |
| `expansion_priority_score_0_1` | 扩张优先级。 |
| `risk_score_0_1` | 风险评分。 |
| `score_truth_level` | 分数真实性说明：相对模型指数，不是观测事实。 |

### 4.2 ML / DL

文件：`model_ready/model_input_ml_training_panel.csv`

重要字段：

| 字段 | 含义 |
| --- | --- |
| `period` | 季度，如 `2025Q1`。 |
| `total_revenues_usd_m` | 公司收入，百万美元。 |
| `operating_profit_usd_m` | 经营利润，百万美元。 |
| `op_margin_pct` / `restaurant_margin_pct` | 公司/餐厅利润率。 |
| `same_store_sales_growth_pct` | 同店销售增长。 |
| `total_store_count` / `kfc_store_count` / `pizza_hut_store_count` | 官方或插值后的门店规模。 |
| `quarter_return_pct` | YUMC 股票当季收益率。 |
| `stock_return_next_q_pct_target` | 下一季度股价收益目标，可做预测 target。 |
| `op_margin_next_q_pct_target` | 下一季度 OP margin 目标，可做预测 target。 |
| `*_observed_flag` | 1 表示该指标本季度有原始官方观察，0 表示插值/补全。 |
| `store_count_fill_method` | 门店数填充方式，如官方季度值、年度官方锚点或品牌锚点求和。 |
| `digital_order_share_fill_method` | 数字化点餐占比填充方式。 |
| `member_sales_share_fill_method` | 会员销售贡献填充方式。 |
| `delivery_mix_fill_method` | 外卖 mix 填充方式。 |
| `membership_fill_method` | 会员数填充方式，早期为二级锚点代理，后期接官方值。 |
| `row_data_role` | `official_observed_core_metrics` 或 `interpolated_model_input`。 |

### 4.3 生成模型 / Monte Carlo

文件：`model_ready/model_input_generation_scenarios.csv`

这个文件是条件先验，不是最终生成样本。`src/generation/run_generation_monte_carlo.py` 会在每个 `scenario_id × brand` 条件下做可复现残差抽样，并输出 `manifest/generation/tables/generation_conditional_generated_samples.csv`。

重要字段：

| 字段 | 含义 |
| --- | --- |
| `scenario_id` | 情景编号，如 `baseline_2026`、`ai_store_ops`、`price_war_stress`。 |
| `sample_seed` | 条件先验样本种子，原始表每个城市-品牌-情景有 3 个样本。 |
| `base_store_count` | 情景发生前城市品牌门店数。 |
| `simulated_ai_readiness_0_1` | 情景后的 AI readiness。 |
| `simulated_competition_pressure_0_1` | 情景后的竞争压力。 |
| `simulated_revenue_growth_pct` | 模拟营收增长。 |
| `simulated_expected_revenue_10k_cny` | 模拟城市品牌营收，单位万元人民币。 |
| `simulated_expected_op_margin_pct` | 模拟 OP margin。 |
| `simulated_store_success_probability` | 门店成功概率。 |
| `simulated_net_new_store_count` | 情景下净新增门店数。 |
| `plps_point_score` / `plps_line_score` / `plps_plane_score` / `plps_solid_score` | 生成模型条件变量，来自 ABM-PLPS。 |

## 5. 列名兼容说明

为了和之前构思保持一致，`model_input_abm_city_brand_panel.csv` 保留了旧宽表常用列名：

```text
province_gdp_per_capita_cny_2024
city_gdp_per_capita_cny_2024
city_population_m
province_kfc_store_count
city_kfc_store_count
city_brand_store_count
province_brand_store_count
city_brand_store_per_100k_pop
estimated_store_area_sqm
estimated_store_revenue_cny_m_annual
competitive_luckin_store_count
competitive_mcdonalds_store_count
competitive_tastien_store_count
competitive_wallace_store_count
competition_intensity_1_5
ai_readiness_score_1_5
```

注意：这些兼容列在 2025 ABM 表中代表“当前模型年份特征”，不是严格意义上的 2024 观测值。保留 `_2024` 后缀是为了不破坏之前前端和模型读取逻辑。

## 6. 建模建议

1. Validity test 只使用 `raw/raw_yum_china_official_panel_extended.csv` 和 `model_ready/model_input_ml_training_panel.csv` 中 `*_observed_flag=1` 的指标做解释。
2. ABM 主线读取 `model_ready/model_input_abm_city_brand_panel.csv`。
3. 传统 ML/DL 读取 `model_ready/model_input_ml_training_panel.csv`，小样本下优先 Ridge/RandomForest，再考虑 LSTM/GRU。
4. 生成模型读取 `model_ready/model_input_generation_scenarios.csv` 作为条件先验，再生成 `generation_conditional_generated_samples.csv`；它承担情景分布展示，不承担历史真实性证明。
5. Pitch 展示优先使用 `master_city_brand_year_panel.csv` 的年度趋势和 `generation_scenarios.csv` 的战略情景对比。
