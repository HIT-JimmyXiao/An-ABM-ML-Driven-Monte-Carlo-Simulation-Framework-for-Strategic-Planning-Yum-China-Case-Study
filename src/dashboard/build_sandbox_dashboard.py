from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


FINAL_DIR = Path(__file__).resolve().parents[2]
MANIFEST_DIR = FINAL_DIR / "manifest"
DASHBOARD_DIR = MANIFEST_DIR / "dashboard"


PROVINCE_COORDS = {
    "北京": [116.4074, 39.9042],
    "天津": [117.2000, 39.1333],
    "河北": [114.5149, 38.0428],
    "山西": [112.5489, 37.8706],
    "内蒙古": [111.7510, 40.8415],
    "辽宁": [123.4315, 41.8057],
    "吉林": [125.3235, 43.8171],
    "黑龙江": [126.6425, 45.7567],
    "上海": [121.4737, 31.2304],
    "江苏": [118.7969, 32.0603],
    "浙江": [120.1551, 30.2741],
    "安徽": [117.2272, 31.8206],
    "福建": [119.2965, 26.0745],
    "江西": [115.8582, 28.6829],
    "山东": [117.1201, 36.6512],
    "河南": [113.6254, 34.7466],
    "湖北": [114.3054, 30.5931],
    "湖南": [112.9388, 28.2282],
    "广东": [113.2644, 23.1291],
    "广西": [108.3275, 22.8152],
    "海南": [110.3312, 20.0311],
    "重庆": [106.5516, 29.5630],
    "四川": [104.0665, 30.5728],
    "贵州": [106.6302, 26.6470],
    "云南": [102.8329, 24.8801],
    "西藏": [91.1175, 29.6475],
    "陕西": [108.9402, 34.3416],
    "甘肃": [103.8343, 36.0611],
    "青海": [101.7782, 36.6171],
    "宁夏": [106.2309, 38.4872],
    "新疆": [87.6168, 43.8256],
}


CITY_COORDS = {
    "北京": [116.4074, 39.9042],
    "上海": [121.4737, 31.2304],
    "广州": [113.2644, 23.1291],
    "深圳": [114.0579, 22.5431],
    "成都": [104.0665, 30.5728],
    "重庆": [106.5516, 29.5630],
    "杭州": [120.1551, 30.2741],
    "武汉": [114.3054, 30.5931],
    "南京": [118.7969, 32.0603],
    "苏州": [120.5853, 31.2989],
    "天津": [117.2000, 39.1333],
    "西安": [108.9402, 34.3416],
    "长沙": [112.9388, 28.2282],
    "郑州": [113.6254, 34.7466],
    "青岛": [120.3826, 36.0671],
    "宁波": [121.5503, 29.8746],
    "无锡": [120.3119, 31.4912],
    "合肥": [117.2272, 31.8206],
    "佛山": [113.1214, 23.0215],
    "东莞": [113.7518, 23.0207],
    "昆明": [102.8329, 24.8801],
    "福州": [119.2965, 26.0745],
    "厦门": [118.0894, 24.4798],
    "济南": [117.1201, 36.6512],
    "大连": [121.6147, 38.9140],
    "沈阳": [123.4315, 41.8057],
    "长春": [125.3235, 43.8171],
    "哈尔滨": [126.6425, 45.7567],
    "石家庄": [114.5149, 38.0428],
    "太原": [112.5489, 37.8706],
    "呼和浩特": [111.7510, 40.8415],
    "南昌": [115.8582, 28.6829],
    "南宁": [108.3275, 22.8152],
    "贵阳": [106.6302, 26.6470],
    "兰州": [103.8343, 36.0611],
    "西宁": [101.7782, 36.6171],
    "银川": [106.2309, 38.4872],
    "乌鲁木齐": [87.6168, 43.8256],
    "拉萨": [91.1175, 29.6475],
    "海口": [110.3312, 20.0311],
    "三亚": [109.5119, 18.2528],
    "温州": [120.6994, 27.9949],
    "金华": [119.6474, 29.0791],
    "嘉兴": [120.7555, 30.7461],
    "绍兴": [120.5802, 30.0303],
    "泉州": [118.6757, 24.8741],
    "漳州": [117.6473, 24.5135],
    "烟台": [121.4479, 37.4638],
    "潍坊": [119.1618, 36.7069],
    "临沂": [118.3564, 35.1047],
    "唐山": [118.1802, 39.6309],
    "保定": [115.4646, 38.8739],
    "洛阳": [112.4540, 34.6197],
    "南阳": [112.5283, 32.9908],
    "宜昌": [111.2865, 30.6919],
    "襄阳": [112.1224, 32.0090],
    "株洲": [113.1339, 27.8274],
    "湘潭": [112.9440, 27.8297],
    "常德": [111.6985, 29.0316],
    "珠海": [113.5767, 22.2707],
    "中山": [113.3928, 22.5176],
    "惠州": [114.4168, 23.1115],
    "汕头": [116.6819, 23.3541],
    "柳州": [109.4155, 24.3255],
    "桂林": [110.2902, 25.2736],
    "绵阳": [104.6796, 31.4675],
    "德阳": [104.3979, 31.1270],
    "遵义": [106.9274, 27.7257],
    "大理": [100.2676, 25.6065],
    "曲靖": [103.7962, 25.4900],
    "玉溪": [102.5471, 24.3518],
}


def stable_jitter(province: str, city: str) -> tuple[float, float]:
    digest = hashlib.md5(f"{province}:{city}".encode("utf-8")).hexdigest()
    a = int(digest[:8], 16) / 0xFFFFFFFF
    b = int(digest[8:16], 16) / 0xFFFFFFFF
    return (a - 0.5) * 2.2, (b - 0.5) * 1.6


def city_coord(province: str, city: str) -> list[float]:
    if city in CITY_COORDS:
        return CITY_COORDS[city]
    base = PROVINCE_COORDS.get(province, [105.0, 35.0])
    dx, dy = stable_jitter(province, city)
    return [round(base[0] + dx, 4), round(base[1] + dy, 4)]


def round_records(records: list[dict], digits: int = 3) -> list[dict]:
    rounded = []
    for record in records:
        out = {}
        for key, value in record.items():
            if isinstance(value, float):
                out[key] = round(value, digits)
            else:
                out[key] = value
        rounded.append(out)
    return rounded


def build_payload() -> dict:
    abm_agents = pd.read_csv(MANIFEST_DIR / "ABM" / "tables" / "abm_city_brand_agent_results.csv")
    if "current_ai_capability" not in abm_agents.columns and "ai_capability" in abm_agents.columns:
        abm_agents["current_ai_capability"] = abm_agents["ai_capability"]
    if "market_share" not in abm_agents.columns:
        abm_agents["market_share"] = 0.0
    if "is_price_war" not in abm_agents.columns:
        abm_agents["is_price_war"] = 0
    if "membership_penetration" not in abm_agents.columns:
        abm_agents["membership_penetration"] = 0.0
    for col, default in {
        "competitor_market_share": 0.0,
        "competitor_price_index": 1.0,
        "competitor_is_price_war": 0,
        "competitor_promotion_intensity": 0.0,
        "consumer_trust_index": 0.0,
        "consumer_price_sensitivity": 0.0,
        "consumer_demand_pressure": 0.0,
        "consumer_yum_share_delta_pp": 0.0,
        "consumer_competitor_share_delta_pp": 0.0,
        "consumer_trust_delta_pp": 0.0,
        "competitor_global_qsr_pressure": 0.0,
        "competitor_local_value_pressure": 0.0,
        "competitor_coffee_snack_pressure": 0.0,
        "dominant_competitor_archetype": "",
        "urban_efficiency_share": 0.0,
        "student_value_share": 0.0,
        "family_weekend_share": 0.0,
        "small_town_explorer_share": 0.0,
        "dominant_consumer_persona": "",
        "reported_delivery_mix": 0.0,
        "delivery_mix": 0.0,
        "self_delivery_control": 0.0,
        "delivery_control_index": 0.0,
        "owned_delivery_mix": 0.0,
    }.items():
        if col not in abm_agents.columns:
            abm_agents[col] = default
    abm_comp = pd.read_csv(MANIFEST_DIR / "ABM" / "tables" / "abm_2028_strategy_comparison.csv")
    competitor_path = MANIFEST_DIR / "ABM" / "tables" / "abm_competitor_agent_results.csv"
    consumer_path = MANIFEST_DIR / "ABM" / "tables" / "abm_consumer_pool_results.csv"
    competitor_agents = pd.read_csv(competitor_path) if competitor_path.exists() else pd.DataFrame()
    consumer_pools = pd.read_csv(consumer_path) if consumer_path.exists() else pd.DataFrame()
    emergence_path = MANIFEST_DIR / "ABM" / "tables" / "abm_true_emergence_metrics.csv"
    emergence_ts_path = MANIFEST_DIR / "ABM" / "tables" / "abm_true_emergence_timeseries.csv"
    emergence_metrics = pd.read_csv(emergence_path) if emergence_path.exists() else pd.DataFrame()
    emergence_timeseries = pd.read_csv(emergence_ts_path) if emergence_ts_path.exists() else pd.DataFrame()
    ml_metrics = pd.read_csv(MANIFEST_DIR / "ML" / "tables" / "ml_validation_metrics.csv")
    generation = pd.read_csv(MANIFEST_DIR / "generation" / "tables" / "generation_strategy_lift_and_score.csv")
    agent_trace = pd.read_csv(MANIFEST_DIR / "ai_agent_pipeline_trace.csv")
    calibration = pd.read_csv(MANIFEST_DIR / "ABM" / "tables" / "abm_calibration_report.csv")
    abm_validation_path = MANIFEST_DIR / "ABM" / "tables" / "abm_parameter_historical_validation_summary.csv"
    abm_validation = pd.read_csv(abm_validation_path) if abm_validation_path.exists() else pd.DataFrame()

    abm_agents["coord"] = abm_agents.apply(lambda r: city_coord(r["province"], r["city"]), axis=1)
    abm_agents["revenue_cny_b"] = abm_agents["current_revenue_10k_cny"] / 100000.0
    abm_agents["profit_cny_b"] = abm_agents["op_profit_10k_cny"] / 100000.0
    abm_agents["plps_composite"] = abm_agents[
        [
            "point_unit_economics_score_0_1",
            "line_operation_score_0_1",
            "plane_platform_score_0_1",
            "solid_ecosystem_score_0_1",
        ]
    ].mean(axis=1)
    abm_agents["interaction_intensity"] = (
        12.0 * abm_agents["consumer_yum_share_delta_pp"].abs()
        + 8.0 * abm_agents["consumer_trust_delta_pp"].abs()
        + 30.0 * abm_agents["competitor_is_price_war"].astype(float)
        + 22.0 * abm_agents["is_price_war"].astype(float)
        + 18.0 * abm_agents["competition_pressure_0_1"].astype(float)
        + 10.0 * abm_agents["competitor_promotion_intensity"].astype(float)
        + 12.0 * abm_agents["delivery_control_index"].astype(float)
        + 10.0 * (abm_agents["market_share"].astype(float) - abm_agents["competitor_market_share"].astype(float)).abs()
    ).clip(lower=0.0, upper=100.0)

    terminal = abm_agents[abm_agents["year"].eq(2028)].copy()
    if "current_ai_capability" not in terminal.columns and "ai_capability" in terminal.columns:
        terminal["current_ai_capability"] = terminal["ai_capability"]
    if "market_share" not in terminal.columns:
        terminal["market_share"] = 0.0
    if "is_price_war" not in terminal.columns:
        terminal["is_price_war"] = 0
    if "membership_penetration" not in terminal.columns:
        terminal["membership_penetration"] = 0.0
    for col, default in {
        "competitor_market_share": 0.0,
        "competitor_price_index": 1.0,
        "competitor_is_price_war": 0,
        "competitor_promotion_intensity": 0.0,
        "consumer_trust_index": 0.0,
        "consumer_price_sensitivity": 0.0,
        "consumer_demand_pressure": 0.0,
        "consumer_yum_share_delta_pp": 0.0,
        "consumer_competitor_share_delta_pp": 0.0,
        "consumer_trust_delta_pp": 0.0,
        "competitor_global_qsr_pressure": 0.0,
        "competitor_local_value_pressure": 0.0,
        "competitor_coffee_snack_pressure": 0.0,
        "dominant_competitor_archetype": "",
        "urban_efficiency_share": 0.0,
        "student_value_share": 0.0,
        "family_weekend_share": 0.0,
        "small_town_explorer_share": 0.0,
        "dominant_consumer_persona": "",
        "reported_delivery_mix": 0.0,
        "delivery_mix": 0.0,
        "self_delivery_control": 0.0,
        "delivery_control_index": 0.0,
        "owned_delivery_mix": 0.0,
    }.items():
        if col not in terminal.columns:
            terminal[col] = default
    terminal["coord"] = terminal.apply(lambda r: city_coord(r["province"], r["city"]), axis=1)
    terminal["revenue_cny_b"] = terminal["current_revenue_10k_cny"] / 100000.0
    terminal["profit_cny_b"] = terminal["op_profit_10k_cny"] / 100000.0
    terminal["plps_composite"] = terminal[
        [
            "point_unit_economics_score_0_1",
            "line_operation_score_0_1",
            "plane_platform_score_0_1",
            "solid_ecosystem_score_0_1",
        ]
    ].mean(axis=1)

    province = (
        terminal.groupby(["scenario_id", "scenario_label", "brand", "province"], as_index=False)
        .agg(
            total_store_count=("current_store_count", "sum"),
            revenue_cny_b=("revenue_cny_b", "sum"),
            op_profit_cny_b=("profit_cny_b", "sum"),
            op_margin_pct=("op_margin_pct", "mean"),
            store_success_probability=("store_success_probability", "mean"),
            competition_pressure=("competition_pressure_0_1", "mean"),
            ai_capability=("current_ai_capability", "mean"),
            market_share=("market_share", "mean"),
            price_war_city_share=("is_price_war", "mean"),
            competitor_market_share=("competitor_market_share", "mean"),
            competitor_price_index=("competitor_price_index", "mean"),
            competitor_price_war_city_share=("competitor_is_price_war", "mean"),
            competitor_promotion_intensity=("competitor_promotion_intensity", "mean"),
            competitor_global_qsr_pressure=("competitor_global_qsr_pressure", "mean"),
            competitor_local_value_pressure=("competitor_local_value_pressure", "mean"),
            competitor_coffee_snack_pressure=("competitor_coffee_snack_pressure", "mean"),
            consumer_trust_index=("consumer_trust_index", "mean"),
            consumer_price_sensitivity=("consumer_price_sensitivity", "mean"),
            consumer_demand_pressure=("consumer_demand_pressure", "mean"),
            consumer_yum_share_delta_pp=("consumer_yum_share_delta_pp", "mean"),
            consumer_competitor_share_delta_pp=("consumer_competitor_share_delta_pp", "mean"),
            consumer_trust_delta_pp=("consumer_trust_delta_pp", "mean"),
            urban_efficiency_share=("urban_efficiency_share", "mean"),
            student_value_share=("student_value_share", "mean"),
            family_weekend_share=("family_weekend_share", "mean"),
            small_town_explorer_share=("small_town_explorer_share", "mean"),
            delivery_mix=("delivery_mix", "mean"),
            delivery_control_index=("delivery_control_index", "mean"),
            owned_delivery_mix=("owned_delivery_mix", "mean"),
            interaction_intensity=("interaction_intensity", "mean"),
            membership_penetration=("membership_penetration", "mean"),
            plps_composite=("plps_composite", "mean"),
        )
    )

    province_year = (
        abm_agents.groupby(["scenario_id", "scenario_label", "brand", "year", "province"], as_index=False)
        .agg(
            total_store_count=("current_store_count", "sum"),
            revenue_cny_b=("revenue_cny_b", "sum"),
            op_profit_cny_b=("profit_cny_b", "sum"),
            op_margin_pct=("op_margin_pct", "mean"),
            store_success_probability=("store_success_probability", "mean"),
            competition_pressure=("competition_pressure_0_1", "mean"),
            ai_capability=("current_ai_capability", "mean"),
            market_share=("market_share", "mean"),
            price_war_city_share=("is_price_war", "mean"),
            competitor_market_share=("competitor_market_share", "mean"),
            competitor_price_index=("competitor_price_index", "mean"),
            competitor_price_war_city_share=("competitor_is_price_war", "mean"),
            competitor_promotion_intensity=("competitor_promotion_intensity", "mean"),
            competitor_global_qsr_pressure=("competitor_global_qsr_pressure", "mean"),
            competitor_local_value_pressure=("competitor_local_value_pressure", "mean"),
            competitor_coffee_snack_pressure=("competitor_coffee_snack_pressure", "mean"),
            consumer_trust_index=("consumer_trust_index", "mean"),
            consumer_price_sensitivity=("consumer_price_sensitivity", "mean"),
            consumer_demand_pressure=("consumer_demand_pressure", "mean"),
            consumer_yum_share_delta_pp=("consumer_yum_share_delta_pp", "mean"),
            consumer_competitor_share_delta_pp=("consumer_competitor_share_delta_pp", "mean"),
            consumer_trust_delta_pp=("consumer_trust_delta_pp", "mean"),
            urban_efficiency_share=("urban_efficiency_share", "mean"),
            student_value_share=("student_value_share", "mean"),
            family_weekend_share=("family_weekend_share", "mean"),
            small_town_explorer_share=("small_town_explorer_share", "mean"),
            delivery_mix=("delivery_mix", "mean"),
            delivery_control_index=("delivery_control_index", "mean"),
            owned_delivery_mix=("owned_delivery_mix", "mean"),
            interaction_intensity=("interaction_intensity", "mean"),
            membership_penetration=("membership_penetration", "mean"),
            plps_composite=("plps_composite", "mean"),
        )
    )

    city_cols = [
        "scenario_id",
        "scenario_label",
        "year",
        "brand",
        "province",
        "city",
        "city_tier",
        "coord",
        "current_store_count",
        "revenue_cny_b",
        "op_margin_pct",
        "store_success_probability",
        "competition_pressure_0_1",
        "current_ai_capability",
        "market_share",
        "is_price_war",
        "competitor_market_share",
        "competitor_price_index",
        "competitor_is_price_war",
        "competitor_promotion_intensity",
        "competitor_global_qsr_pressure",
        "competitor_local_value_pressure",
        "competitor_coffee_snack_pressure",
        "dominant_competitor_archetype",
        "consumer_trust_index",
        "consumer_price_sensitivity",
        "consumer_demand_pressure",
        "consumer_yum_share_delta_pp",
        "consumer_competitor_share_delta_pp",
        "consumer_trust_delta_pp",
        "urban_efficiency_share",
        "student_value_share",
        "family_weekend_share",
        "small_town_explorer_share",
        "dominant_consumer_persona",
        "membership_penetration",
        "delivery_mix",
        "delivery_control_index",
        "owned_delivery_mix",
        "interaction_intensity",
        "plps_composite",
        "expected_net_new_stores",
    ]
    city_points = (
        terminal.sort_values("current_store_count", ascending=False)
        .groupby(["scenario_id", "brand"], as_index=False)
        .head(90)[city_cols]
        .rename(
            columns={
                "current_store_count": "stores",
                "competition_pressure_0_1": "competition_pressure",
                "current_ai_capability": "ai_capability",
                "expected_net_new_stores": "net_new_stores",
            }
        )
    )
    city_year_points = (
        abm_agents.sort_values(["year", "current_store_count"], ascending=[True, False])
        .groupby(["scenario_id", "brand", "year"], as_index=False)
        .head(90)[city_cols]
        .rename(
            columns={
                "current_store_count": "stores",
                "competition_pressure_0_1": "competition_pressure",
                "current_ai_capability": "ai_capability",
                "expected_net_new_stores": "net_new_stores",
            }
        )
    )

    trend = (
        abm_agents.groupby(["scenario_id", "scenario_label", "brand", "year"], as_index=False)
        .agg(
            total_store_count=("current_store_count", "sum"),
            revenue_cny_b=("current_revenue_10k_cny", lambda s: s.sum() / 100000.0),
            op_profit_cny_b=("op_profit_10k_cny", lambda s: s.sum() / 100000.0),
            store_success_probability=("store_success_probability", "mean"),
            ai_capability=("current_ai_capability", "mean"),
            market_share=("market_share", "mean"),
            competitor_market_share=("competitor_market_share", "mean"),
            competitor_price_index=("competitor_price_index", "mean"),
            competitor_promotion_intensity=("competitor_promotion_intensity", "mean"),
            competitor_global_qsr_pressure=("competitor_global_qsr_pressure", "mean"),
            competitor_local_value_pressure=("competitor_local_value_pressure", "mean"),
            competitor_coffee_snack_pressure=("competitor_coffee_snack_pressure", "mean"),
            price_war_city_share=("is_price_war", "mean"),
            competitor_price_war_city_share=("competitor_is_price_war", "mean"),
            consumer_trust_index=("consumer_trust_index", "mean"),
            consumer_price_sensitivity=("consumer_price_sensitivity", "mean"),
            consumer_demand_pressure=("consumer_demand_pressure", "mean"),
            consumer_yum_share_delta_pp=("consumer_yum_share_delta_pp", "mean"),
            consumer_competitor_share_delta_pp=("consumer_competitor_share_delta_pp", "mean"),
            consumer_trust_delta_pp=("consumer_trust_delta_pp", "mean"),
            urban_efficiency_share=("urban_efficiency_share", "mean"),
            student_value_share=("student_value_share", "mean"),
            family_weekend_share=("family_weekend_share", "mean"),
            small_town_explorer_share=("small_town_explorer_share", "mean"),
            delivery_mix=("delivery_mix", "mean"),
            delivery_control_index=("delivery_control_index", "mean"),
            owned_delivery_mix=("owned_delivery_mix", "mean"),
            interaction_intensity=("interaction_intensity", "mean"),
            membership_penetration=("membership_penetration", "mean"),
        )
    )
    trend["op_margin_pct"] = trend["op_profit_cny_b"] / trend["revenue_cny_b"] * 100.0

    if not competitor_agents.empty:
        competitor_summary = (
            competitor_agents.groupby(["scenario_id", "scenario_label", "year"], as_index=False)
            .agg(
                competitor_market_share=("competitor_market_share", "mean"),
                competitor_price_index=("competitor_price_index", "mean"),
                competitor_price_war_city_share=("competitor_is_price_war", "mean"),
                competitor_promotion_intensity=("competitor_promotion_intensity", "mean"),
                competitor_store_count=("competitor_store_count", "sum"),
                competitor_global_qsr_pressure=("competitor_global_qsr_pressure", "mean"),
                competitor_local_value_pressure=("competitor_local_value_pressure", "mean"),
                competitor_coffee_snack_pressure=("competitor_coffee_snack_pressure", "mean"),
                luckin_proxy_store_count=("luckin_proxy_store_count", "sum"),
            )
        )
    else:
        competitor_summary = pd.DataFrame()

    if not consumer_pools.empty:
        consumer_summary = (
            consumer_pools.groupby(["scenario_id", "scenario_label", "year"], as_index=False)
            .agg(
                yum_market_share=("yum_market_share", "mean"),
                competitor_market_share=("competitor_market_share", "mean"),
                consumer_trust_index=("consumer_trust_index", "mean"),
                consumer_price_sensitivity=("consumer_price_sensitivity", "mean"),
                consumer_demand_pressure=("consumer_demand_pressure", "mean"),
                yum_share_delta_pp=("yum_share_delta_pp", "mean"),
                competitor_share_delta_pp=("competitor_share_delta_pp", "mean"),
                consumer_trust_delta_pp=("consumer_trust_delta_pp", "mean"),
                urban_efficiency_share=("urban_efficiency_share", "mean"),
                student_value_share=("student_value_share", "mean"),
                family_weekend_share=("family_weekend_share", "mean"),
                small_town_explorer_share=("small_town_explorer_share", "mean"),
            )
        )
    else:
        consumer_summary = pd.DataFrame()

    best_ml = (
        ml_metrics.sort_values(["target", "rmse", "mae"])
        .groupby("target")
        .head(1)[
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
                "direction_accuracy",
                "sample_warning",
            ]
        ]
    )
    if "sample_warning" in best_ml.columns:
        best_ml["sample_warning"] = best_ml["sample_warning"].fillna("")
    ml_tier_counts = (
        ml_metrics[ml_metrics["model"].ne("naive_last_observed")]
        .groupby("validity_tier", as_index=False)
        .size()
        .rename(columns={"size": "model_target_count"})
    )

    scenario_order = [
        "baseline_2026",
        "ai_store_ops",
        "membership_personalization",
        "lower_tier_franchise_expansion",
        "pizza_hut_ownership_close",
        "price_war_stress",
        "delivery_cost_shock",
        "combined_bi_strategy",
    ]
    labels = (
        terminal[["scenario_id", "scenario_label"]]
        .drop_duplicates()
        .set_index("scenario_id")["scenario_label"]
        .to_dict()
    )
    best_abm = (
        abm_comp[abm_comp["scenario_id"].ne("baseline_2026")]
        .sort_values(["brand", "strategy_score"], ascending=[True, False])
        .groupby("brand")
        .head(1)
    )
    best_generation = (
        generation[generation["scenario_id"].ne("baseline_2026")]
        .sort_values(["brand", "scenario_recommendation_score"], ascending=[True, False])
        .groupby("brand")
        .head(1)
    )
    abm_ranks = abm_comp[abm_comp["scenario_id"].ne("baseline_2026")].copy()
    abm_ranks["abm_rank"] = (
        abm_ranks.sort_values(["brand", "strategy_score"], ascending=[True, False])
        .groupby("brand")
        .cumcount()
        + 1
    )
    gen_ranks = generation[generation["scenario_id"].ne("baseline_2026")].copy()
    gen_ranks["generation_rank"] = (
        gen_ranks.sort_values(["brand", "scenario_recommendation_score"], ascending=[True, False])
        .groupby("brand")
        .cumcount()
        + 1
    )
    rank_alignment = abm_ranks[
        [
            "brand",
            "scenario_id",
            "scenario_label",
            "strategy_score",
            "revenue_lift_vs_baseline_pct",
            "op_margin_lift_vs_baseline_pp",
            "abm_rank",
        ]
    ].merge(
        gen_ranks[
            [
                "brand",
                "scenario_id",
                "scenario_recommendation_score",
                "revenue_growth_lift_pp",
                "op_margin_lift_pp",
                "generation_rank",
            ]
        ],
        on=["brand", "scenario_id"],
        how="left",
    )
    rank_alignment["rank_gap"] = (
        rank_alignment["generation_rank"].fillna(99).astype(int) - rank_alignment["abm_rank"].astype(int)
    )
    rank_alignment["abs_rank_gap"] = rank_alignment["rank_gap"].abs()

    def rank_note(row: pd.Series) -> str:
        if row["scenario_id"] == "combined_bi_strategy" and row["abm_rank"] == 1 and row["generation_rank"] == 1:
            return "主推荐一致：ABM 与 Monte Carlo 都把组合 BI 战略排第一。"
        if row["brand"] == "KFC" and row["scenario_id"] == "lower_tier_franchise_expansion":
            return "分歧是可解释的：ABM 把同层级扩张扩散和低线城市网络效应显性化；条件 Monte Carlo 较线性、较保守。"
        if row["abs_rank_gap"] >= 2:
            return "次级排序分歧：适合在答辩中解释为模型视角差异，不作为主推荐证据。"
        return "次级排序接近：可作为备选情景比较，不替代 combined 主线。"

    def rank_status(row: pd.Series) -> str:
        if row["scenario_id"] == "combined_bi_strategy" and row["abm_rank"] == 1 and row["generation_rank"] == 1:
            return "agreement"
        if row["abs_rank_gap"] >= 2:
            return "divergence"
        return "near"

    rank_alignment["status"] = rank_alignment.apply(rank_status, axis=1)
    rank_alignment["interpretation"] = rank_alignment.apply(rank_note, axis=1)
    optimized_abm_variant = "fixed_abm_brand_stage_maturity_whitespace_brand_calibrated"
    rank_abm_variant = "fixed_abm_brand_stage_maturity_whitespace_rank_top20"
    if not abm_validation.empty:
        abm_holdout = abm_validation[
            abm_validation["split"].eq("holdout_2023_2025")
            & abm_validation["target"].isin(["next_revenue_growth_pct", "next_store_growth_pct"])
            & abm_validation["rule_variant"].eq(optimized_abm_variant)
        ].copy()
        if abm_holdout.empty:
            abm_holdout = abm_validation[
                abm_validation["split"].eq("holdout_2023_2025")
                & abm_validation["target"].isin(["next_revenue_growth_pct", "next_store_growth_pct"])
            ].copy()
        abm_rank_holdout = abm_validation[
            abm_validation["split"].eq("holdout_2023_2025")
            & abm_validation["rule_variant"].eq(rank_abm_variant)
        ].copy()
        abm_success_holdout = abm_validation[
            abm_validation["split"].eq("holdout_2023_2025")
            & abm_validation["target"].eq("next_store_success_flag")
            & abm_validation["rule_variant"].eq("fixed_abm_success_rule_intercept_calibrated")
        ].copy()
        abm_history_evidence = "; ".join(
            f"{r.target.replace('next_', '').replace('_pct', '%')}: RMSE +{r.rmse_improvement_pct:.1f}%, Spearman {r.spearman_rank_corr:.2f}"
            for r in abm_holdout.itertuples()
        )
        if not abm_rank_holdout.empty:
            rank_text = "; ".join(
                f"{r.target.replace('next_', '').replace('_top20_flag', ' top20')}: AUC {r.auc_rank:.2f}, "
                f"precision {r.rank_top20_precision:.1%}/{r.rank_top20_baseline:.1%}"
                for r in abm_rank_holdout.itertuples()
            )
            abm_history_evidence += "; rank pool: " + rank_text
        if not abm_success_holdout.empty:
            r = abm_success_holdout.iloc[0]
            abm_history_evidence += (
                f"; store_success: Brier +{float(r['brier_improvement_pct']):.1f}%, AUC {float(r['auc_rank']):.2f}"
            )
    else:
        abm_holdout = pd.DataFrame()
        abm_history_evidence = "historical parameter validation not available"
    model_lanes = [
        {
            "model": "ABM-PLPS",
            "role": "真 ABM 涌现沙盘",
            "question": "门店、竞争对手、消费者效用池和监管冲击如何通过 PLPS 规则涌现出份额迁移、价格战和扩张波。",
            "evidence": "; ".join(
                f"{r.brand}: {r.scenario_label} score {r.strategy_score:.3f}"
                for r in best_abm.itertuples()
            ) + " | 历史方向性校验: " + abm_history_evidence,
            "boundary": "城市级输出是仿真，不是门店 census；收入绝对值是 proxy，展示优先使用 lift% 和排序；历史验证支持方向性和高增长城市池识别，不能表述为强点预测。",
            "priority": 1,
        },
        {
            "model": "ML",
            "role": "历史有效性",
            "question": "历史观察指标是否支持战略叙事的方向性边界，而不是独立证明战略正确。",
            "evidence": (
                "Validity tiers — "
                + "; ".join(
                    f"{r.target.replace('_usd_m','').replace('_pct','%')}: {r.validity_tier}, "
                    f"RMSE {r.rmse:.2f}/{r.naive_rmse:.2f}, DA {r.direction_accuracy:.1%}"
                    for r in best_ml.itertuples()
                )
            ),
            "boundary": "样本小（29行）；ML 是 historical guardrail。SSSG 和极小窗口指标不能被包装成强验证。",
            "priority": 2,
        },
        {
            "model": "Monte Carlo Generator",
            "role": "不确定性边界",
            "question": "同一战略在 upside/downside 分布中是否稳健。",
            "evidence": "; ".join(
                f"{r.brand}: {r.scenario_id} score {r.scenario_recommendation_score:.3f}"
                for r in best_generation.itertuples()
            ),
            "boundary": "条件残差抽样器是生成原型，不是历史真实性证明。",
            "priority": 3,
        },
    ]
    strategy_roles = [
        {
            "scenario_id": "combined_bi_strategy",
            "role": "主推荐",
            "headline": "组合 BI 战略",
            "logic": "AI store ops 强化 Line，会员个性化强化 Plane，下沉加盟只在高成功率城市放量；Pizza Hut 交易作为协同增益。",
            "priority": 1,
        },
        {
            "scenario_id": "pizza_hut_ownership_close",
            "role": "条件选项",
            "headline": "Pizza Hut ownership close",
            "logic": "交易关闭后改善 Pizza Hut 单店经济与长期扩张约束，但不应当作 baseline。",
            "priority": 2,
        },
        {
            "scenario_id": "lower_tier_franchise_expansion",
            "role": "增长工具",
            "headline": "下沉加盟扩张",
            "logic": "只在 PLPS 和成功概率达标城市加速，避免把扩张速度误当战略质量。",
            "priority": 3,
        },
        {
            "scenario_id": "price_war_stress",
            "role": "防守情景",
            "headline": "价格战压力",
            "logic": "用于回答竞争冲击下的韧性，不作为增长主线。",
            "priority": 4,
        },
        {
            "scenario_id": "delivery_cost_shock",
            "role": "防守情景",
            "headline": "配送成本冲击",
            "logic": "用于展示 AI 调度与门店运营效率对成本冲击的缓冲。",
            "priority": 5,
        },
    ]
    payload = {
        "meta": {
            "title": "KFC 中国沙盘战略模拟",
            "architecture": "ECharts dashboard + True Mesa ABM-PLPS + ML validity + Monte Carlo scenarios",
            "mapBoundary": "City coordinates are cartographic proxies based on province/city anchors; not observed store GPS.",
            "heroAsset": "./dashboard/assets/kfc_strategy_command_banner.png",
        },
        "scenarioOrder": scenario_order,
        "scenarioLabels": labels,
        "brands": ["KFC", "Pizza Hut"],
        "modelLanes": round_records(model_lanes),
        "strategyRoles": strategy_roles,
        "abmCalibration": round_records(calibration.to_dict("records")),
        "years": sorted(int(y) for y in abm_agents["year"].dropna().unique()),
        "province": round_records(province.to_dict("records")),
        "provinceYear": round_records(province_year.to_dict("records")),
        "cityPoints": round_records(city_points.to_dict("records")),
        "cityYearPoints": round_records(city_year_points.to_dict("records")),
        "strategyComparison": round_records(abm_comp.to_dict("records")),
        "rankAlignment": round_records(rank_alignment.to_dict("records")),
        "abmHistoricalValidation": round_records(abm_validation.to_dict("records")) if not abm_validation.empty else [],
        "trend": round_records(trend.to_dict("records")),
        "mlBest": round_records(best_ml.to_dict("records")),
        "mlTierCounts": round_records(ml_tier_counts.to_dict("records")),
        "generation": round_records(generation.to_dict("records")),
        "trueAbmEmergence": round_records(emergence_metrics.to_dict("records")) if not emergence_metrics.empty else [],
        "trueAbmTimeseries": round_records(emergence_timeseries.to_dict("records")) if not emergence_timeseries.empty else [],
        "competitorAgents": round_records(competitor_summary.to_dict("records")) if not competitor_summary.empty else [],
        "consumerPools": round_records(consumer_summary.to_dict("records")) if not consumer_summary.empty else [],
        "agentArchitecture": {
            "yumCityBrandAgents": int(abm_agents[["scenario_id", "brand", "city"]].drop_duplicates().shape[0] / max(1, abm_agents["scenario_id"].nunique())),
            "competitorAgents": int(competitor_agents["city"].nunique()) if not competitor_agents.empty else 0,
            "consumerPoolAgents": int(consumer_pools["city"].nunique()) if not consumer_pools.empty else 0,
            "governmentAgents": 1,
        },
        "agentTrace": agent_trace.to_dict("records"),
    }
    return payload


def main() -> None:
    DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    out = DASHBOARD_DIR / "sandbox_data.js"
    out.write_text(
        "window.KFC_SANDBOX_DATA = "
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )
    print(out)
    print(f"province rows={len(payload['province'])} city points={len(payload['cityPoints'])}")


if __name__ == "__main__":
    main()
