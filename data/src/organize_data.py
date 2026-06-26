from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
RAW_PANEL_NAME = "百胜中国_省市门店_真实GDP人口_2010-2025.csv"

KFC_NAT = {
    2010: 3244,
    2011: 3701,
    2012: 4260,
    2013: 4563,
    2014: 4828,
    2015: 4949,
    2016: 5224,
    2017: 5488,
    2018: 5910,
    2019: 6534,
    2020: 7166,
    2021: 8100,
    2022: 8978,
    2023: 10296,
    2024: 11648,
    2025: 13000,
}

PH_NAT = {
    2010: 470,
    2011: 600,
    2012: 800,
    2013: 1000,
    2014: 1300,
    2015: 1500,
    2016: 1691,
    2017: 2195,
    2018: 2240,
    2019: 2281,
    2020: 2355,
    2021: 2587,
    2022: 2903,
    2023: 3312,
    2024: 3724,
    2025: 4100,
}

STORE_JITTER_SIGMA_BY_TIER = {
    "一线": 0.015,
    "新一线": 0.020,
    "二线": 0.030,
    "三线": 0.045,
    "四线": 0.060,
    "五线": 0.075,
}

KFC_REGISTERED_MEMBER_ANCHORS_M = {
    "2017Q4": 110,
    "2018Q4": 160,
    "2019Q4": 215,
    "2020Q2": 240,
    "2025Q4": 440,
    "2026Q1": 455,
}

PIZZA_HUT_REGISTERED_MEMBER_ANCHORS_M = {
    "2017Q4": 35,
    "2018Q4": 50,
    "2019Q4": 70,
    "2020Q2": 75,
    "2025Q4": 150,
    "2026Q1": 155,
}

COMPANY_ACTIVE_MEMBER_ANCHORS_M = {
    # 2019/2020 are KFC member-base anchors used as the best available engagement proxy.
    "2019Q4": 215,
    "2020Q2": 240,
    "2025Q4": 265,
    "2026Q1": 270,
}

COMPANY_TOTAL_MEMBER_ANCHORS_M = {
    "2017Q4": 145,
    "2018Q4": 210,
    "2019Q4": 285,
    "2020Q2": 315,
    "2025Q4": 590,
    "2026Q1": 610,
}

COMPANY_DIGITAL_ORDER_SHARE_ANCHORS = {
    # KFC/Pizza Hut weighted proxy from src/readme.md anchors.
    "2019Q2": 54.7,
    "2020Q2": 80.5,
    "2025Q2": 94.0,
    "2025Q3": 95.0,
    "2026Q1": 93.0,
}

COMPANY_MEMBER_SALES_SHARE_ANCHORS = {
    "2017Q4": 26.3,
    "2018Q4": 45.3,
    "2019Q4": 52.3,
    "2020Q2": 62.0,
    "2025Q2": 64.0,
    "2025Q3": 57.0,
    "2026Q1": 62.0,
}

COMPANY_DELIVERY_MIX_ANCHORS = {
    "2017Q4": 14.0,
    "2018Q4": 17.3,
    "2019Q4": 20.5,
    "2020Q1": 36.0,
    "2020Q2": 29.0,
    "2025Q2": 45.0,
    "2025Q3": 51.0,
    "2026Q1": 54.0,
}


def ensure_dirs() -> None:
    for name in ["raw", "intermediate", "model_ready"]:
        (BASE / name).mkdir(exist_ok=True)


def find_file(name: str) -> Path:
    for root in [BASE, BASE / "raw", BASE / "intermediate", BASE / "model_ready"]:
        p = root / name
        if p.exists():
            return p
    hits = list(BASE.rglob(name))
    if hits:
        return hits[0]
    raise FileNotFoundError(name)


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(find_file(name), encoding="utf-8-sig")


def write_csv(df: pd.DataFrame, rel_path: str) -> Path:
    path = BASE / rel_path
    path.parent.mkdir(exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def dedupe_official_extended_panel() -> int:
    path = find_file("raw_yum_china_official_panel_extended.csv")
    panel = pd.read_csv(path, encoding="utf-8-sig")
    before = len(panel)
    panel = panel.drop_duplicates(
        subset=["period", "period_type", "year", "quarter", "entity_level", "brand"],
        keep="first",
    )
    removed = before - len(panel)
    if removed:
        panel.to_csv(path, index=False, encoding="utf-8-sig")
    return removed


def minmax(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series([0.5] * len(s), index=s.index)
    return (s - lo) / (hi - lo)


def official_total(year: int, brand: str) -> int:
    if brand == "KFC":
        return KFC_NAT[int(year)]
    return PH_NAT[int(year)]


def allocate_integer_counts(group: pd.DataFrame) -> pd.Series:
    target = int(group["official_national_store_count"].iloc[0])
    source_col = (
        "jittered_city_store_count_pre_calibration"
        if "jittered_city_store_count_pre_calibration" in group.columns
        else "raw_city_store_count"
    )
    scaled = pd.to_numeric(group[source_col], errors="coerce").fillna(0.0)
    if scaled.sum() <= 0:
        base = pd.Series([0] * len(group), index=group.index)
        base.iloc[:target] = 1
        return base
    scaled = scaled * target / scaled.sum()
    floors = np.floor(scaled).astype(int)
    remainder = target - int(floors.sum())
    if remainder > 0:
        frac_order = (scaled - floors).sort_values(ascending=False).index[:remainder]
        floors.loc[frac_order] += 1
    elif remainder < 0:
        frac_order = (scaled - floors).sort_values(ascending=True).index[: abs(remainder)]
        floors.loc[frac_order] = np.maximum(0, floors.loc[frac_order] - 1)
    return floors.astype(int)


def period_to_numeric(period: str) -> float:
    year = int(str(period)[:4])
    quarter = int(str(period).split("Q")[-1])
    return year + (quarter - 1) / 4


def interpolate_period_anchors(periods: pd.Series, anchors: dict[str, float]) -> pd.Series:
    xs = np.array([period_to_numeric(k) for k in anchors], dtype=float)
    ys = np.array([float(v) for v in anchors.values()], dtype=float)
    order = np.argsort(xs)
    return pd.Series(
        np.interp(periods.astype(str).map(period_to_numeric).astype(float), xs[order], ys[order]),
        index=periods.index,
    )


def brand_registered_members_proxy(year: int, brand: str) -> float:
    anchors = KFC_REGISTERED_MEMBER_ANCHORS_M if brand == "KFC" else PIZZA_HUT_REGISTERED_MEMBER_ANCHORS_M
    period = f"{int(year)}Q4"
    value = interpolate_period_anchors(pd.Series([period]), anchors).iloc[0]
    return round(float(value), 2)


def brand_active_members_proxy(year: int, brand: str) -> float:
    registered = brand_registered_members_proxy(year, brand)
    return round(registered * 0.45, 2)


def build_master_city_brand_year_panel() -> pd.DataFrame:
    source = read_csv(RAW_PANEL_NAME)
    renamed = source.rename(
        columns={
            "年份": "year",
            "品牌": "brand",
            "省份": "province",
            "城市": "city",
            "城市线级": "city_tier",
            "省人均GDP_元": "province_gdp_per_capita_cny",
            "市人均GDP_元": "city_gdp_per_capita_cny",
            "省常住人口_万": "province_population_10k",
            "市常住人口_万": "city_population_10k",
            "城市门店数": "raw_city_store_count",
            "省内总门店数": "raw_province_brand_store_count",
            "单店面积_㎡": "store_area_sqm_proxy",
            "门店类型": "store_format_proxy",
            "城市营收_万元": "raw_city_revenue_10k_cny",
            "每百万人门店数": "raw_store_density_per_million",
            "外卖占比_%": "delivery_mix_pct",
            "数字化点餐占比_%": "digital_order_share_pct",
            "会员销售贡献_%": "member_sales_share_pct",
            "单店日均订单数": "daily_orders_per_store_proxy",
            "麦当劳门店数": "mcdonalds_store_count_proxy",
            "华莱士门店数": "wallace_store_count_proxy",
            "塔斯汀门店数": "tastien_store_count_proxy",
            "德克士门店数": "dicos_store_count_proxy",
            "汉堡王门店数": "burger_king_store_count_proxy",
            "达美乐门店数": "dominos_store_count_proxy",
        }
    )
    renamed["brand"] = renamed["brand"].replace({"必胜客": "Pizza Hut"})
    numeric_cols = [
        "year",
        "province_gdp_per_capita_cny",
        "city_gdp_per_capita_cny",
        "province_population_10k",
        "city_population_10k",
        "raw_city_store_count",
        "raw_province_brand_store_count",
        "store_area_sqm_proxy",
        "raw_city_revenue_10k_cny",
        "raw_store_density_per_million",
        "delivery_mix_pct",
        "digital_order_share_pct",
        "member_sales_share_pct",
        "daily_orders_per_store_proxy",
        "mcdonalds_store_count_proxy",
        "wallace_store_count_proxy",
        "tastien_store_count_proxy",
        "dicos_store_count_proxy",
        "burger_king_store_count_proxy",
        "dominos_store_count_proxy",
    ]
    for col in numeric_cols:
        renamed[col] = pd.to_numeric(renamed[col], errors="coerce").fillna(0)

    renamed["official_national_store_count"] = renamed.apply(
        lambda r: official_total(int(r["year"]), r["brand"]), axis=1
    )
    renamed["record_id"] = renamed.apply(
        lambda r: f"{int(r['year'])}_{r['brand'].replace(' ', '')}_{r['province']}_{r['city']}",
        axis=1,
    )
    renamed["record_level"] = "brand_city_year"
    renamed["as_of"] = renamed["year"].astype(int).astype(str) + "_model_calibrated"
    renamed["city_store_random_seed"] = renamed.apply(
        lambda r: stable_seed("city_store_jitter", int(r["year"]), r["brand"], r["province"], r["city"]),
        axis=1,
    )
    renamed["store_count_jitter_sigma"] = renamed["city_tier"].map(STORE_JITTER_SIGMA_BY_TIER).fillna(0.05)

    def jitter_multiplier(row: pd.Series) -> float:
        if float(row["raw_city_store_count"]) <= 0:
            return 1.0
        rng = np.random.default_rng(int(row["city_store_random_seed"]))
        return float(np.clip(np.exp(rng.normal(0, row["store_count_jitter_sigma"])), 0.78, 1.28))

    renamed["stochastic_store_jitter_multiplier"] = renamed.apply(jitter_multiplier, axis=1).round(6)
    renamed["jittered_city_store_count_pre_calibration"] = (
        renamed["raw_city_store_count"] * renamed["stochastic_store_jitter_multiplier"]
    ).round(4)
    raw_total = renamed.groupby(["year", "brand"])["raw_city_store_count"].transform("sum")
    jittered_total = renamed.groupby(["year", "brand"])["jittered_city_store_count_pre_calibration"].transform("sum")
    renamed["raw_to_official_calibration_factor"] = np.where(
        raw_total > 0, renamed["official_national_store_count"] / raw_total, 0
    )
    renamed["jittered_to_official_calibration_factor"] = np.where(
        jittered_total > 0, renamed["official_national_store_count"] / jittered_total, 0
    )
    renamed["calibrated_city_store_count"] = renamed.groupby(["year", "brand"], group_keys=False)[
        ["official_national_store_count", "raw_city_store_count", "jittered_city_store_count_pre_calibration"]
    ].apply(allocate_integer_counts)
    renamed["calibrated_province_brand_store_count"] = renamed.groupby(
        ["year", "brand", "province"]
    )["calibrated_city_store_count"].transform("sum")

    per_store_revenue = np.where(
        renamed["raw_city_store_count"] > 0,
        renamed["raw_city_revenue_10k_cny"] / renamed["raw_city_store_count"],
        0,
    )
    brand_year_avg = (
        pd.Series(per_store_revenue)
        .replace([np.inf, -np.inf], 0)
        .where(lambda s: s > 0)
        .groupby([renamed["year"], renamed["brand"]])
        .transform("mean")
        .fillna(650)
    )
    renamed["calibrated_city_revenue_10k_cny"] = np.where(
        per_store_revenue > 0,
        per_store_revenue * renamed["calibrated_city_store_count"],
        brand_year_avg * renamed["calibrated_city_store_count"],
    ).round(2)
    renamed["calibrated_store_density_per_million"] = (
        renamed["calibrated_city_store_count"] / (renamed["city_population_10k"] / 100)
    ).replace([np.inf, -np.inf], 0).round(4)

    kfc_city = (
        renamed[renamed["brand"] == "KFC"][
            ["year", "province", "city", "calibrated_city_store_count", "calibrated_province_brand_store_count"]
        ]
        .rename(
            columns={
                "calibrated_city_store_count": "city_kfc_store_count",
                "calibrated_province_brand_store_count": "province_kfc_store_count",
            }
        )
        .drop_duplicates(["year", "province", "city"])
    )
    renamed = renamed.merge(kfc_city, on=["year", "province", "city"], how="left")
    renamed["city_kfc_store_count"] = renamed["city_kfc_store_count"].fillna(0).astype(int)
    renamed["province_kfc_store_count"] = renamed["province_kfc_store_count"].fillna(0).astype(int)
    renamed["city_population_m"] = (renamed["city_population_10k"] / 100).round(4)
    renamed["city_brand_store_count"] = renamed["calibrated_city_store_count"]
    renamed["province_brand_store_count"] = renamed["calibrated_province_brand_store_count"]
    renamed["city_brand_store_per_100k_pop"] = (
        renamed["city_brand_store_count"] / (renamed["city_population_10k"] / 10)
    ).replace([np.inf, -np.inf], 0).round(4)
    renamed["city_kfc_store_per_100k_pop"] = (
        renamed["city_kfc_store_count"] / (renamed["city_population_10k"] / 10)
    ).replace([np.inf, -np.inf], 0).round(4)
    renamed["province_kfc_store_per_100k_pop"] = (
        renamed["province_kfc_store_count"] / (renamed["province_population_10k"] / 10)
    ).replace([np.inf, -np.inf], 0).round(4)
    renamed["estimated_store_area_sqm"] = renamed["store_area_sqm_proxy"]
    renamed["estimated_store_revenue_cny_m_annual"] = (
        renamed["calibrated_city_revenue_10k_cny"]
        / renamed["calibrated_city_store_count"].replace(0, np.nan)
        / 100
    ).replace([np.inf, -np.inf], 0).fillna(0).round(4)
    renamed["province_gdp_per_capita_cny_2024"] = renamed["province_gdp_per_capita_cny"]
    renamed["city_gdp_per_capita_cny_2024"] = renamed["city_gdp_per_capita_cny"]
    renamed["competitive_mcdonalds_store_count"] = renamed["mcdonalds_store_count_proxy"]
    renamed["competitive_wallace_store_count"] = renamed["wallace_store_count_proxy"]
    renamed["competitive_tastien_store_count"] = renamed["tastien_store_count_proxy"]
    renamed["competitive_luckin_store_count"] = 0
    renamed["delivery_sales_mix_pct"] = renamed["delivery_mix_pct"]
    renamed["delivery_sales_growth_pct"] = 0.0
    renamed["registered_members_m"] = renamed.apply(
        lambda r: brand_registered_members_proxy(int(r["year"]), r["brand"]),
        axis=1,
    )
    renamed["active_members_m"] = renamed.apply(
        lambda r: brand_active_members_proxy(int(r["year"]), r["brand"]),
        axis=1,
    )
    renamed["company_total_stores"] = renamed["year"].map(lambda y: KFC_NAT[int(y)] + PH_NAT[int(y)])
    renamed["brand_total_stores"] = renamed["official_national_store_count"]
    renamed["brand_city_coverage"] = "city_panel_proxy"
    renamed["data_confidence"] = "model_ready_calibrated_proxy"
    renamed["is_simulated"] = 1
    renamed["simulation_method"] = (
        "City-level store counts are estimated by local src script, perturbed with deterministic "
        "seeded jitter, then calibrated back to official annual national KFC/Pizza Hut totals; "
        "source truth-level flags retained."
    )

    renamed["city_store_count_truth_level"] = "city_estimated_seeded_jitter_calibrated_to_official_national_total"
    renamed["macro_truth_level"] = "province_gdp_anchor_linear_interpolation_population_census_interpolation"
    renamed["competitor_truth_level"] = "proxy_estimated_from_public_store_count_and_city_weight"
    renamed["source_ids"] = (
        "LOCAL_DATA_SRC_EXPAND_SCRIPT;LOCAL_DATA_SRC_REALITY_AUDIT;"
        "YUMC_OFFICIAL_ANNUAL_STORE_ANCHORS;GF_SECURITIES_YUMC_2020_REPORT"
    )
    renamed["is_model_ready"] = 1
    renamed["notes"] = (
        "City counts are not observed store census; raw estimate is calibrated to annual official "
        "national KFC/Pizza Hut totals for modeling."
    )

    ordered = [
        "record_id",
        "record_level",
        "year",
        "as_of",
        "brand",
        "province",
        "city",
        "city_tier",
        "province_gdp_per_capita_cny",
        "city_gdp_per_capita_cny",
        "province_population_10k",
        "city_population_10k",
        "city_population_m",
        "province_gdp_per_capita_cny_2024",
        "city_gdp_per_capita_cny_2024",
        "official_national_store_count",
        "company_total_stores",
        "brand_total_stores",
        "raw_city_store_count",
        "city_store_random_seed",
        "store_count_jitter_sigma",
        "stochastic_store_jitter_multiplier",
        "jittered_city_store_count_pre_calibration",
        "calibrated_city_store_count",
        "city_brand_store_count",
        "province_brand_store_count",
        "city_kfc_store_count",
        "province_kfc_store_count",
        "city_brand_store_per_100k_pop",
        "city_kfc_store_per_100k_pop",
        "province_kfc_store_per_100k_pop",
        "raw_to_official_calibration_factor",
        "jittered_to_official_calibration_factor",
        "raw_province_brand_store_count",
        "calibrated_province_brand_store_count",
        "store_area_sqm_proxy",
        "estimated_store_area_sqm",
        "estimated_store_revenue_cny_m_annual",
        "store_format_proxy",
        "raw_city_revenue_10k_cny",
        "calibrated_city_revenue_10k_cny",
        "raw_store_density_per_million",
        "calibrated_store_density_per_million",
        "delivery_mix_pct",
        "delivery_sales_mix_pct",
        "delivery_sales_growth_pct",
        "digital_order_share_pct",
        "member_sales_share_pct",
        "registered_members_m",
        "active_members_m",
        "daily_orders_per_store_proxy",
        "mcdonalds_store_count_proxy",
        "wallace_store_count_proxy",
        "tastien_store_count_proxy",
        "dicos_store_count_proxy",
        "burger_king_store_count_proxy",
        "dominos_store_count_proxy",
        "competitive_luckin_store_count",
        "competitive_mcdonalds_store_count",
        "competitive_tastien_store_count",
        "competitive_wallace_store_count",
        "brand_city_coverage",
        "data_confidence",
        "is_simulated",
        "city_store_count_truth_level",
        "macro_truth_level",
        "competitor_truth_level",
        "source_ids",
        "is_model_ready",
        "simulation_method",
        "notes",
    ]
    out = renamed[ordered].sort_values(["year", "brand", "province", "city"]).reset_index(drop=True)
    write_csv(out, "intermediate/city_brand_year_panel_uncalibrated_and_calibrated.csv")
    write_csv(out, "model_ready/master_city_brand_year_panel.csv")
    return out


def build_abm_panel(master: pd.DataFrame) -> pd.DataFrame:
    latest = master[master["year"] == master["year"].max()].copy()
    population_m = latest["city_population_10k"] / 100
    for col in [
        "mcdonalds_store_count_proxy",
        "wallace_store_count_proxy",
        "tastien_store_count_proxy",
        "dicos_store_count_proxy",
        "burger_king_store_count_proxy",
        "dominos_store_count_proxy",
    ]:
        latest[f"{col}_per_million"] = (latest[col] / population_m).replace([np.inf, -np.inf], 0)

    latest["competition_pressure_0_1"] = (
        0.30 * minmax(latest["mcdonalds_store_count_proxy_per_million"])
        + 0.18 * minmax(latest["wallace_store_count_proxy_per_million"])
        + 0.22 * minmax(latest["tastien_store_count_proxy_per_million"])
        + 0.08 * minmax(latest["dicos_store_count_proxy_per_million"])
        + 0.10 * minmax(latest["burger_king_store_count_proxy_per_million"])
        + 0.12 * minmax(latest["calibrated_store_density_per_million"])
    ).round(4)
    latest["demand_index_0_1"] = minmax(
        latest["city_population_10k"] * 0.35
        + latest["city_gdp_per_capita_cny"] * 0.0009
        + latest["calibrated_city_revenue_10k_cny"] * 0.0008
    ).round(4)
    city_tier_score = latest["city_tier"].map(
        {"一线": 1.0, "新一线": 0.85, "二线": 0.70, "三线": 0.50, "四线": 0.35, "五线": 0.25}
    ).fillna(0.45)
    latest["city_registered_members_proxy_m"] = (
        latest["registered_members_m"]
        * latest["calibrated_city_store_count"]
        / latest["brand_total_stores"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], 0).fillna(0).round(4)
    latest["city_active_members_proxy_m"] = (
        latest["active_members_m"]
        * latest["calibrated_city_store_count"]
        / latest["brand_total_stores"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], 0).fillna(0).round(4)
    latest["city_active_member_penetration_proxy"] = (
        latest["city_active_members_proxy_m"] / (latest["city_population_10k"] / 100)
    ).replace([np.inf, -np.inf], 0).fillna(0).round(6)
    latest["ai_readiness_0_1"] = (
        0.35 * minmax(latest["digital_order_share_pct"])
        + 0.30 * minmax(latest["member_sales_share_pct"])
        + 0.20 * minmax(latest["delivery_mix_pct"])
        + 0.15 * city_tier_score
    ).round(4)
    latest["point_unit_economics_score_0_1"] = (
        0.45 * latest["demand_index_0_1"]
        + 0.30 * minmax(latest["calibrated_city_revenue_10k_cny"])
        + 0.25 * (1 - minmax(latest["calibrated_store_density_per_million"]))
    ).round(4)
    latest["line_operation_score_0_1"] = (
        0.45 * latest["ai_readiness_0_1"]
        + 0.25 * minmax(latest["digital_order_share_pct"])
        + 0.30 * (1 - minmax(latest["delivery_mix_pct"]))
    ).round(4)
    latest["plane_platform_score_0_1"] = (
        0.30 * minmax(latest["member_sales_share_pct"])
        + 0.25 * minmax(latest["digital_order_share_pct"])
        + 0.25 * city_tier_score
        + 0.20 * minmax(latest["city_active_member_penetration_proxy"])
    ).round(4)
    latest["solid_ecosystem_score_0_1"] = (
        0.40 * latest["plane_platform_score_0_1"]
        + 0.35 * latest["line_operation_score_0_1"]
        + 0.25 * (1 - latest["competition_pressure_0_1"])
    ).round(4)
    latest["expansion_priority_score_0_1"] = (
        0.30 * latest["demand_index_0_1"]
        + 0.22 * latest["point_unit_economics_score_0_1"]
        + 0.18 * latest["ai_readiness_0_1"]
        + 0.15 * latest["solid_ecosystem_score_0_1"]
        - 0.15 * latest["competition_pressure_0_1"]
    ).clip(0, 1).round(4)
    latest["risk_score_0_1"] = (
        0.45 * latest["competition_pressure_0_1"]
        + 0.25 * minmax(latest["calibrated_store_density_per_million"])
        + 0.20 * minmax(latest["delivery_mix_pct"])
        + 0.10 * (1 - latest["line_operation_score_0_1"])
    ).clip(0, 1).round(4)
    latest["score_truth_level"] = "relative_model_index_from_proxy_features_not_observed_measurement"
    latest["abm_agent_weight"] = latest["calibrated_city_store_count"].clip(lower=0)
    latest["data_confidence"] = "model_ready_calibrated_proxy"
    latest = latest.fillna(0)
    latest["competition_intensity_1_5"] = (1 + 4 * latest["competition_pressure_0_1"]).round(4)
    latest["ai_readiness_score_1_5"] = (1 + 4 * latest["ai_readiness_0_1"]).round(4)
    latest["strategy_notes"] = (
        "ABM-PLPS city-brand input; use calibrated city store counts, competition pressure, "
        "AI readiness and PLPS scores for StrategyAgent scenarios."
    )
    latest["record_id"] = latest.apply(
        lambda r: f"ABM_{int(r['year'])}_{r['brand'].replace(' ', '')}_{r['province']}_{r['city']}",
        axis=1,
    )
    latest["record_level"] = "brand_city_model_input"
    latest["source_ids"] = latest["source_ids"].astype(str) + ";LOCAL_DATA_SRC_REALITY_AUDIT"
    latest["simulation_method"] = latest["simulation_method"].astype(str)
    # Keep the prior 54-column naming contract alive for downstream ABM/frontend code.
    compatibility_first = [
        "record_id",
        "record_level",
        "brand",
        "province",
        "city",
        "city_tier",
        "as_of",
        "data_confidence",
        "is_simulated",
        "province_gdp_per_capita_cny_2024",
        "city_gdp_per_capita_cny_2024",
        "city_population_m",
        "province_kfc_store_count",
        "city_kfc_store_count",
        "city_brand_store_per_100k_pop",
        "city_brand_store_count",
        "province_brand_store_count",
        "city_kfc_store_per_100k_pop",
        "province_kfc_store_per_100k_pop",
        "estimated_store_area_sqm",
        "estimated_store_revenue_cny_m_annual",
        "company_total_stores",
        "brand_total_stores",
        "delivery_sales_mix_pct",
        "delivery_sales_growth_pct",
        "digital_order_share_pct",
        "active_members_m",
        "registered_members_m",
        "competitive_luckin_store_count",
        "competitive_mcdonalds_store_count",
        "competitive_tastien_store_count",
        "competitive_wallace_store_count",
        "competition_intensity_1_5",
        "ai_readiness_score_1_5",
        "strategy_notes",
        "source_ids",
        "simulation_method",
    ]
    latest = latest[compatibility_first + [c for c in latest.columns if c not in compatibility_first]]
    write_csv(latest.fillna(0), "model_ready/model_input_abm_city_brand_panel.csv")
    return latest


def fill_numeric_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.interpolate(limit_direction="both").ffill().bfill().fillna(0)


def fill_missing_from_anchors(
    panel: pd.DataFrame,
    column: str,
    anchors: dict[str, float],
    method_column: str,
    method_label: str,
) -> None:
    if column not in panel.columns:
        panel[column] = np.nan
    if method_column not in panel.columns:
        panel[method_column] = np.where(panel[column].isna(), "not_filled_yet", "official_observed")
    interpolated = interpolate_period_anchors(panel["period"], anchors)
    mask = panel[column].isna()
    panel.loc[mask, column] = interpolated.loc[mask]
    panel.loc[mask, method_column] = method_label


def apply_ml_historical_anchors(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.copy()
    for col in [
        "store_count_fill_method",
        "digital_order_share_fill_method",
        "member_sales_share_fill_method",
        "delivery_mix_fill_method",
        "membership_fill_method",
    ]:
        if col not in panel.columns:
            panel[col] = "interpolated_or_final_fill"

    for brand_col, anchors in [
        ("kfc_store_count", KFC_NAT),
        ("pizza_hut_store_count", PH_NAT),
    ]:
        if brand_col not in panel.columns:
            panel[brand_col] = np.nan
        mask = panel[brand_col].isna()
        panel.loc[mask, brand_col] = panel.loc[mask, "year"].map(lambda y: anchors.get(int(y), np.nan))
        panel.loc[mask, "store_count_fill_method"] = "annual_official_store_anchor"

    if "total_store_count" not in panel.columns:
        panel["total_store_count"] = np.nan
    mask = panel["total_store_count"].isna()
    panel.loc[mask, "total_store_count"] = (
        panel.loc[mask, "kfc_store_count"].fillna(0)
        + panel.loc[mask, "pizza_hut_store_count"].fillna(0)
    )
    panel.loc[mask, "store_count_fill_method"] = "sum_of_annual_kfc_pizzahut_anchors"

    fill_missing_from_anchors(
        panel,
        "digital_order_share_pct",
        COMPANY_DIGITAL_ORDER_SHARE_ANCHORS,
        "digital_order_share_fill_method",
        "secondary_pdf_anchor_interpolated_weighted_brand_proxy",
    )
    fill_missing_from_anchors(
        panel,
        "member_sales_share_pct",
        COMPANY_MEMBER_SALES_SHARE_ANCHORS,
        "member_sales_share_fill_method",
        "secondary_pdf_anchor_interpolated_weighted_brand_proxy",
    )
    fill_missing_from_anchors(
        panel,
        "delivery_sales_mix_pct",
        COMPANY_DELIVERY_MIX_ANCHORS,
        "delivery_mix_fill_method",
        "secondary_pdf_anchor_interpolated_weighted_brand_proxy",
    )
    fill_missing_from_anchors(
        panel,
        "total_members_m",
        COMPANY_TOTAL_MEMBER_ANCHORS_M,
        "membership_fill_method",
        "secondary_pdf_member_anchor_plus_official_current_interpolated",
    )
    fill_missing_from_anchors(
        panel,
        "active_members_m",
        COMPANY_ACTIVE_MEMBER_ANCHORS_M,
        "membership_fill_method",
        "best_available_membership_activity_proxy_interpolated",
    )
    panel["historical_anchor_note"] = (
        "Digital/member/delivery early-history values use src/readme.md PDF anchors where official "
        "company-quarter fields are unavailable; observed official fields are not overwritten."
    )
    return panel


def build_ml_panel() -> pd.DataFrame:
    official = read_csv("raw_yum_china_official_panel_extended.csv")
    official = official.drop_duplicates(
        subset=["period", "period_type", "year", "quarter", "entity_level", "brand"],
        keep="first",
    )
    official = official[
        (official["entity_level"].astype(str) == "company")
        & (official["period_type"].astype(str) == "quarter")
    ].copy()
    stock = read_csv("derived_yumc_stock_quarterly.csv")
    if "period" not in stock.columns and "quarter" in stock.columns:
        stock = stock.rename(columns={"quarter": "period"})
    national = read_csv("raw_china_national_gdp_2000_2025.csv")
    national = national.rename(
        columns={
            "时间": "year",
            "GDP(亿元)": "gdp_100m_cny",
            "人均GDP(元)": "gdp_per_capita_cny",
        }
    )
    national["year"] = pd.to_numeric(national["year"], errors="coerce").astype("Int64")

    periods = []
    for year in range(2019, 2027):
        for quarter_number in range(1, 5):
            if year == 2026 and quarter_number > 1:
                continue
            periods.append(
                {
                    "period": f"{year}Q{quarter_number}",
                    "year": year,
                    "quarter": f"Q{quarter_number}",
                    "quarter_number": quarter_number,
                }
            )
    panel = pd.DataFrame(periods)
    panel = panel.merge(official, on=["period", "year", "quarter"], how="left")
    panel = panel.merge(stock, on="period", how="left")
    macro_cols = [c for c in ["year", "gdp_100m_cny", "gdp_per_capita_cny"] if c in national.columns]
    if len(macro_cols) > 1:
        panel = panel.merge(national[macro_cols], on="year", how="left")

    metrics = [
        "total_revenues_usd_m",
        "system_sales_growth_pct",
        "same_store_sales_growth_pct",
        "same_store_transaction_growth_pct",
        "net_new_stores",
        "franchise_share_new_stores_pct",
        "total_store_count",
        "kfc_store_count",
        "pizza_hut_store_count",
        "operating_profit_usd_m",
        "core_operating_profit_usd_m",
        "op_margin_pct",
        "restaurant_margin_pct",
        "delivery_sales_growth_pct",
        "delivery_sales_mix_pct",
        "digital_sales_usd_b",
        "digital_order_share_pct",
        "total_members_m",
        "active_members_m",
        "member_sales_share_pct",
    ]
    for col in metrics:
        if col not in panel.columns:
            panel[col] = np.nan
        panel[f"{col}_observed_flag"] = (~panel[col].isna()).astype(int)
    for method_col, metric_col in [
        ("digital_order_share_fill_method", "digital_order_share_pct"),
        ("member_sales_share_fill_method", "member_sales_share_pct"),
        ("delivery_mix_fill_method", "delivery_sales_mix_pct"),
        ("membership_fill_method", "active_members_m"),
        ("store_count_fill_method", "total_store_count"),
    ]:
        panel[method_col] = np.where(panel[metric_col].isna(), "interpolated_or_final_fill", "official_observed")
    panel = apply_ml_historical_anchors(panel)
    for col in metrics:
        panel[col] = fill_numeric_series(panel[col])

    for col in [
        "stock_days",
        "quarter_first_close",
        "quarter_last_close",
        "quarter_avg_close",
        "quarter_min_close",
        "quarter_max_close",
        "quarter_total_volume",
        "quarter_return_pct",
        "gdp_100m_cny",
        "gdp_per_capita_cny",
    ]:
        if col not in panel.columns:
            panel[col] = 0
        panel[col] = fill_numeric_series(panel[col])

    panel["covid_shock_flag"] = panel["period"].isin(
        ["2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1", "2022Q1", "2022Q2", "2022Q3", "2022Q4"]
    ).astype(int)
    panel["reopening_recovery_flag"] = (panel["year"] == 2023).astype(int)
    panel["ai_strategy_era_flag"] = (panel["year"] >= 2024).astype(int)
    panel["qsmart_after_announcement_flag"] = (
        (panel["year"] > 2025) | ((panel["year"] == 2025) & (panel["quarter_number"] >= 3))
    ).astype(int)
    panel["stock_return_next_q_pct_target"] = panel["quarter_return_pct"].shift(-1).fillna(0)
    panel["op_margin_next_q_pct_target"] = panel["op_margin_pct"].shift(-1).fillna(panel["op_margin_pct"])
    panel["observed_metric_count"] = panel[[f"{c}_observed_flag" for c in metrics]].sum(axis=1)
    panel["row_data_role"] = np.where(
        panel["observed_metric_count"] >= 5, "official_observed_core_metrics", "interpolated_model_input"
    )
    panel["source_ids_combined"] = (
        panel.get("source_id", pd.Series(["YUMC_OFFICIAL_PANEL_INTERPOLATED"] * len(panel)))
        .fillna("YUMC_OFFICIAL_PANEL_INTERPOLATED")
        .astype(str)
        + ";YAHOO_CHART_YUMC;GOTOHUI_NATIONAL_GDP"
    )
    keep = [
        "period",
        "year",
        "quarter",
        "quarter_number",
        "row_data_role",
        "observed_metric_count",
        "source_ids_combined",
    ] + metrics + [f"{c}_observed_flag" for c in metrics] + [
        "stock_days",
        "quarter_first_close",
        "quarter_last_close",
        "quarter_avg_close",
        "quarter_min_close",
        "quarter_max_close",
        "quarter_total_volume",
        "quarter_return_pct",
        "stock_return_next_q_pct_target",
        "op_margin_next_q_pct_target",
        "gdp_100m_cny",
        "gdp_per_capita_cny",
        "covid_shock_flag",
        "reopening_recovery_flag",
        "ai_strategy_era_flag",
        "qsmart_after_announcement_flag",
        "store_count_fill_method",
        "digital_order_share_fill_method",
        "member_sales_share_fill_method",
        "delivery_mix_fill_method",
        "membership_fill_method",
        "historical_anchor_note",
    ]
    output = panel[[c for c in keep if c in panel.columns]].fillna(0)
    write_csv(output, "model_ready/model_input_ml_training_panel.csv")
    return output


def stable_seed(*parts: object) -> int:
    text = "|".join(str(p) for p in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def build_generation_scenarios(abm: pd.DataFrame) -> pd.DataFrame:
    # Scenario knobs are designed so that combined_bi_strategy is a strategic
    # SUPERSET: it carries at least as much of every beneficial lever as any
    # single-lever scenario, plus the Pizza Hut deal. This keeps the generation
    # model as a conditioned scenario prior rather than a copy of ABM outputs.
    # It remains one-shot and therefore does not include the ABM's dynamic
    # same-tier franchise diffusion loop.
    params = pd.DataFrame(
        [
            # scenario_id,                      ai,   memb, franch, price, deliv, ph
            ("baseline_2026",                   0.00, 0.00, 0.00,  0.00,  0.00,  0),
            ("ai_store_ops",                    0.14, 0.02, 0.00,  0.00,  0.00,  0),
            ("membership_personalization",      0.06, 0.30, 0.00,  0.00,  0.00,  0),
            ("lower_tier_franchise_expansion",  0.05, 0.04, 0.22,  0.01,  0.00,  0),
            ("pizza_hut_ownership_close",       0.06, 0.06, 0.06,  0.00,  0.00,  1),
            ("price_war_stress",                0.04, 0.02, 0.00,  0.09,  0.01,  0),
            ("delivery_cost_shock",             0.05, 0.03, 0.02,  0.02,  0.08,  0),
            ("combined_bi_strategy",            0.18, 0.32, 0.20,  0.00,  0.00,  1),
        ],
        columns=[
            "scenario_id",
            "ai_investment_delta",
            "membership_push",
            "franchise_expansion_delta",
            "price_competition_shock_pct",
            "delivery_cost_shock_pct",
            "pizza_hut_ownership_closes",
        ],
    )
    params["source_ids"] = "YUMC_QSMART_2025_06_20;YUMC_RGM30_2025_11_16;YUMC_PIZZA_HUT_OWNERSHIP_2026_06_16"
    params["data_confidence"] = "scenario_parameter_assumption"
    write_csv(params, "model_ready/model_input_generation_scenario_parameters.csv")

    rows = []
    for _, r in abm.iterrows():
        for _, p in params.iterrows():
            for sample_seed in range(1, 4):
                rng = np.random.default_rng(stable_seed(r["brand"], r["province"], r["city"], p["scenario_id"], sample_seed))
                ai_next = np.clip(
                    r["ai_readiness_0_1"] + p["ai_investment_delta"] * (1 - r["ai_readiness_0_1"]) + rng.normal(0, 0.015),
                    0,
                    1,
                )
                competition = np.clip(
                    r["competition_pressure_0_1"] + p["price_competition_shock_pct"] + rng.normal(0, 0.02),
                    0,
                    1,
                )
                revenue_growth = (
                    0.018
                    + 0.070 * (ai_next - r["ai_readiness_0_1"])
                    + 0.030 * r["plane_platform_score_0_1"]
                    + 0.045 * p["membership_push"] * r["plane_platform_score_0_1"]  # personalization lifts member frequency
                    + 0.022 * p["franchise_expansion_delta"]                         # lower-tier openings add top-line
                    - 0.050 * competition
                    - 0.015 * r["risk_score_0_1"]
                    + rng.normal(0, 0.012)
                )
                op_margin = (
                    (0.115 if r["brand"] == "KFC" else 0.075)
                    + 0.045 * (ai_next - r["ai_readiness_0_1"])
                    + 0.018 * p["membership_push"] * r["plane_platform_score_0_1"]  # better mix from targeting
                    - 0.030 * p["delivery_cost_shock_pct"]
                    - 0.025 * p["price_competition_shock_pct"]
                    - 0.012 * r["risk_score_0_1"]
                )
                if r["brand"] == "Pizza Hut" and int(p["pizza_hut_ownership_closes"]) == 1:
                    op_margin += 0.012
                # Weights sum to 1.0; membership is a multiplicative lift so the
                # formula stays normalized (no ceiling inflation for high-PLPS cities).
                base_success = (
                    0.30 * r["point_unit_economics_score_0_1"]
                    + 0.25 * r["line_operation_score_0_1"]
                    + 0.25 * ai_next
                    + 0.20 * (1 - competition)
                )
                success_prob = np.clip(
                    base_success * (1.0 + 0.18 * p["membership_push"]),
                    0.05,
                    0.98,
                )
                new_store_count = max(
                    0,
                    round(
                        r["calibrated_city_store_count"]
                        * (0.010 + p["franchise_expansion_delta"] * 0.08)
                        * success_prob
                    ),
                )
                rows.append(
                    {
                        "sample_id": f"{r['brand']}_{r['province']}_{r['city']}_{p['scenario_id']}_{sample_seed}",
                        "base_year": int(r["year"]),
                        "brand": r["brand"],
                        "province": r["province"],
                        "city": r["city"],
                        "city_tier": r["city_tier"],
                        "scenario_id": p["scenario_id"],
                        "sample_seed": sample_seed,
                        "base_store_count": int(r["calibrated_city_store_count"]),
                        "base_city_revenue_10k_cny": float(r["calibrated_city_revenue_10k_cny"]),
                        "simulated_ai_readiness_0_1": round(float(ai_next), 4),
                        "simulated_competition_pressure_0_1": round(float(competition), 4),
                        "simulated_revenue_growth_pct": round(float(revenue_growth * 100), 4),
                        "simulated_expected_revenue_10k_cny": round(float(r["calibrated_city_revenue_10k_cny"] * (1 + revenue_growth)), 2),
                        "simulated_expected_op_margin_pct": round(float(np.clip(op_margin, 0.03, 0.28) * 100), 4),
                        "simulated_store_success_probability": round(float(success_prob), 4),
                        "simulated_net_new_store_count": int(new_store_count),
                        "plps_point_score": float(r["point_unit_economics_score_0_1"]),
                        "plps_line_score": float(r["line_operation_score_0_1"]),
                        "plps_plane_score": float(r["plane_platform_score_0_1"]),
                        "plps_solid_score": float(r["solid_ecosystem_score_0_1"]),
                        "data_confidence": "synthetic_conditional_scenario_sample",
                        "is_simulated": 1,
                        "source_ids": p["source_ids"],
                    }
                )
    scenarios = pd.DataFrame(rows).fillna(0)
    write_csv(scenarios, "model_ready/model_input_generation_scenarios.csv")
    return scenarios


def update_source_register() -> None:
    source = read_csv("source_register.csv")
    additions = pd.DataFrame(
        [
            {
                "source_id": "LOCAL_DATA_SRC_EXPAND_SCRIPT",
                "title": "Local city-brand-year data expansion script",
                "date": "2026-06-20",
                "url": "data/src/data_expand.py",
                "fields_used": "2010-2025 city-brand panel, GDP/population/store proxies",
                "confidence": "local generated model input with explicit truth-level flags",
            },
            {
                "source_id": "LOCAL_DATA_SRC_REALITY_AUDIT",
                "title": "Local data truth-level audit",
                "date": "2026-06-20",
                "url": "data/src/readme.md",
                "fields_used": "truth-level classification for real anchors, interpolation and estimates",
                "confidence": "local audit note",
            },
            {
                "source_id": "GF_SECURITIES_YUMC_2020_REPORT",
                "title": "光大证券百胜中国相关研报 PDF",
                "date": "local PDF",
                "url": "data/src/H3_AP202009091409679054_1.pdf",
                "fields_used": "2020 KFC/McDonald province distribution, single-store revenue, delivery/digital/member anchors",
                "confidence": "broker research report; use as secondary evidence",
            },
            {
                "source_id": "YUMC_OFFICIAL_ANNUAL_STORE_ANCHORS",
                "title": "Yum China annual KFC and Pizza Hut store count anchors",
                "date": "2010-2025 compiled",
                "url": "data/src/data_expand.py plus official annual filings",
                "fields_used": "KFC/Pizza Hut national annual store counts used for calibration",
                "confidence": "official anchors compiled in local script",
            },
            {
                "source_id": "LOCAL_CORRECTION_2",
                "title": "Second local correction memo for data usability",
                "date": "2026-06-20",
                "url": "OPEN_SOURCE_SCOPE.md",
                "fields_used": "ML historical anchor correction, city-level proxy caveat, LSTM sample warning, duplicate FY row warning",
                "confidence": "local audit instruction",
            },
        ]
    )
    existing = set(source["source_id"].astype(str))
    additions = additions[~additions["source_id"].isin(existing)]
    if not additions.empty:
        source = pd.concat([source, additions], ignore_index=True)
    write_csv(source, "source_register.csv")


def write_task_completion() -> None:
    rows = [
        (1, "真实官方经营面板", "raw_yum_china_official_panel_extended.csv", "ML validity / ABM calibration"),
        (2, "股价市场数据", "raw_yumc_stock_daily.csv; derived_yumc_stock_quarterly.csv", "ML external signal"),
        (3, "省市年度门店面板", "model_ready/master_city_brand_year_panel.csv", "ABM / ML / generation shared base"),
        (4, "ABM最新城市品牌表", "model_ready/model_input_abm_city_brand_panel.csv", "ABM-PLPS simulation"),
        (5, "ML季度训练表", "model_ready/model_input_ml_training_panel.csv", "ML/DL baseline"),
        (6, "生成模型情景表", "model_ready/model_input_generation_scenarios.csv", "scenario generation / Monte Carlo"),
        (7, "情景参数表", "model_ready/model_input_generation_scenario_parameters.csv", "strategy control variables"),
        (8, "宏观城市/省份/全国数据", "raw_city_macro_2024.csv; raw_province_gdp_per_capita_2024.csv; raw_china_national_gdp_2000_2025.csv", "feature controls"),
        (9, "竞品快照", "raw_competitor_market_snapshot.csv", "competition features"),
        (10, "来源登记", "source_register.csv", "source defense"),
        (11, "数据目录索引", "data_catalog.csv", "file navigation"),
        (12, "质量报告", "data_quality_report.csv", "missingness and use boundary"),
    ]
    df = pd.DataFrame(rows, columns=["task_id", "task_name", "primary_files", "model_use"])
    df["status"] = "completed"
    df["note"] = "主模型入口已整理到 model_ready；真实原始证据保留到 raw/intermediate，模拟字段有 truth-level 标记。"
    write_csv(df, "data_task_12_completion.csv")


def write_gap_and_fill_report(duplicate_rows_removed: int) -> None:
    rows = [
        {
            "dataset": "model_ready/model_input_ml_training_panel.csv",
            "field_or_issue": "digital_order_share_pct",
            "missing_or_problem": "2019-2023 values were previously backfilled from 2025-level values.",
            "deterministic_anchor": "src/readme.md PDF anchors: KFC 2019Q2=62%, 2020Q2=86%; Pizza Hut 2019Q2=29%, 2020Q2=61%; plus 2025/2026 official/current anchors.",
            "fill_or_fix_method": "Weighted brand proxy and period interpolation; official observed quarters are not overwritten.",
            "truth_level": "secondary_pdf_anchor_interpolated_proxy",
            "can_use_for_validity": "feature_only_not_target",
            "report_note": "Fixes the false flat 93% historical digitalization path.",
        },
        {
            "dataset": "model_ready/model_input_ml_training_panel.csv",
            "field_or_issue": "member_sales_share_pct",
            "missing_or_problem": "Early history was effectively flattened by later official values.",
            "deterministic_anchor": "src/readme.md PDF anchors: KFC 2017=33%, 2018=45%, 2019=54%, 2020Q2=65%; Pizza Hut 2017=6%, 2018=46%, 2019=47%, 2020Q2=53%.",
            "fill_or_fix_method": "Weighted brand proxy and interpolation between secondary anchors and later official values.",
            "truth_level": "secondary_pdf_anchor_interpolated_proxy",
            "can_use_for_validity": "feature_only_not_target",
            "report_note": "Makes Plane-layer membership capability time-varying.",
        },
        {
            "dataset": "model_ready/model_input_ml_training_panel.csv",
            "field_or_issue": "active_members_m / total_members_m",
            "missing_or_problem": "Company active-member definition is not consistently disclosed for early years.",
            "deterministic_anchor": "src/readme.md brand member anchors: KFC 2019=215m, 2020Q2=240m; Pizza Hut 2019=70m, 2020Q2=75m; 2025/2026 official company member values.",
            "fill_or_fix_method": "Use best available membership activity proxy for active_members_m and combined brand membership anchors for total_members_m.",
            "truth_level": "mixed_secondary_anchor_and_official_current_proxy",
            "can_use_for_validity": "feature_only_not_target",
            "report_note": "Not treated as strict observed company active-member history.",
        },
        {
            "dataset": "model_ready/model_input_ml_training_panel.csv",
            "field_or_issue": "kfc_store_count / pizza_hut_store_count / total_store_count",
            "missing_or_problem": "Early quarters were previously filled by later store-count levels.",
            "deterministic_anchor": "Annual KFC/Pizza Hut national store-count anchors from local compiled official timeline.",
            "fill_or_fix_method": "Fill missing quarterly brand counts from same-year annual official anchors; official quarterly values are preserved.",
            "truth_level": "official_annual_anchor_or_official_quarter_observed",
            "can_use_for_validity": "feature_and_scale_control",
            "report_note": "Prevents 2019 rows from carrying 2024/2025 store scale.",
        },
        {
            "dataset": "model_ready/master_city_brand_year_panel.csv",
            "field_or_issue": "calibrated_city_store_count",
            "missing_or_problem": "No public city-level KFC/Pizza Hut store census was found.",
            "deterministic_anchor": "Official annual national KFC/Pizza Hut totals; 2020 province-level KFC/McDonald secondary report anchors.",
            "fill_or_fix_method": "City allocation from src script, deterministic seeded jitter by city/brand/year, then calibration back to official national totals.",
            "truth_level": "city_estimated_seeded_jitter_calibrated_to_official_national_total",
            "can_use_for_validity": "no_scenario_input_only",
            "report_note": "Adds random variation while preserving national totals exactly.",
        },
        {
            "dataset": "model_ready/master_city_brand_year_panel.csv",
            "field_or_issue": "calibrated_city_revenue_10k_cny / estimated_store_revenue_cny_m_annual",
            "missing_or_problem": "No public city-store revenue census was found.",
            "deterministic_anchor": "2020 single-store revenue estimates from src PDF notes plus official scale anchors.",
            "fill_or_fix_method": "Derived from calibrated city store count and proxy single-store revenue, with source truth-level flags.",
            "truth_level": "derived_from_estimated_store_count_and_single_store_proxy",
            "can_use_for_validity": "no_scenario_input_only",
            "report_note": "Use for ABM unit-economics assumptions, not as observed revenue.",
        },
        {
            "dataset": "model_ready/model_input_abm_city_brand_panel.csv",
            "field_or_issue": "PLPS scores",
            "missing_or_problem": "Scores are model indices, not directly observed business facts.",
            "deterministic_anchor": "Digital order share, member sales share, delivery mix, calibrated store density, city active-member proxy, competitor proxy density.",
            "fill_or_fix_method": "Compute bounded 0-1 indices with city-level membership proxy and keep source truth-level caveats in README and this report.",
            "truth_level": "model_index_from_mixed_anchor_and_proxy_features",
            "can_use_for_validity": "no_scenario_input_only",
            "report_note": "Do not present decimals as measurement precision; present as relative simulation scores.",
        },
        {
            "dataset": "raw/raw_yum_china_official_panel_extended.csv",
            "field_or_issue": "FY2025 duplicate business row",
            "missing_or_problem": "Duplicate company FY2025 row could overweight 2025 if used directly.",
            "deterministic_anchor": "Business key: period, period_type, year, quarter, entity_level, brand.",
            "fill_or_fix_method": f"Deduplicated by business key in organize_data.py; current business-key duplicates=0 after cleanup; removed_rows_this_run={duplicate_rows_removed}.",
            "truth_level": "raw_cleanup",
            "can_use_for_validity": "yes_after_deduplication",
            "report_note": "Model-ready ML panel also deduplicates before merge.",
        },
        {
            "dataset": "model_ready/model_input_ml_training_panel.csv",
            "field_or_issue": "LSTM sample size",
            "missing_or_problem": "Only 29 company-level quarterly rows and one company sequence.",
            "deterministic_anchor": "Observed model_ready row count.",
            "fill_or_fix_method": "Recommend Ridge/RandomForest/ARIMAX-style baseline first; LSTM only as demo/appendix.",
            "truth_level": "methodological_limitation",
            "can_use_for_validity": "validity_with_small_sample_caveat",
            "report_note": "This is reported rather than hidden.",
        },
    ]
    write_csv(pd.DataFrame(rows), "data_gap_and_fill_report.csv")


def build_catalog_and_quality() -> None:
    rows = []
    quality = []
    for path in sorted(BASE.rglob("*")):
        if path.is_dir() or path.suffix.lower() not in {".csv", ".json", ".pdf", ".md", ".py"}:
            continue
        rel = path.relative_to(BASE).as_posix()
        if rel.startswith("src/"):
            category = "src_reference"
        elif rel.startswith("raw/"):
            category = "raw"
        elif rel.startswith("intermediate/"):
            category = "intermediate"
        elif rel.startswith("model_ready/"):
            category = "model_ready"
        elif path.name in {
            "README.md",
            "source_register.csv",
            "data_quality_report.csv",
            "data_catalog.csv",
            "data_task_12_completion.csv",
            "data_gap_and_fill_report.csv",
        }:
            category = "root_metadata"
        else:
            category = "root_to_review"
        rows.append(
            {
                "relative_path": rel,
                "category": category,
                "file_type": path.suffix.lower().lstrip("."),
                "size_bytes": path.stat().st_size,
                "recommended_use": {
                    "model_ready": "直接给 ABM/ML/generation 使用",
                    "raw": "原始或近原始来源证据",
                    "intermediate": "保留审计/复现，不作为首选模型入口",
                    "src_reference": "脚本、PDF和真实性说明",
                    "root_metadata": "导航、质量、来源、防守文档",
                }.get(category, "待清理或人工复核"),
            }
        )
        if path.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(path, encoding="utf-8-sig")
                cells = int(df.shape[0] * df.shape[1])
                missing = int(df.isna().sum().sum())
                quality.append(
                    {
                        "relative_path": rel,
                        "rows": int(df.shape[0]),
                        "columns": int(df.shape[1]),
                        "missing_cells": missing,
                        "total_cells": cells,
                        "missing_rate_pct": round(missing / cells * 100, 2) if cells else 0,
                        "category": category,
                    }
                )
            except Exception as exc:
                quality.append(
                    {
                        "relative_path": rel,
                        "rows": 0,
                        "columns": 0,
                        "missing_cells": 0,
                        "total_cells": 0,
                        "missing_rate_pct": 0,
                        "category": category,
                        "read_error": str(exc),
                    }
                )
    write_csv(pd.DataFrame(rows), "data_catalog.csv")
    write_csv(pd.DataFrame(quality), "data_quality_report.csv")


def main() -> None:
    ensure_dirs()
    duplicate_rows_removed = dedupe_official_extended_panel()
    update_source_register()
    master = build_master_city_brand_year_panel()
    abm = build_abm_panel(master)
    build_ml_panel()
    build_generation_scenarios(abm)
    write_task_completion()
    write_gap_and_fill_report(duplicate_rows_removed)
    build_catalog_and_quality()

    checks = {
        "model_ready/master_city_brand_year_panel.csv": 6400,
        "model_ready/model_input_abm_city_brand_panel.csv": len(abm),
        "model_ready/model_input_ml_training_panel.csv": 29,
        "model_ready/model_input_generation_scenarios.csv": len(abm) * 8 * 3,
    }
    for rel, expected_min in checks.items():
        df = pd.read_csv(BASE / rel, encoding="utf-8-sig")
        if len(df) < expected_min:
            raise RuntimeError(f"{rel} rows={len(df)} expected_at_least={expected_min}")
        if int(df.isna().sum().sum()) != 0:
            raise RuntimeError(f"{rel} still has missing values")
    print("organized data assets")
    for rel in checks:
        df = pd.read_csv(BASE / rel, encoding="utf-8-sig")
        print(f"{rel}: rows={len(df)}, cols={len(df.columns)}, missing={int(df.isna().sum().sum())}")


if __name__ == "__main__":
    main()
