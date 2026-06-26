from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1] / "data"
USD_CNY = 7.2


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(BASE / name, encoding="utf-8-sig")


def write_csv(df: pd.DataFrame, name: str) -> Path:
    path = BASE / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def clean_num(value, default=np.nan) -> float:
    if pd.isna(value):
        return default
    if isinstance(value, str):
        value = value.replace(",", "").replace("%", "").strip()
        if value in {"", "nan", "None"}:
            return default
    try:
        return float(value)
    except Exception:
        return default


def clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def minmax(series: pd.Series) -> pd.Series:
    s = pd.Series(series).astype(float)
    mn, mx = s.min(), s.max()
    if mx == mn:
        return pd.Series([0.5] * len(s), index=s.index)
    return (s - mn) / (mx - mn)


def update_source_register() -> None:
    source = read_csv("source_register.csv")
    existing = set(source["source_id"].astype(str))
    new_sources = [
        {
            "source_id": "YAHOO_CHART_YUMC",
            "title": "Yahoo Finance chart API for YUMC daily prices",
            "date": "2016-11-01 to 2026-06-19 downloaded",
            "url": "https://query1.finance.yahoo.com/v8/finance/chart/YUMC",
            "fields_used": "daily OHLCV; quarterly and yearly stock return aggregation",
            "confidence": "market data API",
        },
        {
            "source_id": "GOTOHUI_CITY_GDP_2024",
            "title": "2024 Chinese city GDP ranking",
            "date": "2025/2026 crawled",
            "url": "https://gdp.gotohui.com/topic-4621",
            "fields_used": "top city GDP 2024 and nominal/real growth",
            "confidence": "secondary statistical aggregation",
        },
        {
            "source_id": "GOTOHUI_CITY_GDP_PC_2024",
            "title": "2024 Chinese city GDP per capita ranking",
            "date": "2025/2026 crawled",
            "url": "https://gdp.gotohui.com/topic-4660",
            "fields_used": "city GDP per capita where available",
            "confidence": "secondary statistical aggregation",
        },
        {
            "source_id": "GOTOHUI_NATIONAL_GDP",
            "title": "China national GDP time series",
            "date": "2000-2025 table crawled",
            "url": "https://gdp.gotohui.com/",
            "fields_used": "national GDP, per-capita GDP and sector GDP series",
            "confidence": "secondary statistical aggregation",
        },
        {
            "source_id": "KFC_2025_BRAND_REPORT_ZMCE_FXBAOGAO",
            "title": "肯德基2025品牌年终报告 - 窄门餐眼 / 发现报告 mirror",
            "date": "2025 report, crawled 2026-06-20",
            "url": "https://www.fxbaogao.com/detail/5300954",
            "fields_used": "KFC store count, city-tier distribution, province examples, openings/closures, site type, 500m competitor-neighbor counts",
            "confidence": "secondary industry report; use as modeling proxy only",
        },
        {
            "source_id": "LOCAL_MIDTERM_STRATEGY_BRIDGE",
            "title": "Local mid-term strategy scripts and claim register",
            "date": "local audited class artifact",
            "url": "mid_term/jimmy and mid_term/group_files materials",
            "fields_used": "PLPS logic, Five Forces competition framing, Q&A caveats, strategic KSF mapping",
            "confidence": "local audited class artifact",
        },
    ]
    add = [row for row in new_sources if row["source_id"] not in existing]
    if add:
        source = pd.concat([source, pd.DataFrame(add)], ignore_index=True)
    write_csv(source, "source_register.csv")


def build_city_macro_enriched() -> pd.DataFrame:
    city = read_csv("raw_city_macro_2024.csv")
    city["city_cn"] = city["city_cn"].astype(str).str.strip()
    city["province_cn"] = city["province_cn"].astype(str).str.strip()

    province_fix = {"鄂尔多斯": "内蒙古", "宜昌": "湖北", "惠州": "广东"}
    city["province_cn"] = city.apply(
        lambda row: province_fix.get(row["city_cn"], row["province_cn"]), axis=1
    )

    coord_fix = {
        "绍兴": (30.0303, 120.5802),
        "潍坊": (36.7069, 119.1618),
        "扬州": (32.3942, 119.4127),
        "盐城": (33.3495, 120.1616),
        "嘉兴": (30.7461, 120.7555),
        "榆林": (38.2852, 109.7346),
        "泰州": (32.4558, 119.9231),
        "金华": (29.0790, 119.6474),
        "台州": (28.6564, 121.4208),
        "临沂": (35.1047, 118.3564),
        "鄂尔多斯": (39.6083, 109.7813),
        "宜昌": (30.6919, 111.2865),
        "惠州": (23.1115, 114.4152),
        "襄阳": (32.0090, 112.1224),
        "常州": (31.8107, 119.9741),
        "南通": (31.9802, 120.8943),
        "泉州": (24.8741, 118.6757),
        "唐山": (39.6305, 118.1802),
        "徐州": (34.2044, 117.2858),
        "温州": (27.9949, 120.6994),
        "大连": (38.9140, 121.6147),
        "济南": (36.6512, 117.1201),
        "福州": (26.0745, 119.2965),
        "合肥": (31.8206, 117.2272),
        "佛山": (23.0218, 113.1219),
        "东莞": (23.0207, 113.7518),
        "宁波": (29.8683, 121.5440),
        "青岛": (36.0671, 120.3826),
    }
    for idx, row in city.iterrows():
        city_name = row["city_cn"]
        if (pd.isna(row.get("lat")) or pd.isna(row.get("lon"))) and city_name in coord_fix:
            city.loc[idx, "lat"] = coord_fix[city_name][0]
            city.loc[idx, "lon"] = coord_fix[city_name][1]

    province = read_csv("raw_province_gdp_per_capita_2024.csv")
    province["province_gdp_per_capita_2024_cny_num"] = province[
        "province_gdp_per_capita_2024_cny"
    ].apply(clean_num)
    province_map = dict(
        zip(
            province["province_cn"].astype(str).str.strip(),
            province["province_gdp_per_capita_2024_cny_num"],
        )
    )
    national_pc = clean_num(
        province.loc[
            province["province_cn"].astype(str).str.contains("中国大陆", na=False),
            "province_gdp_per_capita_2024_cny",
        ].iloc[0],
        95749,
    )
    tier_pc_mult = {"一线": 1.10, "新一线": 1.04, "二线": 0.98, "三线": 0.90, "三线及以下": 0.84}

    def final_pc(row: pd.Series) -> tuple[float, str]:
        exact = clean_num(row.get("gdp_per_capita_2024_cny"))
        if not math.isnan(exact):
            return exact, "city_exact_from_gotohui"
        province_pc = province_map.get(str(row.get("province_cn")).strip(), national_pc)
        return (
            round(province_pc * tier_pc_mult.get(row.get("city_tier"), 0.95), 0),
            "province_pc_adjusted_by_city_tier",
        )

    pc_vals = city.apply(final_pc, axis=1, result_type="expand")
    city["gdp_per_capita_final_cny"] = pc_vals[0].astype(float)
    city["gdp_per_capita_fill_method"] = pc_vals[1]
    city["estimated_population_m"] = (
        city["gdp_2024_100m_cny"].astype(float) * 100 / city["gdp_per_capita_final_cny"]
    ).round(3)
    city[
        "macro_source_ids"
    ] = "GOTOHUI_CITY_GDP_2024;GOTOHUI_CITY_GDP_PC_2024;WIKI_PROVINCE_GDP_PC_2024;YICAI_CITY_TIER_2024"
    city[
        "macro_use_note"
    ] = "Top-50 city macro table; population is GDP divided by GDP-per-capita final value where needed."
    write_csv(city, "raw_city_macro_2024_enriched.csv")
    return city


def build_kfc_report_snapshot() -> None:
    rows = []
    source_url = "https://www.fxbaogao.com/detail/5300954"

    def add(metric_group, dimension, value, unit, note="", confidence="secondary_industry_report"):
        rows.append(
            {
                "source_id": "KFC_2025_BRAND_REPORT_ZMCE_FXBAOGAO",
                "source_url": source_url,
                "data_as_of": "2025-12-31_report",
                "brand": "KFC China",
                "metric_group": metric_group,
                "dimension": dimension,
                "value": value,
                "unit": unit,
                "confidence": confidence,
                "note": note,
            }
        )

    add("scale", "store_count_2025_year_end", 12831, "stores", "Secondary report value; official Q1 2026 overrides the baseline.")
    add("scale", "store_count_2024_year_end", 11377, "stores")
    add("scale", "net_store_additions_2025", 1454, "stores")
    add("scale", "gross_openings_2025", 2012, "stores")
    add("scale", "closures_2025", 558, "stores")
    add("scale", "store_survival_rate_2025", 95.89, "pct", "Store-success prior.")
    add("scale", "covered_provinces_2025", 34, "province_level_markets")
    add("scale", "covered_cities_2025", 369, "cities")
    add("scale", "avg_ticket_2025", 30.67, "cny", "StoreAgent ticket-size proxy.")
    add("digital", "member_count_reported_2025", 500, "million_members", "Official company membership table remains primary.")
    for tier, count, share, growth in [
        ("一线", 2182, 17.0, 14.9),
        ("新一线", 3098, 24.2, 12.9),
        ("二线", 3060, 23.9, 11.8),
        ("三线及以下", 4491, 35.1, 14.9),
    ]:
        add("city_tier_store_distribution", tier, count, "stores", f"Share {share}%, YoY growth {growth}%.")
    for province, count in [
        ("广东", 1830),
        ("江苏", 1506),
        ("浙江", 1266),
        ("上海", 670),
        ("山东", 653),
        ("青海", 34),
        ("西藏", 13),
        ("澳门", 7),
    ]:
        add("province_store_examples", province, count, "stores", "Selected examples, not a full province census.")
    for province, count in [("广东", 346), ("江苏", 223), ("浙江", 208), ("上海", 112), ("北京", 111)]:
        add("province_openings_examples_2025", province, count, "stores")
    for province, count in [("广东", 111), ("江苏", 53), ("北京", 43), ("上海", 42), ("浙江", 35)]:
        add("province_closures_examples_2025", province, count, "stores")
    for site, value in [
        ("shopping_mall_store_share_2025", 55.2),
        ("shopping_mall_openings_2025", 639),
        ("street_openings_2025", 403),
        ("community_openings_2025", 297),
        ("shopping_mall_closures_2025", 240),
    ]:
        add("site_type", site, value, "pct" if site.endswith("share_2025") else "stores")
    for competitor, count in [("华莱士", 4931), ("塔斯汀", 4693), ("麦当劳", 4485)]:
        add(
            "nearby_competitors_500m",
            competitor,
            count,
            "nearby_store_relationships",
            "Number of KFC stores with the competitor within 500m; used as competition-proximity prior.",
        )
    for year, count in [(2023, 305500), (2024, 297300), (2025, 298400)]:
        add("western_qsr_category_store_count", str(year), count, "stores", "Category background.")
    add("industry_rank", "store_count_rank_2025", 2, "rank")
    add("industry_rank", "net_growth_rank_2025", 3, "rank")
    add("industry_rank", "closure_rank_2025", 5, "rank")
    write_csv(pd.DataFrame(rows), "raw_kfc_2025_brand_report_snapshot.csv")


def build_competitor_extended_snapshot() -> None:
    rows = []

    def add(
        entity,
        entity_type,
        as_of,
        store_count,
        city_coverage,
        metric_name,
        metric_value,
        directness,
        strategy_use,
        source_id,
        source_url,
        confidence,
    ):
        rows.append(
            {
                "entity": entity,
                "entity_type": entity_type,
                "as_of": as_of,
                "store_count_reference": store_count,
                "city_coverage_reference": city_coverage,
                "additional_metric_name": metric_name,
                "additional_metric_value": metric_value,
                "competition_directness_1_5": directness,
                "strategic_use": strategy_use,
                "source_id": source_id,
                "source_url": source_url,
                "confidence": confidence,
            }
        )

    add("Yum China", "focal_company", "2026-03-31", 18737, "2400+ cities/towns", "active_members_m", "270+", 1, "Company-scale and membership platform baseline.", "YUMC_Q1_2026", "https://yumchinaholdingsinc.gcs-web.com/news-releases/news-release-details/yum-china-reports-first-quarter-2026-results", "official")
    add("KFC China", "focal_brand", "2026-03-31", 13454, "2600+ cities/towns", "delivery_sales_mix_pct", "55", 1, "Official brand store-count anchor.", "YUMC_Q1_2026", "https://yumchinaholdingsinc.gcs-web.com/news-releases/news-release-details/yum-china-reports-first-quarter-2026-results", "official")
    add("Pizza Hut China", "focal_brand", "2026-06-16", 4375, "1100+ cities", "2028_target_store_count", "6000+", 1, "Pending ownership scenario and turnaround expansion anchor.", "YUMC_PIZZA_HUT_OWNERSHIP_2026_06_16", "https://ir.yumchina.com/news-releases/news-release-details/yum-china-acquire-ownership-pizza-hut-brand-mainland-china", "official_forward_looking")
    add("Luckin Coffee", "occasion_competitor", "2026-03-31", 33596, "not extracted", "avg_monthly_transacting_customers_m", "93.1", 4, "Breakfast, coffee, snack and digital-frequency competition.", "LUCKIN_Q1_2026", "https://investor.luckincoffee.com/news-releases/news-release-details/luckin-coffee-announces-first-quarter-2026-financial-results-and", "official")
    add("McDonald's China", "direct_qsr_competitor", "2025-08-06", 7100, "280+ cities", "2028_target_outlets", "10000", 5, "Closest Western QSR benchmark and price/value competitor.", "MCD_CHINA_2025_CHINADAILY", "https://investinchina.chinaservicesinfo.com/s/202508/06/WS68a55451498ee5cca9a58375/mcdonalds-china-eyes-10-000-outlets.html", "state_media_secondary")
    add("Wallace", "local_value_qsr_competitor", "2025-12-31", 19494, "not extracted", "kfc_500m_nearby_relationships", "4931", 4, "Low-price franchise pressure and lower-tier density proxy.", "KFC_2025_BRAND_REPORT_ZMCE_FXBAOGAO", "https://www.fxbaogao.com/detail/5300954", "secondary_industry_report")
    add("Tastien", "local_value_qsr_competitor", "2025-12-31", 12000, "not extracted", "kfc_500m_nearby_relationships", "4693", 4, "Chinese-burger entrant pressure; national count is a model proxy from local mid-term evidence.", "KFC_2025_BRAND_REPORT_ZMCE_FXBAOGAO;LOCAL_MIDTERM_STRATEGY_BRIDGE", "https://www.fxbaogao.com/detail/5300954", "secondary_proxy_plus_local_midterm")
    add("Western QSR category", "market_category", "2025-12-31", 298400, "China market", "2025_vs_2024_store_change", "+1100", 2, "Industry denominator for saturation and category growth.", "KFC_2025_BRAND_REPORT_ZMCE_FXBAOGAO", "https://www.fxbaogao.com/detail/5300954", "secondary_industry_report")
    write_csv(pd.DataFrame(rows), "raw_competitor_extended_snapshot.csv")


def demand_weight(row: pd.Series, brand: str) -> float:
    tier_factor = {"一线": 1.28, "新一线": 1.15, "二线": 1.00, "三线": 0.88, "三线及以下": 0.78}
    coastal_bonus = {"广东": 1.08, "江苏": 1.08, "浙江": 1.08, "上海": 1.10, "北京": 1.08, "福建": 1.05, "山东": 1.02, "天津": 1.02}
    gdp = row["gdp_2024_100m_cny"]
    pop = row["estimated_population_m"]
    pc = row["gdp_per_capita_final_cny"]
    tf = tier_factor.get(row["city_tier"], 0.9)
    cb = coastal_bonus.get(row["province_cn"], 1.0)
    if brand == "KFC":
        return (gdp**0.48) * (pop**0.36) * ((pc / 100000) ** 0.12) * tf * cb
    return (gdp**0.50) * (pop**0.22) * ((pc / 100000) ** 0.32) * tf * cb


def build_abm_city_brand_panel(city: pd.DataFrame) -> pd.DataFrame:
    city = city.copy()
    for col in ["gdp_2024_100m_cny", "gdp_per_capita_final_cny", "estimated_population_m", "lat", "lon"]:
        city[col] = city[col].astype(float)

    tier_pool_kfc_base = {"一线": 2182, "新一线": 3098, "二线": 3060, "三线": 2245.5, "三线及以下": 2245.5}
    tier_pool_kfc = {k: v * 13454 / 12831 for k, v in tier_pool_kfc_base.items()}
    tier_pool_ph = {"一线": 0.22 * 4375, "新一线": 0.28 * 4375, "二线": 0.25 * 4375, "三线": 0.15 * 4375, "三线及以下": 0.10 * 4375}
    tier_capture = {"一线": 1.00, "新一线": 0.90, "二线": 0.65, "三线": 0.35, "三线及以下": 0.25}

    rows = []
    for brand in ["KFC", "Pizza Hut"]:
        pool = tier_pool_kfc if brand == "KFC" else tier_pool_ph
        brand_total = 13454 if brand == "KFC" else 4375
        brand_revenue_q1_usd = 2453 if brand == "KFC" else 635
        brand_delivery = 55 if brand == "KFC" else 51
        brand_area_base = 285 if brand == "KFC" else 405
        brand_ticket = 31 if brand == "KFC" else 78
        for tier, sub in city.groupby("city_tier", dropna=False):
            sub = sub.copy()
            sub["weight"] = sub.apply(lambda row: demand_weight(row, brand), axis=1)
            total_weight = sub["weight"].sum()
            tier_store_pool = pool.get(tier, 0) * tier_capture.get(tier, 0.3)
            for _, row in sub.iterrows():
                city_store_float = tier_store_pool * row["weight"] / total_weight if total_weight else 0
                city_stores = max(1, int(round(city_store_float)))
                revenue_per_store = brand_revenue_q1_usd * 4 * USD_CNY / brand_total
                revenue_per_store *= 0.78 + 0.22 * min(row["gdp_per_capita_final_cny"] / 160000, 1.5)
                revenue_per_store *= {"一线": 1.12, "新一线": 1.05, "二线": 0.98, "三线": 0.92, "三线及以下": 0.86}.get(row["city_tier"], 0.95)
                area = brand_area_base * {"一线": 1.08, "新一线": 1.03, "二线": 1.00, "三线": 0.95, "三线及以下": 0.90}.get(row["city_tier"], 1.0)
                rows.append(
                    {
                        "record_id": f"ABM_{brand.replace(' ', '').upper()}_{row['city_cn']}",
                        "base_year": 2026,
                        "brand": brand,
                        "province": row["province_cn"],
                        "city": row["city_cn"],
                        "city_tier": row["city_tier"],
                        "lat": round(row["lat"], 6),
                        "lon": round(row["lon"], 6),
                        "gdp_2024_100m_cny": round(row["gdp_2024_100m_cny"], 2),
                        "gdp_per_capita_final_cny": round(row["gdp_per_capita_final_cny"], 0),
                        "estimated_population_m": round(row["estimated_population_m"], 3),
                        "city_gdp_pc_fill_method": row["gdp_per_capita_fill_method"],
                        "official_national_brand_store_count_q1_2026": brand_total,
                        "top50_city_estimated_brand_store_count": city_stores,
                        "top50_city_estimated_store_count_float": round(city_store_float, 2),
                        "brand_store_density_per_100k_pop": round(city_stores / row["estimated_population_m"] / 10, 4),
                        "estimated_store_area_sqm": round(area, 1),
                        "estimated_store_revenue_cny_m_annual": round(revenue_per_store, 3),
                        "estimated_city_brand_revenue_cny_m_annual": round(city_stores * revenue_per_store, 2),
                        "average_ticket_cny_proxy": round(brand_ticket * (0.9 + 0.1 * min(row["gdp_per_capita_final_cny"] / 160000, 1.3)), 2),
                        "delivery_sales_mix_pct_proxy": round(brand_delivery + {"一线": 4, "新一线": 2, "二线": 0, "三线": -2, "三线及以下": -4}.get(row["city_tier"], 0), 1),
                        "digital_order_share_pct_proxy": round(92 if brand == "KFC" else 90, 1),
                        "membership_intensity_0_1": round(clip(0.55 + 0.30 * min(row["gdp_per_capita_final_cny"] / 180000, 1) + {"一线": 0.10, "新一线": 0.06, "二线": 0.02, "三线": -0.02, "三线及以下": -0.05}.get(row["city_tier"], 0), 0.35, 0.95), 3),
                        "franchise_expansion_fit_0_1": round(clip({"一线": 0.35, "新一线": 0.52, "二线": 0.64, "三线": 0.78, "三线及以下": 0.86}.get(row["city_tier"], 0.6) + (0.04 if brand == "KFC" else 0.02), 0.2, 0.95), 3),
                        "source_ids": "YUMC_Q1_2026;YUMC_PIZZA_HUT_OWNERSHIP_2026_06_16;KFC_2025_BRAND_REPORT_ZMCE_FXBAOGAO;GOTOHUI_CITY_GDP_2024;WIKI_PROVINCE_GDP_PC_2024;YICAI_CITY_TIER_2024",
                        "data_confidence": "model_ready_constrained_simulation",
                        "is_simulated": 1,
                        "simulation_method": "Top-50 city allocation constrained by official national brand store counts, KFC 2025 city-tier distribution, city GDP, population, GDP-per-capita and tier capture rates.",
                    }
                )

    abm = pd.DataFrame(rows)
    build_competitor_features(city, abm)
    write_csv(abm, "model_input_abm_city_brand_panel.csv")
    return abm


def build_competitor_features(city: pd.DataFrame, abm: pd.DataFrame) -> None:
    tier_factor = {"一线": 1.28, "新一线": 1.15, "二线": 1.00, "三线": 0.88, "三线及以下": 0.78}
    city_weights = city.copy()
    city_weights["w_luckin"] = city_weights.apply(
        lambda row: (row["gdp_2024_100m_cny"] ** 0.52)
        * (row["estimated_population_m"] ** 0.20)
        * ((row["gdp_per_capita_final_cny"] / 100000) ** 0.38)
        * tier_factor.get(row["city_tier"], 1.0),
        axis=1,
    )
    city_weights["w_mcd"] = city_weights.apply(
        lambda row: (row["gdp_2024_100m_cny"] ** 0.48)
        * (row["estimated_population_m"] ** 0.28)
        * ((row["gdp_per_capita_final_cny"] / 100000) ** 0.24)
        * tier_factor.get(row["city_tier"], 1.0),
        axis=1,
    )
    city_weights["w_wallace"] = city_weights.apply(
        lambda row: (row["estimated_population_m"] ** 0.60)
        * (row["gdp_2024_100m_cny"] ** 0.25)
        * {"一线": 0.70, "新一线": 0.85, "二线": 1.05, "三线": 1.18, "三线及以下": 1.28}.get(row["city_tier"], 1.0),
        axis=1,
    )
    city_weights["w_tastien"] = city_weights.apply(
        lambda row: (row["estimated_population_m"] ** 0.42)
        * (row["gdp_2024_100m_cny"] ** 0.32)
        * {"一线": 0.82, "新一线": 0.98, "二线": 1.10, "三线": 1.18, "三线及以下": 1.25}.get(row["city_tier"], 1.0),
        axis=1,
    )
    comp_map = {}
    for _, row in city_weights.iterrows():
        comp_map[row["city_cn"]] = {
            "luckin": 33596 * 0.72 * row["w_luckin"] / city_weights["w_luckin"].sum(),
            "mcd": 7100 * 0.82 * row["w_mcd"] / city_weights["w_mcd"].sum(),
            "wallace": 19494 * 0.58 * row["w_wallace"] / city_weights["w_wallace"].sum(),
            "tastien": 12000 * 0.58 * row["w_tastien"] / city_weights["w_tastien"].sum(),
        }
    for col in [
        "competitive_luckin_store_count_est",
        "competitive_mcdonalds_store_count_est",
        "competitive_wallace_store_count_est",
        "competitive_tastien_store_count_est",
    ]:
        abm[col] = 0
    for idx, row in abm.iterrows():
        comp = comp_map[row["city"]]
        abm.loc[idx, "competitive_luckin_store_count_est"] = int(round(comp["luckin"]))
        abm.loc[idx, "competitive_mcdonalds_store_count_est"] = int(round(comp["mcd"]))
        abm.loc[idx, "competitive_wallace_store_count_est"] = int(round(comp["wallace"]))
        abm.loc[idx, "competitive_tastien_store_count_est"] = int(round(comp["tastien"]))

    for count_col, density_col in [
        ("competitive_luckin_store_count_est", "luckin_density_per_100k"),
        ("competitive_mcdonalds_store_count_est", "mcdonalds_density_per_100k"),
        ("competitive_wallace_store_count_est", "wallace_density_per_100k"),
        ("competitive_tastien_store_count_est", "tastien_density_per_100k"),
    ]:
        abm[density_col] = abm[count_col] / abm["estimated_population_m"] / 10
    abm["own_brand_density_per_100k"] = abm["brand_store_density_per_100k_pop"]
    abm["competition_pressure_0_1"] = (
        0.20 * minmax(abm["luckin_density_per_100k"])
        + 0.30 * minmax(abm["mcdonalds_density_per_100k"])
        + 0.15 * minmax(abm["wallace_density_per_100k"])
        + 0.25 * minmax(abm["tastien_density_per_100k"])
        + 0.10 * minmax(abm["own_brand_density_per_100k"])
    ).round(4)
    abm["competition_intensity_1_5"] = (1 + 4 * abm["competition_pressure_0_1"]).round(2)
    abm["demand_index_0_1"] = minmax(
        (abm["gdp_2024_100m_cny"] ** 0.45)
        * (abm["estimated_population_m"] ** 0.30)
        * (abm["gdp_per_capita_final_cny"] ** 0.25)
    ).round(4)
    abm["saturation_index_0_1"] = minmax(abm["brand_store_density_per_100k_pop"]).round(4)
    coastal_bonus = {"广东": 1.08, "江苏": 1.08, "浙江": 1.08, "上海": 1.10, "北京": 1.08, "福建": 1.05, "山东": 1.02, "天津": 1.02}
    abm["line_supply_efficiency_0_1"] = abm.apply(
        lambda row: round(
            clip(
                0.48
                + 0.25 * min(row["gdp_per_capita_final_cny"] / 180000, 1)
                + {"一线": 0.18, "新一线": 0.12, "二线": 0.06, "三线": 0.00, "三线及以下": -0.03}.get(row["city_tier"], 0)
                + coastal_bonus.get(row["province"], 1.0) * 0.03
                - 0.03,
                0.35,
                0.92,
            ),
            3,
        ),
        axis=1,
    )
    abm["plane_membership_score_0_1"] = abm["membership_intensity_0_1"]
    abm["point_unit_economics_score_0_1"] = (
        0.55 * abm["demand_index_0_1"]
        + 0.25 * abm["line_supply_efficiency_0_1"]
        + 0.20 * (1 - abm["saturation_index_0_1"])
    ).round(4)
    abm["solid_ecosystem_score_0_1"] = (
        0.35 * abm["line_supply_efficiency_0_1"]
        + 0.35 * abm["plane_membership_score_0_1"]
        + 0.30 * (1 - abm["competition_pressure_0_1"])
    ).round(4)
    abm["ai_capability_init_0_1"] = abm.apply(
        lambda row: round(
            clip(
                (0.62 if row["brand"] == "KFC" else 0.58)
                + 0.18 * row["membership_intensity_0_1"]
                + {"一线": 0.08, "新一线": 0.05, "二线": 0.02, "三线": 0.00, "三线及以下": -0.02}.get(row["city_tier"], 0),
                0.45,
                0.88,
            ),
            3,
        ),
        axis=1,
    )
    abm["ai_readiness_score_1_5"] = (1 + 4 * abm["ai_capability_init_0_1"]).round(2)
    abm["expansion_priority_score_0_1"] = (
        0.32 * abm["demand_index_0_1"]
        + 0.22 * (1 - abm["saturation_index_0_1"])
        + 0.20 * abm["ai_capability_init_0_1"]
        + 0.18 * abm["line_supply_efficiency_0_1"]
        + 0.08 * abm["franchise_expansion_fit_0_1"]
        - 0.18 * abm["competition_pressure_0_1"]
    ).clip(0, 1).round(4)
    abm["risk_score_0_1"] = (
        0.40 * abm["competition_pressure_0_1"]
        + 0.30 * abm["saturation_index_0_1"]
        + 0.20 * (1 - abm["line_supply_efficiency_0_1"])
        + 0.10 * abm["delivery_sales_mix_pct_proxy"] / 100
    ).clip(0, 1).round(4)


def build_abm_parameters() -> None:
    rows = [
        ("competition_pressure", "w_luckin_density", 0.20, "weight", "Luckin occasion competition."),
        ("competition_pressure", "w_mcdonalds_density", 0.30, "weight", "Most direct Western QSR competitor."),
        ("competition_pressure", "w_wallace_density", 0.15, "weight", "Low-price franchise pressure."),
        ("competition_pressure", "w_tastien_density", 0.25, "weight", "Chinese-burger entrant pressure."),
        ("competition_pressure", "w_own_density", 0.10, "weight", "Self-cannibalization and saturation."),
        ("ai_capability_update", "learning_rate", 0.10, "per_step", "Bounded AI capability learning speed."),
        ("ai_capability_update", "capability_decay", 0.025, "per_step", "Capability decay."),
        ("ai_demand", "beta_personalization", 0.08, "elasticity", "Demand multiplier from AI-personalization."),
        ("ai_cost", "beta_labor", 0.06, "elasticity", "Labor-cost reduction from AI scheduling/Q-Smart."),
        ("ai_cost", "beta_inventory", 0.05, "elasticity", "Inventory-loss reduction from forecasting."),
        ("delivery_cost", "base_delivery_cost_share_kfc", 0.115, "share_of_revenue", "Delivery cost proxy for KFC."),
        ("delivery_cost", "base_delivery_cost_share_pizzahut", 0.135, "share_of_revenue", "Delivery cost proxy for Pizza Hut."),
        ("scenario", "pizza_hut_license_fee_savings_ltm_usd_m", 62, "usd_m", "Only active in ownership-close scenario."),
        ("scenario", "pizza_hut_transaction_consideration_usd_m", 1200, "usd_m", "Pending transaction scenario consideration."),
        ("store_success", "kfc_secondary_report_survival_rate", 95.89, "pct", "KFC report survival-rate prior."),
    ]
    params = pd.DataFrame(rows, columns=["parameter_group", "parameter_name", "value", "unit", "model_use_note"])
    params["source_ids"] = "YUMC_Q1_2026;YUMC_PIZZA_HUT_OWNERSHIP_2026_06_16;YUMC_QSMART_2025_06_20;KFC_2025_BRAND_REPORT_ZMCE_FXBAOGAO;LOCAL_MIDTERM_STRATEGY_BRIDGE"
    params["data_confidence"] = "model_parameter_assumption_with_source_anchor"
    write_csv(params, "model_input_abm_plps_parameters.csv")


def build_store_agents(abm: pd.DataFrame) -> pd.DataFrame:
    random.seed(42)
    np.random.seed(42)
    format_choices_kfc = [("mall", 0.552), ("street", 0.23), ("community", 0.15), ("transport_or_other", 0.068)]
    format_choices_ph = [("mall", 0.58), ("street", 0.18), ("community", 0.12), ("family_dining_center", 0.12)]

    def weighted_choice(options):
        x = random.random()
        cumulative = 0.0
        for value, probability in options:
            cumulative += probability
            if x <= cumulative:
                return value
        return options[-1][0]

    rows = []
    for _, row in abm.iterrows():
        for idx in range(int(row["top50_city_estimated_brand_store_count"])):
            store_format = weighted_choice(format_choices_kfc if row["brand"] == "KFC" else format_choices_ph)
            age_bucket = random.choices(["new_0_2y", "mature_3_7y", "legacy_8y_plus"], weights=[0.20, 0.45, 0.35])[0]
            jitter = 0.035 if row["city_tier"] in ["一线", "新一线"] else 0.025
            lat_j = row["lat"] + np.random.normal(0, jitter)
            lon_j = row["lon"] + np.random.normal(0, jitter)
            revenue_multiplier = np.random.lognormal(mean=0, sigma=0.16)
            area_multiplier = np.random.normal(1, 0.08)
            rent_index = clip(
                0.55
                + 0.30 * row["demand_index_0_1"]
                + {"mall": 0.12, "street": 0.06, "community": -0.02, "transport_or_other": 0.08, "family_dining_center": 0.05}.get(store_format, 0),
                0.45,
                1.05,
            )
            labor_index = clip(
                0.55
                + 0.20 * row["gdp_per_capita_final_cny"] / 180000
                + {"一线": 0.12, "新一线": 0.08, "二线": 0.04, "三线": 0.00, "三线及以下": -0.03}.get(row["city_tier"], 0),
                0.45,
                1.02,
            )
            rows.append(
                {
                    "store_agent_id": f"STORE_{row['brand'].replace(' ', '').upper()}_{row['city']}_{idx + 1:04d}",
                    "base_year": 2026,
                    "brand": row["brand"],
                    "province": row["province"],
                    "city": row["city"],
                    "city_tier": row["city_tier"],
                    "lat_synthetic": round(lat_j, 6),
                    "lon_synthetic": round(lon_j, 6),
                    "store_format": store_format,
                    "open_age_bucket": age_bucket,
                    "estimated_area_sqm": round(max(80, row["estimated_store_area_sqm"] * area_multiplier), 1),
                    "estimated_annual_revenue_cny_m": round(max(0.8, row["estimated_store_revenue_cny_m_annual"] * revenue_multiplier), 3),
                    "delivery_sales_mix_pct_proxy": row["delivery_sales_mix_pct_proxy"],
                    "digital_order_share_pct_proxy": row["digital_order_share_pct_proxy"],
                    "membership_intensity_0_1": row["membership_intensity_0_1"],
                    "competition_pressure_0_1": row["competition_pressure_0_1"],
                    "ai_capability_init_0_1": row["ai_capability_init_0_1"],
                    "line_supply_efficiency_0_1": row["line_supply_efficiency_0_1"],
                    "platform_stickiness_0_1": row["plane_membership_score_0_1"],
                    "ecosystem_synergy_0_1": row["solid_ecosystem_score_0_1"],
                    "rent_cost_index_0_1": round(rent_index, 3),
                    "labor_cost_index_0_1": round(labor_index, 3),
                    "inventory_loss_index_0_1": round(clip(0.55 - 0.20 * row["line_supply_efficiency_0_1"] + 0.08 * row["competition_pressure_0_1"], 0.30, 0.75), 3),
                    "store_success_prior_0_1": round(clip(0.72 + 0.18 * row["point_unit_economics_score_0_1"] + 0.08 * row["line_supply_efficiency_0_1"] - 0.13 * row["competition_pressure_0_1"], 0.50, 0.96), 3),
                    "source_ids": row["source_ids"],
                    "data_confidence": "synthetic_store_agent_from_city_brand_panel",
                    "is_simulated": 1,
                    "simulation_method": "One synthetic StoreAgent per estimated top-50 city-brand store; city totals constrained by official and secondary anchors.",
                }
            )
    store_agents = pd.DataFrame(rows)
    write_csv(store_agents, "model_input_abm_store_agents_synthetic.csv")
    return store_agents


def build_ml_training_panel() -> None:
    official = read_csv("raw_yum_china_official_panel_extended.csv")
    stock = read_csv("derived_yumc_stock_quarterly.csv")
    national = read_csv("raw_china_national_gdp_2000_2025.csv")
    company_q = official[(official["entity_level"] == "company") & (official["period_type"] == "quarter")].copy()

    periods = []
    for year in range(2019, 2027):
        for quarter_number in range(1, 5):
            if year == 2026 and quarter_number > 1:
                continue
            periods.append(
                {
                    "period": f"{year}Q{quarter_number}",
                    "year": year,
                    "quarter_number": quarter_number,
                    "quarter": f"Q{quarter_number}",
                }
            )
    ml = pd.DataFrame(periods).merge(company_q, on=["period", "year", "quarter"], how="left")
    ml = ml.merge(stock, on="period", how="left")

    national["year"] = national["year"].astype(int)
    macro_cols = [col for col in national.columns if col not in ["source_id", "source_url"]]
    ml = ml.merge(national[macro_cols], on="year", how="left")
    for col in macro_cols:
        if col != "year" and col in ml.columns and (national["year"] == 2025).any():
            ml[col] = ml[col].fillna(national.loc[national["year"] == 2025, col].iloc[0])

    metric_cols = [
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
    for col in metric_cols:
        if col not in ml.columns:
            ml[col] = np.nan
        ml[f"{col}_observed_flag"] = (~ml[col].isna()).astype(int)
        ml[col] = pd.to_numeric(ml[col], errors="coerce")

    for col in metric_cols:
        ml[col] = ml[col].interpolate(method="linear", limit_direction="both").ffill().bfill()
    fallback_values = {
        "same_store_transaction_growth_pct": 0.0,
        "franchise_share_new_stores_pct": 28.0,
        "digital_sales_usd_b": 0.0,
        "digital_order_share_pct": 90.0,
        "total_members_m": 500.0,
        "active_members_m": 220.0,
        "member_sales_share_pct": 62.0,
        "delivery_sales_growth_pct": 0.0,
        "delivery_sales_mix_pct": 40.0,
    }
    for col, value in fallback_values.items():
        ml[col] = ml[col].fillna(value)
    ml["core_operating_profit_usd_m"] = ml["core_operating_profit_usd_m"].fillna(ml["operating_profit_usd_m"])
    ml["total_store_count"] = ml["total_store_count"].ffill().bfill()

    stock_cols = [
        "stock_days",
        "quarter_first_close",
        "quarter_last_close",
        "quarter_avg_close",
        "quarter_min_close",
        "quarter_max_close",
        "quarter_total_volume",
        "quarter_return_pct",
    ]
    for col in stock_cols:
        ml[col] = pd.to_numeric(ml[col], errors="coerce").interpolate(method="linear", limit_direction="both").ffill().bfill().fillna(0)

    ml["covid_shock_flag"] = ml["period"].isin(["2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1", "2022Q1", "2022Q2", "2022Q3", "2022Q4"]).astype(int)
    ml["reopening_recovery_flag"] = ml["period"].isin(["2023Q1", "2023Q2", "2023Q3", "2023Q4"]).astype(int)
    ml["ai_strategy_era_flag"] = (ml["year"] >= 2024).astype(int)
    ml["qsmart_after_announcement_flag"] = ((ml["year"] > 2025) | ((ml["year"] == 2025) & (ml["quarter_number"] >= 3))).astype(int)
    ml["pizza_hut_ownership_scenario_flag"] = ((ml["year"] >= 2026) & (ml["quarter_number"] >= 2)).astype(int)
    ml["store_growth_qoq_pct"] = ml["total_store_count"].pct_change().fillna(0).replace([np.inf, -np.inf], 0) * 100
    ml["ai_capability_proxy_0_1"] = (
        0.42
        + 0.18 * minmax(ml["digital_order_share_pct"])
        + 0.16 * minmax(ml["active_members_m"])
        + 0.12 * ml["ai_strategy_era_flag"]
        + 0.08 * ml["qsmart_after_announcement_flag"]
    ).clip(0, 1).round(4)
    ml["platform_stickiness_proxy_0_1"] = (
        0.45
        + 0.25 * minmax(ml["active_members_m"])
        + 0.20 * minmax(ml["member_sales_share_pct"])
        + 0.10 * minmax(ml["digital_order_share_pct"])
    ).clip(0, 1).round(4)
    ml["delivery_burden_proxy_0_1"] = minmax(ml["delivery_sales_mix_pct"]).round(4)
    ml["observed_metric_count"] = ml[[f"{col}_observed_flag" for col in metric_cols]].sum(axis=1)
    ml["row_data_role"] = np.where(ml["observed_metric_count"] >= 5, "official_observed_core_metrics", "interpolated_model_input")
    ml["source_ids_combined"] = ml["source_id"].fillna("YUMC_OFFICIAL_PANEL_INTERPOLATED") + ";YAHOO_CHART_YUMC;GOTOHUI_NATIONAL_GDP"

    ordered_cols = [
        "period",
        "year",
        "quarter_number",
        "quarter",
        "row_data_role",
        "observed_metric_count",
        "source_ids_combined",
    ] + metric_cols + [f"{col}_observed_flag" for col in metric_cols] + stock_cols + [
        "gdp_100m_cny",
        "gdp_per_capita_cny",
        "covid_shock_flag",
        "reopening_recovery_flag",
        "ai_strategy_era_flag",
        "qsmart_after_announcement_flag",
        "pizza_hut_ownership_scenario_flag",
        "store_growth_qoq_pct",
        "ai_capability_proxy_0_1",
        "platform_stickiness_proxy_0_1",
        "delivery_burden_proxy_0_1",
    ]
    output = ml[[col for col in ordered_cols if col in ml.columns]].copy()
    for col in output.columns:
        if output[col].dtype.kind in "biufc":
            output[col] = output[col].replace([np.inf, -np.inf], 0).fillna(0)
        else:
            output[col] = output[col].fillna("not_observed_filled")
    write_csv(output, "model_input_ml_training_panel.csv")


def build_generation_scenarios(abm: pd.DataFrame) -> pd.DataFrame:
    scenario_defs = pd.DataFrame(
        [
            ("baseline_2026", "Baseline 2026", 0.00, 0.00, 0.00, 0.00, 0.00, 0, "No additional BI acceleration beyond baseline."),
            ("ai_store_ops", "AI Store Operations", 0.12, 0.00, 0.00, -0.02, 0.01, 0, "Q-Smart/labor/inventory AI improve cost and demand fit."),
            ("membership_personalization", "Membership Personalization", 0.08, 0.00, -0.01, 0.00, 0.02, 0, "Member-level personalization lifts frequency and conversion."),
            ("lower_tier_franchise_expansion", "Lower-tier Franchise Expansion", 0.04, 0.18, 0.02, 0.00, 0.01, 0, "Accelerate lower-tier openings with digital franchising."),
            ("pizza_hut_ownership_close", "Pizza Hut Ownership Close", 0.05, 0.08, 0.00, 0.00, 0.01, 1, "Scenario only: transaction closes and license-fee burden declines."),
            ("price_war_stress", "Price War Stress", 0.04, 0.00, 0.08, 0.01, -0.02, 0, "Competitors intensify value pricing."),
            ("delivery_cost_shock", "Delivery Cost Shock", 0.06, 0.00, 0.02, 0.07, -0.01, 0, "Delivery fulfillment cost pressure increases."),
            ("combined_bi_strategy", "Combined BI Strategy", 0.14, 0.10, -0.02, -0.02, 0.025, 1, "AI ops, personalization, disciplined expansion and Pizza Hut ownership close jointly improve BI flywheel."),
        ],
        columns=[
            "scenario_id",
            "scenario_name",
            "ai_investment_delta",
            "franchise_expansion_delta",
            "price_competition_shock_pct",
            "delivery_cost_shock_pct",
            "macro_demand_shock_pct",
            "pizza_hut_ownership_closes",
            "description",
        ],
    )
    scenario_defs["source_ids"] = "YUMC_Q1_2026;YUMC_QSMART_2025_06_20;YUMC_RGM30_2025_11_16;YUMC_PIZZA_HUT_OWNERSHIP_2026_06_16;LOCAL_MIDTERM_STRATEGY_BRIDGE"
    scenario_defs["data_confidence"] = "scenario_parameter_assumption"
    write_csv(scenario_defs, "model_input_generation_scenario_parameters.csv")

    rows = []
    for _, base in abm.iterrows():
        for _, scenario in scenario_defs.iterrows():
            for seed in range(1, 6):
                rng = np.random.default_rng(abs(hash((base["record_id"], scenario["scenario_id"], seed))) % (2**32))
                macro_noise = rng.normal(0, 0.018)
                comp_noise = rng.normal(0, 0.025)
                ai_next = clip(
                    base["ai_capability_init_0_1"]
                    + scenario["ai_investment_delta"] * (1 - base["ai_capability_init_0_1"])
                    - 0.025 * base["ai_capability_init_0_1"]
                    + rng.normal(0, 0.015),
                    0,
                    1,
                )
                comp_pressure = clip(base["competition_pressure_0_1"] + scenario["price_competition_shock_pct"] + comp_noise, 0, 1)
                demand_growth = (
                    0.020
                    + scenario["macro_demand_shock_pct"]
                    + macro_noise
                    + 0.070 * (ai_next - base["ai_capability_init_0_1"])
                    + 0.035 * base["membership_intensity_0_1"]
                    - 0.055 * comp_pressure
                    - 0.015 * base["saturation_index_0_1"]
                )
                cost_saving = 0.030 * (ai_next - base["ai_capability_init_0_1"]) + 0.018 * base["line_supply_efficiency_0_1"] - scenario["delivery_cost_shock_pct"]
                ph_license_margin_bonus = 0.012 if base["brand"] == "Pizza Hut" and int(scenario["pizza_hut_ownership_closes"]) == 1 else 0.0
                margin_base = 0.155 if base["brand"] == "KFC" else 0.118
                expected_margin = clip(
                    margin_base
                    + cost_saving
                    - 0.030 * scenario["price_competition_shock_pct"]
                    - 0.020 * base["risk_score_0_1"]
                    + ph_license_margin_bonus
                    + rng.normal(0, 0.006),
                    0.03,
                    0.26,
                )
                success = clip(
                    base["point_unit_economics_score_0_1"] * 0.42
                    + base["line_supply_efficiency_0_1"] * 0.22
                    + ai_next * 0.20
                    + (1 - comp_pressure) * 0.16
                    + rng.normal(0, 0.025),
                    0.05,
                    0.98,
                )
                net_new_stores = max(
                    0,
                    int(
                        round(
                            base["top50_city_estimated_brand_store_count"]
                            * (0.015 + scenario["franchise_expansion_delta"] * base["franchise_expansion_fit_0_1"])
                            * success
                        )
                    ),
                )
                rows.append(
                    {
                        "sample_id": f"GEN_{base['record_id']}_{scenario['scenario_id']}_S{seed}",
                        "base_year": 2026,
                        "brand": base["brand"],
                        "province": base["province"],
                        "city": base["city"],
                        "city_tier": base["city_tier"],
                        "scenario_id": scenario["scenario_id"],
                        "scenario_name": scenario["scenario_name"],
                        "random_seed": seed,
                        "condition_ai_investment_delta": scenario["ai_investment_delta"],
                        "condition_franchise_expansion_delta": scenario["franchise_expansion_delta"],
                        "condition_price_competition_shock_pct": scenario["price_competition_shock_pct"],
                        "condition_delivery_cost_shock_pct": scenario["delivery_cost_shock_pct"],
                        "condition_macro_demand_shock_pct": scenario["macro_demand_shock_pct"],
                        "condition_pizza_hut_ownership_closes": scenario["pizza_hut_ownership_closes"],
                        "base_store_count": base["top50_city_estimated_brand_store_count"],
                        "base_revenue_cny_m": base["estimated_city_brand_revenue_cny_m_annual"],
                        "base_competition_pressure_0_1": base["competition_pressure_0_1"],
                        "base_ai_capability_0_1": base["ai_capability_init_0_1"],
                        "simulated_ai_capability_next_0_1": round(ai_next, 4),
                        "simulated_competition_pressure_0_1": round(comp_pressure, 4),
                        "simulated_revenue_growth_pct": round(demand_growth * 100, 3),
                        "simulated_expected_revenue_cny_m": round(base["estimated_city_brand_revenue_cny_m_annual"] * (1 + demand_growth), 3),
                        "simulated_expected_op_margin_pct": round(expected_margin * 100, 3),
                        "simulated_store_success_probability": round(success, 4),
                        "simulated_net_new_store_count": net_new_stores,
                        "plps_point_score": base["point_unit_economics_score_0_1"],
                        "plps_line_score": base["line_supply_efficiency_0_1"],
                        "plps_plane_score": base["plane_membership_score_0_1"],
                        "plps_solid_score": base["solid_ecosystem_score_0_1"],
                        "data_confidence": "synthetic_conditional_scenario_sample",
                        "is_simulated": 1,
                        "source_ids": scenario["source_ids"],
                        "simulation_method": "Conditional scenario draw for CVAE/Tabular-diffusion style generator and Monte Carlo sensitivity; not historical validation data.",
                    }
                )
    generation = pd.DataFrame(rows)
    write_csv(generation, "model_input_generation_scenarios.csv")
    return generation


def build_task_completion() -> None:
    rows = [
        (1, "官方历史经营面板", "raw_yum_china_official_panel_extended.csv; raw_yum_china_official_panel.csv", "ABM校准, ML validity", "completed", "官方财报/公告为主；少量历史摘录缺字段，保留空值作为 raw evidence。"),
        (2, "股价/市场反应数据", "raw_yumc_stock_daily.csv; derived_yumc_stock_quarterly.csv; derived_yumc_stock_yearly.csv", "ML/DL 外部市场反馈特征", "completed", "Yahoo chart API；Stooq 失败下载未使用。"),
        (3, "城市宏观数据", "raw_city_macro_2024.csv; raw_city_macro_2024_enriched.csv", "ABM城市需求, 生成模型条件", "completed", "Gotohui GDP/人均GDP + 省级人均GDP补全。"),
        (4, "省级人均GDP", "raw_province_gdp_per_capita_2024.csv", "ABM省份购买力代理", "completed", "用于城市缺失时补全。"),
        (5, "全国宏观时间序列", "raw_china_national_gdp_2000_2025.csv", "ML年度宏观控制", "completed", "Gotohui全国GDP长表。"),
        (6, "KFC门店/城市线级二级证据", "raw_kfc_2025_brand_report_snapshot.csv", "ABM门店分配、选址、竞争压力", "completed", "二级代理，不替代官方全国门店数。"),
        (7, "竞品快照", "raw_competitor_market_snapshot.csv; raw_competitor_extended_snapshot.csv", "ABM竞争压力, pitch防守", "completed", "Luckin、McDonald、Wallace、Tastien等。"),
        (8, "ABM城市-品牌面板", "model_input_abm_city_brand_panel.csv", "ABM-PLPS主模型输入", "completed", "50城市x2品牌，100行，无空值。"),
        (9, "ABM StoreAgent合成表", "model_input_abm_store_agents_synthetic.csv", "Mesa/AgentScript StoreAgent初始化", "completed", "每个估计门店一行，万级代理，无空值。"),
        (10, "ML/DL季度训练面板", "model_input_ml_training_panel.csv", "传统ML/LSTM/GRU baseline", "completed", "2019Q1-2026Q1季度序列，无空值，带 observed_flag。"),
        (11, "生成模型条件情景数据", "model_input_generation_scenario_parameters.csv; model_input_generation_scenarios.csv", "CVAE/Tabular diffusion/Monte Carlo", "completed", "100城市品牌x8情景x5随机种子=4000样本，无空值。"),
        (12, "来源、质量、填充逻辑文档", "source_register.csv; data_quality_report.csv; README.md; data_task_12_completion.csv", "答辩防守与复现", "completed", "明确 raw evidence 与 model-ready synthetic 的边界。"),
    ]
    df = pd.DataFrame(rows, columns=["task_id", "task_name", "evidence_files", "supports_model_line", "status", "note"])
    write_csv(df, "data_task_12_completion.csv")


def build_quality_report() -> None:
    role_map = {
        "raw_yum_china_official_panel.csv": "raw_official_history",
        "raw_yum_china_official_panel_extended.csv": "raw_official_history_extended",
        "raw_competitor_market_snapshot.csv": "raw_competitor_snapshot",
        "raw_competitor_extended_snapshot.csv": "raw_competitor_snapshot_extended",
        "raw_kfc_2025_brand_report_snapshot.csv": "raw_secondary_store_report",
        "raw_city_macro_2024.csv": "raw_macro_city",
        "raw_city_macro_2024_enriched.csv": "raw_macro_city_enriched",
        "raw_province_gdp_per_capita_2024.csv": "raw_macro_province",
        "raw_china_national_gdp_2000_2025.csv": "raw_macro_national",
        "raw_yumc_stock_daily.csv": "raw_market_stock",
        "derived_yumc_stock_quarterly.csv": "derived_market_stock",
        "derived_yumc_stock_yearly.csv": "derived_market_stock",
        "model_input_abm_calibration_company.csv": "model_input_abm_calibration",
        "model_input_abm_city_brand_panel.csv": "model_input_abm_city",
        "model_input_abm_store_agents_synthetic.csv": "model_input_abm_store_agents",
        "model_input_abm_plps_parameters.csv": "model_input_abm_parameters",
        "model_input_ml_quarterly_company.csv": "model_input_ml_raw_sparse",
        "model_input_ml_training_panel.csv": "model_input_ml_training_ready",
        "model_input_generation_scenario_parameters.csv": "model_input_generation_parameters",
        "model_input_generation_scenarios.csv": "model_input_generation_samples",
        "yum_china_market_high_confidence.csv": "wide_high_confidence_evidence",
        "yum_china_market_simulated_filled.csv": "wide_simulated_filled",
        "source_register.csv": "metadata_source_register",
        "data_task_12_completion.csv": "metadata_task_completion",
    }
    recommend_map = {
        "raw_official_history": "Use for validity test; missing values are allowed evidence gaps.",
        "raw_official_history_extended": "Use for ABM calibration and ML sparse source table; missing values allowed.",
        "raw_competitor_snapshot": "Use as source-backed competitor facts.",
        "raw_competitor_snapshot_extended": "Use for competition-pressure priors.",
        "raw_secondary_store_report": "Use as secondary proxy only, not official store census.",
        "raw_macro_city": "Use as raw macro evidence.",
        "raw_macro_city_enriched": "Use for ABM/generation macro features.",
        "raw_macro_province": "Use for GDP-per-capita fill logic.",
        "raw_macro_national": "Use for ML macro controls.",
        "raw_market_stock": "Use for stock-return feature engineering.",
        "derived_market_stock": "Use for ML market features.",
        "model_input_abm_calibration": "Use for company-level ABM calibration; sparse raw-derived.",
        "model_input_abm_city": "Primary ABM city-brand input; no missing.",
        "model_input_abm_store_agents": "Primary StoreAgent initialization table; no missing.",
        "model_input_abm_parameters": "ABM/PLPS parameter defaults.",
        "model_input_ml_raw_sparse": "Old sparse ML merge; kept for audit.",
        "model_input_ml_training_ready": "Primary ML/DL training-ready panel; no missing; use observed flags.",
        "model_input_generation_parameters": "Scenario condition dictionary.",
        "model_input_generation_samples": "Primary generative-model scenario dataset; no missing.",
        "wide_high_confidence_evidence": "Evidence appendix only; structurally sparse.",
        "wide_simulated_filled": "Legacy wide scenario input; no missing.",
        "metadata_source_register": "Source audit.",
        "metadata_task_completion": "Task-12 completion audit.",
    }
    rows = []
    for path in sorted(BASE.glob("*.csv")):
        if path.name == "raw_yumc_stock_daily_stooq.csv":
            rows.append(
                {
                    "file": path.name,
                    "rows": 2,
                    "columns": 2,
                    "empty_cells": 2,
                    "total_cells": 4,
                    "missing_rate_pct": 50.0,
                    "data_role": "failed_download_attempt",
                    "recommended_use": "Ignore; Yahoo chart file replaces this failed Stooq download attempt.",
                }
            )
            continue
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except Exception:
            continue
        total = int(df.shape[0] * df.shape[1])
        empty = int(df.isna().sum().sum())
        role = role_map.get(path.name, "other_csv")
        rows.append(
            {
                "file": path.name,
