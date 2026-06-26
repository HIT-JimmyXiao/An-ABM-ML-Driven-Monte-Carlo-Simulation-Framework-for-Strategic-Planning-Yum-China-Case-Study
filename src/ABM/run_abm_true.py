"""
True Mesa 3.x Agent-Based Model — Yum China Market Simulation
==============================================================
Replaces the vectorized microsimulation in run_abm_plps.py with genuine
agent-based interactions and emergent macro behavior.

Agent types (801 total):
  GovernmentAgent      (1)  — policy shocks: wage, delivery regulation, food safety
  CityBrandAgent     (400)  — 200 cities × 2 Yum brands (KFC / Pizza Hut)
  CompetitorAgent    (200)  — one explicit rival QSR agent per city
  ConsumerPoolAgent  (200)  — one shared city consumer-resource pool per city

Eight emergent interaction mechanisms:
  1. Consumer utility multinomial logit  — KFC / PH / competitor share competition
  2. Competitor price-cut response       — rivals cut price when Yum share rises
  3. Yum price-war contagion             — same-tier cascade when share drops below threshold
  4. Franchise expansion diffusion       — peer success signals drive expansion waves across tiers
  5. Membership network effects          — national pool momentum with per-city diminishing returns
  6. Government regulatory shocks        — wage / delivery / food-safety environment
  7. Owned-delivery control loop         — self-operated fulfilment changes trust, cost and AI learning
  8. Occasion-based competitor types     — scaled QSR, local value and coffee/snack rivals behave differently
"""
# ═══════════════════════════════════════════════════════════════════════════════
# 【模块初始化】依赖导入与输出路径
# ═══════════════════════════════════════════════════════════════════════════════
# 加载 Mesa ABM 框架、NumPy/Pandas 数据处理、Matplotlib/Seaborn 绘图库；
# 通过 __file__ 动态定位 src 目录并加入 sys.path，从而能 import common.experiment_utils。
# 举例：仿真结果默认写到 manifest/ABM/figures/（图）和 manifest/ABM/tables/（表）。
from __future__ import annotations

import sys
import os
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from mesa import Agent, Model
from mesa.datacollection import DataCollector

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.experiment_utils import (
    MANIFEST_DIR,
    MODEL_READY_DIR,
    ensure_dirs,
    markdown_table,
    save_figure,
    save_table,
    setup_plot_style,
    weighted_mean,
    write_json,
    write_text,
)

OUTPUT_DIR = MANIFEST_DIR / "ABM"
FIG_DIR    = OUTPUT_DIR / "figures"
TABLE_DIR  = OUTPUT_DIR / "tables"
# 举例：TABLE_DIR/abm_city_brand_agent_results.csv 存 400 agent × 8 情景 × 3 年 的明细行


# ── 【策略组件 × 压力画像】细粒度组合情景目录 ────────────────────────────────
# 不再把“组合策略”写死成 1 个黑盒场景，而是把五个正向杠杆拆成可枚举组件，
# 再与外部压力画像（无压力 / 价格战 / 履约成本 / 复合压力）做笛卡尔组合。
# 这样输出能直接回答：
#   1) 无压力下什么组合最好？
#   2) 价格战压力下什么组合最好？
#   3) 配送成本冲击下什么组合最好？
#   4) 复合压力下是否仍然值得全开，还是应更聚焦？

BASELINE_SCENARIO_ID = "baseline_2026"
BASELINE_STRATEGY_ID = "baseline_strategy"
FULL_COMBO_STRATEGY_ID = "combined_bi_strategy"
NO_PRESSURE_ID = "no_pressure"

STRATEGY_PARAM_KEYS = (
    "ai_investment",
    "membership_push",
    "expansion_speed",
    "lower_tier_push",
    "pizza_hut_deal",
    "delivery_control_push",
)

BASE_STRATEGY_PARAMS: dict[str, float] = {
    "ai_investment": 0.20,
    "membership_push": 0.00,
    "expansion_speed": 0.80,
    "lower_tier_push": 0.00,
    "pizza_hut_deal": 0.00,
    "delivery_control_push": 0.00,
}

STRATEGY_PARAM_CAPS: dict[str, float] = {
    "ai_investment": 0.60,
    "membership_push": 0.38,
    "expansion_speed": 1.34,
    "lower_tier_push": 0.32,
    "pizza_hut_deal": 1.00,
    "delivery_control_push": 0.44,
}

COMBINATION_SPILLOVER_WEIGHT = 0.35
FOCUS_DISCOUNT_PER_EXTRA_LEVER = 0.08

LEVER_LIBRARY: dict[str, dict] = {
    "ai_store_ops": {
        "label": "AI store ops",
        "short_label": "AI",
        "params": {"ai_investment": 0.48, "membership_push": 0.08, "expansion_speed": 0.86, "lower_tier_push": 0.03, "pizza_hut_deal": 0.00, "delivery_control_push": 0.10},
        "execution_load": 0.06,
        "price_war_resilience": 0.22,
        "price_war_exposure": 0.00,
        "delivery_resilience": 0.30,
        "delivery_exposure": 0.00,
    },
    "membership_personalization": {
        "label": "Membership personalization",
        "short_label": "Membership",
        "params": {"ai_investment": 0.34, "membership_push": 0.35, "expansion_speed": 0.84, "lower_tier_push": 0.00, "pizza_hut_deal": 0.00, "delivery_control_push": 0.04},
        "execution_load": 0.05,
        "price_war_resilience": 0.18,
        "price_war_exposure": 0.00,
        "delivery_resilience": 0.08,
        "delivery_exposure": 0.00,
    },
    "lower_tier_franchise_expansion": {
        "label": "Lower-tier expansion",
        "short_label": "Lower-tier",
        "params": {"ai_investment": 0.26, "membership_push": 0.05, "expansion_speed": 1.22, "lower_tier_push": 0.32, "pizza_hut_deal": 0.00, "delivery_control_push": 0.00},
        "execution_load": 0.10,
        "price_war_resilience": 0.00,
        "price_war_exposure": 0.18,
        "delivery_resilience": 0.00,
        "delivery_exposure": 0.14,
    },
    "pizza_hut_ownership_close": {
        "label": "Pizza Hut ownership closes",
        "short_label": "PH ownership",
        "params": {"ai_investment": 0.30, "membership_push": 0.08, "expansion_speed": 0.96, "lower_tier_push": 0.06, "pizza_hut_deal": 1.00, "delivery_control_push": 0.08},
        "execution_load": 0.08,
        "price_war_resilience": 0.08,
        "price_war_exposure": 0.00,
        "delivery_resilience": 0.14,
        "delivery_exposure": 0.00,
    },
    "delivery_control_upgrade": {
        "label": "Delivery control upgrade",
        "short_label": "Delivery",
        "params": {"ai_investment": 0.32, "membership_push": 0.10, "expansion_speed": 0.90, "lower_tier_push": 0.00, "pizza_hut_deal": 0.00, "delivery_control_push": 0.42},
        "execution_load": 0.07,
        "price_war_resilience": 0.10,
        "price_war_exposure": 0.00,
        "delivery_resilience": 0.28,
        "delivery_exposure": 0.00,
    },
}

LEVER_ORDER = tuple(LEVER_LIBRARY.keys())

PRESSURE_PROFILES: dict[str, dict] = {
    NO_PRESSURE_ID: {"label": "No pressure", "price_war": 0.0, "delivery_cost_shock": 0.0},
    "price_war_pressure": {"label": "Price-war pressure", "price_war": 1.0, "delivery_cost_shock": 0.0},
    "delivery_cost_pressure": {"label": "Delivery-cost pressure", "price_war": 0.0, "delivery_cost_shock": 1.0},
    "compound_pressure": {"label": "Compound pressure", "price_war": 1.0, "delivery_cost_shock": 1.0},
}


def _iter_strategy_combos() -> list[tuple[str, ...]]:
    combos: list[tuple[str, ...]] = [tuple()]
    for r in range(1, len(LEVER_ORDER) + 1):
        combos.extend(combinations(LEVER_ORDER, r))
    return combos


def _strategy_combo_id(active_levers: tuple[str, ...]) -> str:
    if not active_levers:
        return BASELINE_STRATEGY_ID
    if len(active_levers) == len(LEVER_ORDER):
        return FULL_COMBO_STRATEGY_ID
    if len(active_levers) == 1:
        return active_levers[0]
    return "__".join(active_levers)


def _strategy_combo_label(active_levers: tuple[str, ...]) -> str:
    if not active_levers:
        return "Baseline strategy"
    if len(active_levers) == len(LEVER_ORDER):
        return "Combined BI strategy"
    return " + ".join(LEVER_LIBRARY[lever]["short_label"] for lever in active_levers)


def _combine_strategy_params(active_levers: tuple[str, ...]) -> dict[str, float]:
    params = dict(BASE_STRATEGY_PARAMS)
    if not active_levers:
        return params

    lever_count = len(active_levers)
    focus_discount = 1.0 if lever_count <= 2 else max(
        0.82,
        1.0 - FOCUS_DISCOUNT_PER_EXTRA_LEVER * (lever_count - 2),
    )
    for key in STRATEGY_PARAM_KEYS:
        lifts = sorted(
            [
                max(0.0, LEVER_LIBRARY[lever]["params"][key] - BASE_STRATEGY_PARAMS[key])
                for lever in active_levers
            ],
            reverse=True,
        )
        if not lifts or lifts[0] <= 0.0:
            continue
        raw_level = BASE_STRATEGY_PARAMS[key] + lifts[0] + COMBINATION_SPILLOVER_WEIGHT * sum(lifts[1:])
        raw_level = min(STRATEGY_PARAM_CAPS[key], raw_level)
        params[key] = BASE_STRATEGY_PARAMS[key] + (raw_level - BASE_STRATEGY_PARAMS[key]) * focus_discount
    return params


def _derive_combo_profile(active_levers: tuple[str, ...]) -> dict[str, float]:
    lever_count = len(active_levers)
    if lever_count == 0:
        return {
            "execution_complexity": 0.0,
            "execution_focus": 1.0,
            "price_war_resilience": 0.0,
            "price_war_exposure": 0.0,
            "delivery_resilience": 0.0,
            "delivery_exposure": 0.0,
        }

    execution_load = sum(float(LEVER_LIBRARY[lever]["execution_load"]) for lever in active_levers)
    coordination_drag = 0.07 * max(0, lever_count - 2)
    execution_complexity = float(np.clip(max(0.0, execution_load - 0.10) + coordination_drag, 0.0, 0.36))
    execution_focus = float(np.clip(
        1.0 - 0.10 * max(0, lever_count - 2) - 0.18 * execution_complexity,
        0.76,
        1.0,
    ))
    price_war_resilience = float(np.clip(
        sum(float(LEVER_LIBRARY[lever]["price_war_resilience"]) for lever in active_levers),
        0.0,
        0.48,
    ))
    price_war_exposure = float(np.clip(
        sum(float(LEVER_LIBRARY[lever]["price_war_exposure"]) for lever in active_levers) + 0.03 * max(0, lever_count - 2),
        0.0,
        0.40,
    ))
    delivery_resilience = float(np.clip(
        sum(float(LEVER_LIBRARY[lever]["delivery_resilience"]) for lever in active_levers),
        0.0,
        0.52,
    ))
    delivery_exposure = float(np.clip(
        sum(float(LEVER_LIBRARY[lever]["delivery_exposure"]) for lever in active_levers) + 0.03 * max(0, lever_count - 2),
        0.0,
        0.40,
    ))
    return {
        "execution_complexity": execution_complexity,
        "execution_focus": execution_focus,
        "price_war_resilience": price_war_resilience,
        "price_war_exposure": price_war_exposure,
        "delivery_resilience": delivery_resilience,
        "delivery_exposure": delivery_exposure,
    }


def _scenario_id_for_combo_pressure(combo_id: str, pressure_id: str) -> str:
    if combo_id == BASELINE_STRATEGY_ID and pressure_id == NO_PRESSURE_ID:
        return BASELINE_SCENARIO_ID
    if combo_id == BASELINE_STRATEGY_ID and pressure_id == "price_war_pressure":
        return "price_war_stress"
    if combo_id == BASELINE_STRATEGY_ID and pressure_id == "delivery_cost_pressure":
        return "delivery_cost_shock"
    if combo_id == BASELINE_STRATEGY_ID and pressure_id == "compound_pressure":
        return "compound_pressure_baseline"
    if pressure_id == NO_PRESSURE_ID:
        return combo_id
    return f"{combo_id}__{pressure_id}"


def build_scenario_catalog() -> dict[str, dict]:
    scenarios: dict[str, dict] = {}
    for active_levers in _iter_strategy_combos():
        combo_id = _strategy_combo_id(active_levers)
        combo_label = _strategy_combo_label(active_levers)
        combo_params = _combine_strategy_params(active_levers)
        combo_profile = _derive_combo_profile(active_levers)
        active_levers_text = ", ".join(active_levers) if active_levers else "baseline"
        for pressure_id, pressure in PRESSURE_PROFILES.items():
            scenario_id = _scenario_id_for_combo_pressure(combo_id, pressure_id)
            if combo_id == BASELINE_STRATEGY_ID and pressure_id == NO_PRESSURE_ID:
                label = "Baseline 2026"
            elif pressure_id == NO_PRESSURE_ID:
                label = combo_label
            else:
                label = f"{combo_label} | {pressure['label']}"
            scenario = {
                "label": label,
                "strategy_combo_id": combo_id,
                "strategy_combo_label": combo_label,
                "pressure_profile_id": pressure_id,
                "pressure_profile_label": pressure["label"],
                "active_levers": active_levers_text,
                "lever_count": len(active_levers),
                "price_war": pressure["price_war"],
                "delivery_cost_shock": pressure["delivery_cost_shock"],
                **combo_params,
                **combo_profile,
            }
            scenarios[scenario_id] = scenario
    return scenarios


SCENARIOS: dict[str, dict] = build_scenario_catalog()
SCENARIO_ORDER = list(SCENARIOS.keys())

# ── 【全局模型参数】消费者 Logit / 价格战 / 扩张 / 会员 / 竞品 / 城市层级 ─────
# 以下常量被各 Agent 和 Model 共享，控制涌现机制的强度与阈值（非情景专属）。
#
# 消费者效用（多项 Logit）：把价格、门店密度、会员、AI、配送等转成 KFC/PH/竞品的选择概率。
# 举例：BETA_PRICE=-0.55 表示涨价会降低效用；BRAND_ALPHA["KFC"]=0.85 是肯德基品牌固有吸引力。
#
# 价格战传染：同层级 KFC 有 30% 进入价格战时，其他城市 KFC 也更易跟进；份额低于 38% 视为高危。
# 举例：成都 KFC 份额跌到 35% → 可能降价；同省三线多城跟进 → pw_signal 触发连锁反应。
#
# 扩张同伴扩散：同层级平均开店成功率 >58% 时加速扩张，<30% 时放缓（模仿成功同伴）。
# 举例：低线加盟扩张情景下，三线 peer_signal 高 → 长沙/南昌等城市 expected_new_stores 上升。
#
# 会员网络：全国会员渗透越高，membership_momentum 越大，各城 mem_pen 增长越快（边际递减）。
# 举例：membership_personalization 情景 push=0.35 → 会员渗透在 3 年内全国联动抬升。
#
# 竞品参数：麦当劳/塔斯汀/华莱士/瑞幸门店数决定竞品 archetype 与降价/促销响应强度。
# 举例：竞品 Yum 份额 >56% 且自身丢份额 → CompetitorAgent 进入 is_price_war 并下调 price_index。
#
# 城市层级扩张系数：五线 1.38、一线 0.70，低线城市开店潜力更高。
# ── Consumer utility (multinomial logit) parameters ───────────────────────────
BRAND_ALPHA = {"KFC": 0.85, "Pizza Hut": 0.42, "Competitor": 0.58}
BETA_PRICE    = -0.55   # price sensitivity: higher price → lower utility
BETA_DENSITY  =  0.38   # store accessibility: log(1 + store_count)
BETA_MEMBER   =  0.32   # loyalty programme value: membership_penetration
BETA_AI       =  0.22   # AI-driven service efficiency
BETA_DELIVERY =  0.18   # delivery convenience

# ── Price-war contagion thresholds ────────────────────────────────────────────
PW_TIER_FRACTION_ENTRY  = 0.30   # fraction of same-tier KFC in price war → trigger
PW_SHARE_AT_RISK        = 0.38   # agent's market share below this → at risk of entering price war
PW_SHARE_RECOVERY       = 0.44   # market share above this → exit price war
PW_PRICE_DROP_PER_STEP  = 0.07   # price_index decrement per step while in price war
PW_MARGIN_PENALTY_PP    = 2.8    # op_margin pp penalty while in price war

# ── Expansion peer-diffusion thresholds ──────────────────────────────────────
EXP_PEER_BOOST_THRESH   = 0.58   # avg same-tier success rate → accelerate expansion
EXP_PEER_DRAG_THRESH    = 0.30   # avg same-tier success rate → slow expansion
EXP_PEER_BOOST_Z        = 0.14
EXP_PEER_DRAG_Z         = 0.10

# ── Membership network parameters ────────────────────────────────────────────
MEM_NETWORK_GAMMA       = 0.35   # strength of national momentum multiplier
MEM_NATIONAL_TARGET_M   = 280.0  # saturation target (million active members)

# ── Explicit competitor / consumer-pool parameters ───────────────────────────
COMP_PRICE_FLOOR        = 0.72
COMP_PRICE_CUT_STEP     = 0.055
COMP_PRICE_RECOVERY     = 0.018
COMP_SHARE_THREAT       = 0.56   # Yum city share above this makes rivals defensive
COMP_SHARE_LOSS_TRIGGER = 0.012  # rival share loss pp triggering price response
COMP_PRICE_WAR_SIGNAL   = 0.24   # same-tier rival price-war fraction triggering Yum response
CURRENT_DELIVERY_MIX_ANCHOR = {
    "KFC": 0.55,        # Q1 2026 KFC delivery mix anchor from raw_competitor_market_snapshot.
    "Pizza Hut": 0.48,  # conservative company-level proxy; PH-specific delivery mix is not disclosed.
}
SELF_DELIVERY_CONTROL_BASE = {"KFC": 0.78, "Pizza Hut": 0.58}
LOCAL_VALUE_TIERS = {"三线", "四线", "五线"}
MAJOR_CITY_TIERS = {"一线", "新一线", "二线"}

# ── City-tier expansion multiplier ───────────────────────────────────────────
TIER_EXP_MULT = {"一线": 0.70, "新一线": 0.92, "二线": 1.05,
                 "三线": 1.18, "四线": 1.28, "五线": 1.38}


# ═══════════════════════════════════════════════════════════════════════════════
# 【智能体 1/4】GovernmentAgent — 政府监管（全模型仅 1 个）
# ═══════════════════════════════════════════════════════════════════════════════
# 每年第一步运行，向 model.policy_env 发布宏观政策环境，所有城市 agent 只读不改。
# 举例：delivery_cost_shock 情景在第 2 年起 delivery_cap_on=True，模拟外卖佣金监管；
#       每步 5% 概率触发食品安全整顿 → food_safety_burden 上升，压缩各城经营利润率。

class GovernmentAgent(Agent):
    """
    Single macro-policy agent.  Activates before city agents each step.
    Publishes `model.policy_env` dict for city agents to read.
    """

    def __init__(self, model: "YumChinaABM") -> None:
        super().__init__(model)
        self.wage_index         = 1.00   # cumulative labour-cost factor
        self.delivery_cap_on    = False  # True → meituan/ele commission regulated
        self.food_safety_burden = 0.00   # 0-1 extra compliance cost

    def step(self) -> None:
        rng = self.model.rng
        scenario = self.model.scenario_params
        step_idx = self.model.current_step

        # Minimum-wage growth (structurally rising + stochastic shock)
        base_wage_growth = 0.042 + 0.007 * step_idx
        self.wage_index *= (1.0 + base_wage_growth + rng.normal(0.0, 0.012))

        # Delivery regulation triggered by scenario
        if scenario["delivery_cost_shock"] > 0.5 and step_idx >= 1:
            self.delivery_cap_on = True

        # Rare food-safety crackdown event (5% per step)
        if rng.random() < 0.05:
            self.food_safety_burden = float(rng.uniform(0.02, 0.07))
        else:
            self.food_safety_burden *= 0.65  # decay if no new event

        self.model.policy_env = {
            "wage_index":           self.wage_index,
            "delivery_cap_on":      self.delivery_cap_on,
            "food_safety_burden":   self.food_safety_burden,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 【智能体 2/4】ConsumerPoolAgent — 城市消费者池（200 城各 1 个）
# ═══════════════════════════════════════════════════════════════════════════════
# 不代表单个顾客，而是整城的聚合需求：价格敏感度、信任度、消费场景 persona、需求压力。
# 与 CityBrandAgent / CompetitorAgent 通过多项 Logit 争夺市场份额；观察双方行动后更新信任。
# 举例：上海 persona 偏 urban_efficiency → 对自营配送、AI 效率更敏感；
#       竞品降价后 post_response_feedback 提高 price_sensitivity，Yum 份额再分配。

class ConsumerPoolAgent(Agent):
    """
    Shared consumer-resource pool in one city.

    It does not represent one individual diner. It represents a city's aggregate
    price sensitivity, trust, and demand pressure. Yum and competitor agents
    compete for this pool through the multinomial-logit market-share step.
    """

    def __init__(self, model: "YumChinaABM", row: pd.Series) -> None:
        super().__init__(model)
        self.city      = str(row["city"])
        self.province  = str(row["province"])
        self.city_tier = str(row["city_tier"])

        self.population_m   = float(row.get("city_population_m", 1.0))
        self.gdp_per_capita = float(row.get("city_gdp_per_capita_cny_2024", 50_000.0))
        self.demand_index   = float(row.get("demand_index_0_1", 0.5))
        self.comp_pressure  = float(row.get("competition_pressure_0_1", 0.3))
        self.risk_score     = float(row.get("risk_score_0_1", 0.3))
        self.plps_anchor    = float(row.get("plps_city_mean_0_1", 0.55))

        income_rel = np.clip((self.gdp_per_capita - 45_000.0) / 110_000.0, -0.35, 0.65)
        lower_tier = self.city_tier in LOCAL_VALUE_TIERS
        major_tier = self.city_tier in MAJOR_CITY_TIERS
        delivery_anchor = float(np.clip(max(float(row.get("delivery_sales_mix_pct", 30.0)) / 100.0, 0.42), 0.30, 0.65))
        member_pen = float(np.clip(row.get("city_active_member_penetration_proxy", 0.10), 0.0, 0.80))
        persona_raw = {
            "urban_efficiency": np.clip(
                0.18 + 0.20 * float(major_tier) + 0.20 * delivery_anchor + 0.08 * member_pen,
                0.08, 0.46,
            ),
            "student_value": np.clip(
                0.18 + 0.20 * self.comp_pressure + 0.08 * float(not major_tier) + 0.04 * (1.0 - self.demand_index),
                0.10, 0.42,
            ),
            "family_weekend": np.clip(
                0.16 + 0.12 * float(major_tier) + 0.08 * self.demand_index - 0.06 * self.comp_pressure,
                0.08, 0.34,
            ),
            "small_town_explorer": np.clip(
                0.10 + 0.30 * float(lower_tier) + 0.10 * (1.0 - income_rel) + 0.08 * self.demand_index,
                0.06, 0.42,
            ),
        }
        persona_total = float(sum(persona_raw.values()))
        self.urban_efficiency_share = float(persona_raw["urban_efficiency"] / persona_total)
        self.student_value_share = float(persona_raw["student_value"] / persona_total)
        self.family_weekend_share = float(persona_raw["family_weekend"] / persona_total)
        self.small_town_explorer_share = float(persona_raw["small_town_explorer"] / persona_total)
        self.dominant_persona = max(
            {
                "urban_efficiency": self.urban_efficiency_share,
                "student_value": self.student_value_share,
                "family_weekend": self.family_weekend_share,
                "small_town_explorer": self.small_town_explorer_share,
            },
            key=lambda k: {
                "urban_efficiency": self.urban_efficiency_share,
                "student_value": self.student_value_share,
                "family_weekend": self.family_weekend_share,
                "small_town_explorer": self.small_town_explorer_share,
            }[k],
        )
        lower_tier_extra = 0.08 if lower_tier else 0.0
        self.base_price_sensitivity = float(np.clip(
            0.92 + 0.22 * (1.0 - self.demand_index) + 0.18 * self.comp_pressure
            - 0.10 * income_rel + lower_tier_extra
            + 0.15 * self.student_value_share + 0.10 * self.small_town_explorer_share
            - 0.07 * self.urban_efficiency_share - 0.04 * self.family_weekend_share,
            0.76, 1.38,
        ))
        self.price_sensitivity = self.base_price_sensitivity
        self.quality_sensitivity = float(np.clip(
            0.78 + 0.38 * self.demand_index
            + 0.07 * self.family_weekend_share + 0.05 * self.urban_efficiency_share
            - 0.04 * self.student_value_share,
            0.60, 1.22,
        ))
        self.trust_index = float(np.clip(
            0.46 + 0.34 * self.plps_anchor - 0.10 * self.risk_score
            + 0.04 * self.urban_efficiency_share + 0.03 * self.family_weekend_share
            - 0.03 * self.student_value_share,
            0.30, 0.88,
        ))
        self.demand_pressure = float(np.clip(
            0.86 + 0.30 * self.demand_index
            + 0.05 * self.urban_efficiency_share + 0.04 * self.small_town_explorer_share,
            0.72, 1.34,
        ))

        self.yum_share = 0.0
        self.competitor_share = 0.0
        self._prev_yum_share = 0.0
        self._prev_competitor_share = 0.0
        self._step_start_yum_share = 0.0
        self._step_start_competitor_share = 0.0
        self.last_yum_share_delta = 0.0
        self.last_competitor_share_delta = 0.0
        self.last_trust_delta = 0.0

    def begin_step(self) -> None:
        self._step_start_yum_share = self.yum_share
        self._step_start_competitor_share = self.competitor_share
        self.last_yum_share_delta = 0.0
        self.last_competitor_share_delta = 0.0
        self.last_trust_delta = 0.0

    def step(self) -> None:
        rng = self.model.rng
        pol = self.model.policy_env
        city_agents = self.model._city_lookup.get(self.city, [])
        comp = self.model._competitor_lookup.get(self.city)

        if city_agents:
            avg_plps = float(np.mean([
                (a.point_score + a.line_score + a.plane_score + a.solid_score) / 4.0
                for a in city_agents
            ]))
            avg_mem = float(np.mean([a.mem_pen for a in city_agents]))
            yum_price_war = float(np.mean([a.is_price_war for a in city_agents]))
            avg_yum_price = float(np.mean([a.price_index for a in city_agents]))
            avg_delivery_control = float(np.mean([getattr(a, "delivery_control_index", 0.50) for a in city_agents]))
            avg_owned_delivery_mix = float(np.mean([getattr(a, "owned_delivery_mix", 0.20) for a in city_agents]))
        else:
            avg_plps, avg_mem, yum_price_war, avg_yum_price = self.plps_anchor, 0.10, 0.0, 1.0
            avg_delivery_control, avg_owned_delivery_mix = 0.50, 0.20

        comp_price_war = float(comp.is_price_war) if comp is not None else 0.0
        comp_discount = max(0.0, 0.94 - float(comp.price_index)) if comp is not None else 0.0
        price_war_intensity = 0.55 * yum_price_war + 0.45 * comp_price_war
        wage_stress = max(0.0, float(pol["wage_index"]) - 1.0)

        trust_delta = (
            0.020 * (avg_plps - 0.55)
            + 0.018 * avg_mem
            + 0.014 * (avg_delivery_control - 0.50)
            + 0.008 * avg_owned_delivery_mix
            - 0.055 * float(pol["food_safety_burden"])
            - 0.020 * price_war_intensity
            - 0.006 * comp_discount
            + rng.normal(0.0, 0.006)
        )
        self.trust_index = float(np.clip(self.trust_index + trust_delta, 0.22, 0.95))

        self.price_sensitivity = float(np.clip(
            self.base_price_sensitivity
            + 0.18 * wage_stress
            + 0.18 * price_war_intensity
            - 0.10 * (self.trust_index - 0.55)
            - 0.045 * (avg_delivery_control - 0.55)
            - 0.04 * (avg_yum_price - 1.0),
            0.70, 1.55,
        ))
        self.quality_sensitivity = float(np.clip(
            0.70 + 0.42 * self.demand_index + 0.18 * self.trust_index,
            0.60, 1.35,
        ))
        self.demand_pressure = float(np.clip(
            0.84 + 0.34 * self.demand_index + 0.16 * (self.trust_index - 0.50)
            + 0.035 * avg_delivery_control
            + 0.020 * self.urban_efficiency_share
            + 0.018 * self.small_town_explorer_share
            - 0.08 * wage_stress - 0.035 * price_war_intensity,
            0.68, 1.36,
        ))

    def post_response_feedback(self) -> None:
        """Consumers update after observing Yum and rival actions in this year."""
        rng = self.model.rng
        pol = self.model.policy_env
        city_agents = self.model._city_lookup.get(self.city, [])
        comp = self.model._competitor_lookup.get(self.city)

        if city_agents:
            avg_plps = float(np.mean([
                (a.point_score + a.line_score + a.plane_score + a.solid_score) / 4.0
                for a in city_agents
            ]))
            avg_mem = float(np.mean([a.mem_pen for a in city_agents]))
            avg_ai = float(np.mean([a.ai_cap for a in city_agents]))
            yum_price_war = float(np.mean([a.is_price_war for a in city_agents]))
            avg_yum_price = float(np.mean([a.price_index for a in city_agents]))
            avg_delivery_control = float(np.mean([getattr(a, "delivery_control_index", 0.50) for a in city_agents]))
            avg_owned_delivery_mix = float(np.mean([getattr(a, "owned_delivery_mix", 0.20) for a in city_agents]))
        else:
            avg_plps, avg_mem, avg_ai, yum_price_war, avg_yum_price = self.plps_anchor, 0.10, 0.45, 0.0, 1.0
            avg_delivery_control, avg_owned_delivery_mix = 0.50, 0.20

        comp_price_war = float(comp.is_price_war) if comp is not None else 0.0
        comp_discount = max(0.0, 0.94 - float(comp.price_index)) if comp is not None else 0.0
        price_war_intensity = 0.55 * yum_price_war + 0.45 * comp_price_war
        wage_stress = max(0.0, float(pol["wage_index"]) - 1.0)
        yum_delta = self.yum_share - self._step_start_yum_share
        competitor_delta = self.competitor_share - self._step_start_competitor_share
        self.last_yum_share_delta = float(yum_delta)
        self.last_competitor_share_delta = float(competitor_delta)

        trust_delta = (
            0.026 * (avg_plps - 0.50)
            + 0.038 * (avg_mem - 0.10)
            + 0.026 * (avg_ai - 0.42)
            + 0.018 * (avg_delivery_control - 0.50)
            + 0.010 * avg_owned_delivery_mix
            + 0.018 * max(yum_delta, 0.0)
            - 0.070 * float(pol["food_safety_burden"])
            - 0.036 * price_war_intensity
            - 0.013 * comp_discount
            - 0.008 * max(-yum_delta, 0.0)
            + rng.normal(0.0, 0.004)
        )
        self.last_trust_delta = float(trust_delta)
        self.trust_index = float(np.clip(self.trust_index + trust_delta, 0.22, 0.95))

        self.price_sensitivity = float(np.clip(
            self.base_price_sensitivity
            + 0.20 * wage_stress
            + 0.21 * price_war_intensity
            + 0.28 * comp_discount
            - 0.13 * (self.trust_index - 0.55)
            - 0.070 * (avg_ai - 0.45)
            - 0.060 * (avg_delivery_control - 0.55)
            - 0.055 * (avg_mem - 0.12)
            - 0.035 * (avg_yum_price - 1.0),
            0.70, 1.60,
        ))
        self.quality_sensitivity = float(np.clip(
            0.68 + 0.40 * self.demand_index + 0.20 * self.trust_index + 0.08 * avg_ai,
            0.60, 1.38,
        ))
        self.demand_pressure = float(np.clip(
            0.82 + 0.32 * self.demand_index + 0.20 * (self.trust_index - 0.50)
            + 0.050 * avg_ai + 0.040 * avg_mem
            + 0.040 * avg_delivery_control
            + 0.016 * self.urban_efficiency_share
            + 0.016 * self.small_town_explorer_share
            - 0.085 * wage_stress - 0.045 * price_war_intensity,
            0.66, 1.38,
        ))

    def yum_utility_adjustment(self, ag: "CityBrandAgent") -> float:
        plps = (ag.point_score + ag.line_score + ag.plane_score + ag.solid_score) / 4.0
        delivery_control = float(getattr(ag, "delivery_control_index", 0.50))
        owned_delivery_mix = float(getattr(ag, "owned_delivery_mix", 0.20))
        return (
            (self.price_sensitivity - 1.0) * BETA_PRICE * ag.price_index
            + 0.20 * self.trust_index * (plps - 0.50)
            + 0.11 * self.quality_sensitivity * (ag.line_score - 0.50)
            + 0.08 * self.demand_pressure * (ag.demand_index - 0.50)
            + 0.075 * self.urban_efficiency_share * delivery_control
            + 0.055 * self.small_town_explorer_share * ag.mem_pen
            + 0.050 * self.family_weekend_share * self.trust_index
            + 0.045 * owned_delivery_mix
            - 0.060 * self.student_value_share * max(ag.price_index - 0.95, 0.0)
        )

    def competitor_utility_adjustment(self, comp: "CompetitorAgent") -> float:
        global_qsr = float(getattr(comp, "global_qsr_pressure", 0.0))
        local_value = float(getattr(comp, "local_value_pressure", 0.0))
        coffee_snack = float(getattr(comp, "coffee_snack_pressure", 0.0))
        discount = max(0.0, 0.98 - float(comp.price_index))
        return (
            (self.price_sensitivity - 1.0) * BETA_PRICE * comp.price_index
            + 0.16 * self.quality_sensitivity * (comp.service_quality - 0.50)
            + 0.14 * comp.promotion_intensity
            + 0.070 * local_value * self.student_value_share * self.price_sensitivity
            + 0.065 * coffee_snack * self.urban_efficiency_share
            + 0.045 * global_qsr * self.family_weekend_share * self.quality_sensitivity
            + 0.030 * local_value * discount
            - 0.08 * self.trust_index
        )

    def update_market_state(self, yum_share: float, competitor_share: float) -> None:
        self._prev_yum_share = self.yum_share
        self._prev_competitor_share = self.competitor_share
        self.yum_share = float(yum_share)
        self.competitor_share = float(competitor_share)


# ═══════════════════════════════════════════════════════════════════════════════
# 【智能体 3/4】CompetitorAgent — 城市竞品聚合体（200 城各 1 个）
# ═══════════════════════════════════════════════════════════════════════════════
# 把麦当劳/塔斯汀/华莱士/瑞幸门店证据合成三类压力：连锁 QSR / 本地性价比 / 咖啡小吃。
# 根据 Yum 份额、丢份额幅度、同层级价格战信号，内生决定降价、促销、门店扩张。
# 举例：杭州 Yum 份额 62% 且竞品丢 1.2pp → entry_score 超阈值 → 降价并加大 promotion_intensity。

class CompetitorAgent(Agent):
    """
    Aggregate rival QSR competitor in one city.

    The agent turns static competitor-store evidence into behavior: it can cut
    prices, raise promotion intensity, recover price discipline, and expand.
    """

    def __init__(self, model: "YumChinaABM", row: pd.Series, sp: dict) -> None:
        super().__init__(model)
        self.city      = str(row["city"])
        self.province  = str(row["province"])
        self.city_tier = str(row["city_tier"])
        self.sp        = sp

        self.population_m  = float(row.get("city_population_m", 1.0))
        self.demand_index  = float(row.get("demand_index_0_1", 0.5))
        self.comp_pressure = float(row.get("competition_pressure_0_1", 0.3))

        self.mcdonalds_store_count = float(row.get("competitive_mcdonalds_store_count", 0.0))
        self.tastien_store_count = float(row.get("competitive_tastien_store_count", 0.0))
        self.wallace_store_count = float(row.get("competitive_wallace_store_count", 0.0))
        raw_luckin = float(row.get("competitive_luckin_store_count", 0.0))
        coffee_base = 42.0 if self.city_tier in {"一线", "新一线"} else 24.0 if self.city_tier == "二线" else 12.0
        self.luckin_proxy_store_count = float(max(
            raw_luckin,
            coffee_base * (0.55 + 0.80 * self.demand_index + 0.45 * self.comp_pressure),
        ))
        competitor_total = (
            self.mcdonalds_store_count
            + self.tastien_store_count
            + self.wallace_store_count
            + self.luckin_proxy_store_count
            + 1.0
        )
        self.global_qsr_pressure = float(np.clip(self.mcdonalds_store_count / competitor_total, 0.0, 1.0))
        self.local_value_pressure = float(np.clip(
            (0.75 * self.tastien_store_count + self.wallace_store_count) / competitor_total,
            0.0, 1.0,
        ))
        self.coffee_snack_pressure = float(np.clip(self.luckin_proxy_store_count / competitor_total, 0.0, 1.0))
        pressure_sum = max(
            self.global_qsr_pressure + self.local_value_pressure + self.coffee_snack_pressure,
            1e-6,
        )
        self.global_qsr_pressure /= pressure_sum
        self.local_value_pressure /= pressure_sum
        self.coffee_snack_pressure /= pressure_sum
        self.dominant_competitor_archetype = max(
            {
                "scaled_qsr": self.global_qsr_pressure,
                "local_value_franchise": self.local_value_pressure,
                "digital_coffee_snack": self.coffee_snack_pressure,
            },
            key=lambda k: {
                "scaled_qsr": self.global_qsr_pressure,
                "local_value_franchise": self.local_value_pressure,
                "digital_coffee_snack": self.coffee_snack_pressure,
            }[k],
        )
        self.store_count = float(max(
            1.0,
            self.mcdonalds_store_count
            + 0.55 * self.tastien_store_count
            + 0.45 * self.wallace_store_count
            + 0.28 * self.luckin_proxy_store_count
        ))
        lower_tier_discount = 0.035 if self.city_tier in {"三线", "四线", "五线"} else 0.0
        self.target_price_index = float(np.clip(
            0.99
            - 0.050 * self.comp_pressure
            - 0.040 * self.local_value_pressure
            - 0.015 * self.coffee_snack_pressure
            - 0.040 * self.sp["price_war"]
            - lower_tier_discount,
            0.80, 1.03,
        ))
        self.price_index = self.target_price_index
        self.service_quality = float(np.clip(
            0.42 + 0.18 * self.comp_pressure + 0.20 * self.demand_index
            + 0.12 * self.global_qsr_pressure + 0.08 * self.coffee_snack_pressure
            - 0.05 * self.local_value_pressure,
            0.28, 0.86,
        ))
        self.base_promotion_intensity = float(np.clip(
            0.04 + 0.12 * self.comp_pressure
            + 0.10 * self.local_value_pressure + 0.08 * self.coffee_snack_pressure,
            0.02, 0.52,
        ))
        self.promotion_intensity = self.base_promotion_intensity

        self.market_share = 0.0
        self._prev_market_share = 0.0
        self.is_price_war = False
        self.price_cut_steps = 0
        self.last_share_loss = 0.0

    def utility(self) -> float:
        return (
            BRAND_ALPHA["Competitor"]
            + BETA_PRICE * self.price_index
            + BETA_DENSITY * np.log1p(self.store_count)
            + 0.18 * self.service_quality
            + 0.22 * self.promotion_intensity
            + 0.08 * self.global_qsr_pressure
            + 0.10 * self.local_value_pressure
            + 0.09 * self.coffee_snack_pressure
        )

    def step(self) -> None:
        rng = self.model.rng
        city_agents = self.model._city_lookup.get(self.city, [])
        yum_share = float(sum(a.market_share for a in city_agents))
        share_loss = max(0.0, self._prev_market_share - self.market_share)
        self.last_share_loss = share_loss

        tier_signal = self.model.competitor_price_war_signal.get(self.city_tier, 0.0)
        scenario_stress = self.sp["price_war"] > 0.5
        yum_threat = max(0.0, yum_share - COMP_SHARE_THREAT)
        strategic_yum_threat = float(yum_share > 0.62) * (
            0.12 * self.sp["membership_push"]
            + 0.08 * self.sp["ai_investment"]
            + 0.08 * self.sp["lower_tier_push"]
        )
        entry_score = (
            0.52 * float(scenario_stress)
            + 1.35 * yum_threat
            + strategic_yum_threat
            + 8.00 * max(0.0, share_loss - COMP_SHARE_LOSS_TRIGGER)
            + 0.28 * self.comp_pressure
            + 0.10 * self.local_value_pressure
            + 0.04 * self.coffee_snack_pressure
            - 0.08 * self.global_qsr_pressure
            + 0.18 * tier_signal
            + rng.normal(0.0, 0.04)
        )

        if not self.is_price_war and entry_score > 0.64:
            self.is_price_war = True
            self.price_cut_steps = 0
        elif self.is_price_war and not scenario_stress:
            recovered = self.market_share > self._prev_market_share + 0.010 or yum_share < 0.52
            if recovered and self.price_cut_steps >= 1 and tier_signal < 0.18:
                self.is_price_war = False
                self.price_cut_steps = 0

        if self.is_price_war:
            self.price_index = float(max(COMP_PRICE_FLOOR, self.price_index - COMP_PRICE_CUT_STEP))
            self.promotion_intensity = float(min(0.70, self.promotion_intensity + 0.075))
            self.price_cut_steps += 1
        else:
            self.price_index = float(self.price_index + COMP_PRICE_RECOVERY * (self.target_price_index - self.price_index))
            promo_decay = 0.026 * (1.0 - 0.45 * self.coffee_snack_pressure)
            self.promotion_intensity = float(max(self.base_promotion_intensity * 0.82, self.promotion_intensity - promo_decay))

        growth_pull = (
            0.012 * (self.market_share - 0.36)
            + 0.010 * self.demand_index
            + 0.006 * self.local_value_pressure
            + 0.004 * self.coffee_snack_pressure
            - 0.007 * float(self.is_price_war)
        )
        self.store_count = float(max(1.0, self.store_count * (1.0 + np.clip(growth_pull, -0.018, 0.028))))
        self._prev_market_share = self.market_share


# ═══════════════════════════════════════════════════════════════════════════════
# 【智能体 4/4】CityBrandAgent — 城市×品牌经营体（400 = 200 城 × KFC/PH）
# ═══════════════════════════════════════════════════════════════════════════════
# 核心决策主体：读 PLPS 评分、情景杠杆、竞品与消费者状态，更新 AI/会员/价格/扩张/收入/利润率。
# market_share 由 Model 的 Logit 分配，本 agent 不自行“指定份额”，体现涌现竞争。
# 举例：深圳 KFC 在 combined_bi_strategy 下 AI↑、会员↑、同层级扩张信号强 → 多开 2 家店、收入增速高于 baseline。

class CityBrandAgent(Agent):
    """
    One brand (KFC or Pizza Hut) presence in one city.

    True interactions (set by model before agent.step() is called):
      · self.market_share          — computed by model via consumer utility logit
      · model.price_war_signal     — fraction of same-tier KFC agents in price war
      · model.expansion_signal     — avg same-tier last-step success rate
      · model.membership_momentum  — national active/registered ratio
      · model.policy_env           — government wage / delivery / food-safety state
    """

    def __init__(self, model: "YumChinaABM", row: pd.Series, sp: dict) -> None:
        super().__init__(model)

        # Identity (immutable)
        self.city      = str(row["city"])
        self.province  = str(row["province"])
        self.brand     = str(row["brand"])
        self.city_tier = str(row["city_tier"])
        self.sp        = sp  # scenario parameter dict

        # City characteristics (immutable)
        self.population_m   = float(row.get("city_population_m", 1.0))
        self.gdp_per_capita = float(row.get("city_gdp_per_capita_cny_2024", 50_000.0))
        self.tier_mult      = TIER_EXP_MULT.get(self.city_tier, 1.0)
        self.brand_scale    = 1.55 if self.brand == "KFC" else 0.72

        # PLPS foundation scores (static)
        self.point_score    = float(row.get("point_unit_economics_score_0_1", 0.5))
        self.line_score     = float(row.get("line_operation_score_0_1",  0.5))
        self.plane_score    = float(row.get("plane_platform_score_0_1",  0.5))
        self.solid_score    = float(row.get("solid_ecosystem_score_0_1", 0.5))
        self.exp_score      = float(row.get("expansion_priority_score_0_1", 0.5))
        self.risk_score     = float(row.get("risk_score_0_1", 0.3))
        self.demand_index   = float(row.get("demand_index_0_1", 0.5))

        # Static evidence used to seed the explicit city CompetitorAgent.
        self.competitor_stores = int(
            row.get("competitive_mcdonalds_store_count", 0)
            + row.get("competitive_tastien_store_count", 0) * 0.5
            + row.get("competitive_wallace_store_count", 0) * 0.4
            + row.get("competitive_luckin_store_count", 0) * 0.15
        )

        # Dynamic state (mutable, updated each step)
        self.store_count   = float(row.get("calibrated_city_store_count", 1.0))
        self.revenue_10k   = float(row.get("calibrated_city_revenue_10k_cny", 100.0))
        self.base_rev_10k  = float(row.get("estimated_store_revenue_cny_m_annual", 5.0)) * 100.0
        self.ai_cap        = float(row.get("ai_readiness_0_1", 0.5))
        self.price_index   = 1.00   # 1.0 = baseline price; drops in price war
        self.mem_pen       = float(row.get("city_active_member_penetration_proxy", 0.10))
        self.reported_delivery_mix = float(row.get("delivery_sales_mix_pct", 30.0)) / 100.0
        delivery_anchor = CURRENT_DELIVERY_MIX_ANCHOR.get(self.brand, self.reported_delivery_mix)
        anchor_weight = 0.92 if self.brand == "KFC" else 0.86
        self.delivery_mix  = float(np.clip(max(self.reported_delivery_mix, delivery_anchor * anchor_weight), 0.18, 0.66))
        base_delivery_control = SELF_DELIVERY_CONTROL_BASE.get(self.brand, 0.55)
        self.self_delivery_control = float(np.clip(
            base_delivery_control
            + 0.08 * (self.line_score - 0.55)
            + 0.05 * (self.solid_score - 0.55)
            + 0.04 * (self.plane_score - 0.55),
            0.35, 0.92,
        ))
        self.delivery_control_index = float(np.clip(
            self.self_delivery_control * (0.62 + 0.38 * self.delivery_mix) + 0.08 * self.ai_cap,
            0.30, 0.96,
        ))
        self.owned_delivery_mix = float(np.clip(self.delivery_mix * self.delivery_control_index, 0.0, 0.62))
        self.comp_pressure = float(row.get("competition_pressure_0_1", 0.30))

        # Competition state
        self.market_share        = 0.0   # assigned by model._compute_market_shares()
        self._prev_market_share  = 0.0   # initialized after first compute
        self.is_price_war        = False
        self.price_war_steps     = 0
        self.last_success_rate   = self.exp_score  # feeds expansion_signal next step

        # Output fields
        self.op_margin_pct        = 9.0
        self.op_profit_10k        = 0.0
        self.expected_new_stores  = 0.0
        self.store_success_prob   = self.exp_score
        self.revenue_growth_pct   = 0.0

    # ── Consumer utility for this agent (used by model._compute_market_shares) ──
    def utility(self) -> float:
        return (
            BRAND_ALPHA[self.brand]
            + BETA_PRICE    * self.price_index
            + BETA_DENSITY  * np.log1p(self.store_count)
            + BETA_MEMBER   * self.mem_pen
            + BETA_AI       * self.ai_cap
            + BETA_DELIVERY * (0.55 * self.delivery_mix + 0.45 * self.delivery_control_index)
        )

    # ── Main update logic ──────────────────────────────────────────────────────
    def step(self) -> None:
        sp    = self.sp
        rng   = self.model.rng
        pol   = self.model.policy_env
        is_ph  = self.brand == "Pizza Hut"
        is_kfc = not is_ph
        deal_boost = sp["pizza_hut_deal"] * float(is_ph)
        delivery_upgrade = float(sp.get("delivery_control_push", 0.0))
        bi_synergy = sp["ai_investment"] * (
            0.45 * sp["membership_push"]
            + 0.25 * sp["lower_tier_push"]
            + 0.30 * delivery_upgrade
        )
        execution_focus = float(sp.get("execution_focus", 1.0))
        execution_complexity = float(sp.get("execution_complexity", 0.0))
        focus_penalty = max(0.0, 1.0 - execution_focus)
        price_war_resilience = float(sp.get("price_war_resilience", 0.0))
        price_war_exposure = float(sp.get("price_war_exposure", 0.0))
        delivery_resilience = float(sp.get("delivery_resilience", 0.0))
        delivery_exposure = float(sp.get("delivery_exposure", 0.0))
        competitor = self.model._competitor_lookup.get(self.city)
        consumer = self.model._consumer_lookup.get(self.city)
        comp_is_price_war = bool(competitor.is_price_war) if competitor is not None else False
        comp_price_gap = max(0.0, 0.94 - float(competitor.price_index)) if competitor is not None else 0.0
        comp_promo = float(competitor.promotion_intensity) if competitor is not None else 0.0
        comp_share = float(competitor.market_share) if competitor is not None else self.comp_pressure
        comp_global_qsr = float(getattr(competitor, "global_qsr_pressure", 0.0)) if competitor is not None else 0.0
        comp_local_value = float(getattr(competitor, "local_value_pressure", 0.0)) if competitor is not None else 0.0
        comp_coffee_snack = float(getattr(competitor, "coffee_snack_pressure", 0.0)) if competitor is not None else 0.0
        consumer_demand = float(consumer.demand_pressure) if consumer is not None else 1.0
        consumer_trust = float(consumer.trust_index) if consumer is not None else 0.55

        # ── 1. AI 能力学习：外卖数字化体量 + 情景 AI 投入 → ai_cap 逐年累积 ─────
        digital_vol = max(self.store_count, 1.0) * (self.delivery_mix + 0.20 + 0.22 * self.delivery_control_index)
        ai_delta = (
            0.010 * np.log1p(digital_vol) * (1.0 - self.ai_cap)
            + sp["ai_investment"] * 0.055 * execution_focus * (1.0 - self.ai_cap)
            - 0.016 * self.ai_cap
            - 0.006 * focus_penalty
            + rng.normal(0.0, 0.007)
        )
        self.ai_cap = float(np.clip(self.ai_cap + ai_delta, 0.0, 1.0))
        delivery_upgrade_effect = delivery_upgrade * execution_focus
        self.delivery_mix = float(np.clip(
            self.delivery_mix
            + 0.020 * delivery_upgrade_effect * (1.0 - self.delivery_mix)
            + 0.006 * self.ai_cap
            + 0.004 * (consumer_trust - 0.55)
            - 0.010 * sp["delivery_cost_shock"] * (1.0 - 0.55 * (delivery_resilience + 0.55 * delivery_upgrade_effect))
            - 0.004 * focus_penalty
            + rng.normal(0.0, 0.003),
            0.18,
            0.72,
        ))
        self.self_delivery_control = float(np.clip(
            self.self_delivery_control
            + 0.045 * delivery_upgrade_effect * (1.0 - self.self_delivery_control)
            + 0.010 * self.ai_cap
            + 0.008 * self.line_score
            + 0.006 * deal_boost
            - 0.008 * focus_penalty
            + rng.normal(0.0, 0.003),
            0.35,
            0.95,
        ))
        self.delivery_control_index = float(np.clip(
            self.self_delivery_control * (0.62 + 0.38 * self.delivery_mix)
            + 0.08 * self.ai_cap
            + 0.035 * sp["ai_investment"] * self.line_score
            + 0.060 * delivery_upgrade_effect * self.line_score,
            0.30,
            0.96,
        ))
        self.owned_delivery_mix = float(np.clip(
            self.delivery_mix * (0.74 * self.delivery_control_index + 0.26 * self.self_delivery_control),
            0.0,
            0.72,
        ))

        # ── 2. 会员渗透：全国 momentum + 情景 push → mem_pen 网络效应扩散 ───────
        nat_mom     = float(np.tanh(self.model.membership_momentum * MEM_NETWORK_GAMMA))
        free_cap    = max(0.0, 1.0 - self.mem_pen)
        mem_growth  = (
            0.012
            + 0.040 * sp["membership_push"] * execution_focus * free_cap
            + 0.022 * nat_mom * free_cap
            + 0.008 * self.plane_score
            + 0.010 * delivery_upgrade_effect * consumer_trust * free_cap
            + 0.012 * deal_boost * execution_focus
            - 0.004 * focus_penalty
            + rng.normal(0.0, 0.004)
        )
        self.mem_pen = float(np.clip(self.mem_pen + mem_growth, 0.0, 0.95))

        # ── 3. 价格战传染：同层级信号 / 竞品降价 / 自身丢份额 → is_price_war ───
        pw_signal = self.model.price_war_signal.get(self.city_tier, 0.0)
        competitor_pw_signal = self.model.competitor_price_war_signal.get(self.city_tier, 0.0)
        share_loss = max(0.0, self._prev_market_share - self.market_share)
        risk_threshold = PW_SHARE_AT_RISK if is_kfc else 0.155
        recovery_threshold = PW_SHARE_RECOVERY if is_kfc else 0.185
        local_competitor_attack = (
            (comp_is_price_war or comp_price_gap > 0.035)
            and (share_loss > 0.006 or self.market_share < risk_threshold)
        )

        # Entry: scenario mandates price war OR enough same-tier peers are in it
        # AND this agent's market share is already under pressure. A local
        # competitor price cut can also trigger a Yum response without being
        # hard-coded in the scenario.
        if (sp["price_war"] > 0.5 or pw_signal > PW_TIER_FRACTION_ENTRY
                or competitor_pw_signal > COMP_PRICE_WAR_SIGNAL or local_competitor_attack):
            if (self.market_share < risk_threshold or share_loss > 0.006) and not self.is_price_war:
                self.is_price_war = True

        # Exit: market share recovers
        if self.is_price_war and self.market_share > recovery_threshold and not comp_is_price_war:
            self.is_price_war    = False
            self.price_war_steps = 0

        # Update price index
        if self.is_price_war:
            self.price_index     = max(0.75, self.price_index - PW_PRICE_DROP_PER_STEP)
            self.price_war_steps += 1
        else:
            # Slow mean-reversion back to 1.0 (AI can sustain value positioning)
            ai_anchor  = 1.0 + 0.03 * self.ai_cap * sp["ai_investment"]
            self.price_index = float(min(ai_anchor, self.price_index + 0.018 * (ai_anchor - self.price_index)))

        # ── 4. 扩张决策：PLPS logistic 成功率 × 同伴扩散 × 城市层级系数 ─────────
        peer_signal = self.model.expansion_signal.get(self.city_tier, self.exp_score)
        tier_push   = self.tier_mult * (1.0 + sp["lower_tier_push"] * (self.tier_mult - 1.0))

        # Logistic success-probability (PLPS-scored, competition-penalised)
        dynamic_comp_pressure = float(np.clip(
            self.comp_pressure * (
                0.70 + 0.54 * comp_share + 0.32 * comp_promo
                + 0.20 * comp_local_value + 0.12 * comp_coffee_snack + 0.08 * comp_global_qsr
            )
            + 0.60 * comp_price_gap,
            0.0, 1.35,
        ))
        z = (
            -1.22
            + 2.12 * self.exp_score
            + 0.82 * self.point_score
            + 0.72 * self.line_score
            + 0.62 * self.plane_score
            + 0.40 * self.solid_score
            + 0.78 * self.ai_cap
            + 0.16 * sp["membership_push"]
            + 0.35 * bi_synergy
            + 0.20 * deal_boost
            + 0.20 * (consumer_trust - 0.50)
            + 0.18 * self.delivery_control_index
            + 0.10 * self.owned_delivery_mix
            + 0.12 * delivery_upgrade_effect
            + 0.36 * sp["price_war"] * price_war_resilience
            - 0.48 * sp["price_war"] * price_war_exposure
            + 0.30 * sp["delivery_cost_shock"] * delivery_resilience
            - 0.40 * sp["delivery_cost_shock"] * delivery_exposure
            - 0.24 * focus_penalty
            - 0.20 * execution_complexity
            - 1.52 * dynamic_comp_pressure * (1.0 + 0.18 * sp["price_war"])
            - 0.92 * self.risk_score
            - 0.16 * sp["delivery_cost_shock"]
        )
        # Peer-diffusion modification (Interaction 3)
        if peer_signal > EXP_PEER_BOOST_THRESH:
            z += EXP_PEER_BOOST_Z
        elif peer_signal < EXP_PEER_DRAG_THRESH:
            z -= EXP_PEER_DRAG_Z

        success_prob = float(np.clip(1.0 / (1.0 + np.exp(-z)), 0.02, 0.96))
        self.store_success_prob  = success_prob
        self.last_success_rate   = success_prob   # feeds back into peer signal next step

        market_potential = (
            (0.78 + 0.28 * self.population_m)
            * tier_push * self.brand_scale
            * (1.0 + 0.16 * self.demand_index)
            * consumer_demand
        )
        expansion_discipline = float(np.clip(
            1.0
            - 0.10 * focus_penalty
            - 0.12 * execution_complexity
            - 0.10 * sp["price_war"] * price_war_exposure
            - 0.08 * sp["delivery_cost_shock"] * delivery_exposure,
            0.72,
            1.02,
        ))
        raw_new = (
            market_potential * sp["expansion_speed"] * success_prob
            * (1.0 + 0.08 * float(is_kfc) + 0.10 * deal_boost)
            * expansion_discipline
        )
        jitter = rng.normal(0.0, max(0.05 * raw_new, 0.01))
        self.expected_new_stores = float(max(0.0, raw_new + jitter))

        # ── 5. 收入更新：份额变化（Logit 竞争结果）是收入增长的核心驱动项 ─────────
        prev  = max(self._prev_market_share, 0.08)  # avoid division issues
        share_growth = (self.market_share - prev) / prev          # fractional share change
        store_growth = self.expected_new_stores / max(self.store_count, 1.0)

        rev_growth = float(np.clip(
            0.024 * float(is_kfc) + 0.010 * float(is_ph)         # brand base
            + 0.55 * share_growth                                  # ← competition interaction
            + 0.28 * store_growth                                  # new store contribution
            + 0.016 * self.ai_cap                                  # AI efficiency
            + 0.010 * self.mem_pen                                 # loyalty contribution
            + 0.014 * bi_synergy                                    # AI × membership × expansion flywheel
            + 0.010 * deal_boost                                   # PH deal uplift
            + 0.012 * self.delivery_control_index * self.delivery_mix
            + 0.006 * self.owned_delivery_mix
            + 0.006 * delivery_upgrade_effect * consumer_trust
            + 0.018 * (consumer_demand - 1.0)
            + 0.010 * (consumer_trust - 0.55)
            + 0.010 * sp["price_war"] * price_war_resilience
            - 0.018 * sp["price_war"] * price_war_exposure
            + 0.008 * sp["delivery_cost_shock"] * delivery_resilience
            - 0.015 * sp["delivery_cost_shock"] * delivery_exposure
            - 0.010 * focus_penalty
            - 0.010 * execution_complexity
            - 0.020 * sp["delivery_cost_shock"] * (1.0 - 0.4 * float(pol["delivery_cap_on"])) * (1.0 - 0.35 * self.delivery_control_index)
            - 0.014 * sp["price_war"]
            - 0.016 * float(comp_is_price_war)
            - 0.030 * comp_price_gap
            + rng.normal(0.0, 0.009)
            + self.model.calibration["revenue_growth_offset"],
            -0.12, 0.16,
        ))
        new_store_rev = self.expected_new_stores * self.base_rev_10k * 0.58 * success_prob
        self.revenue_10k      = float(np.clip(
            self.revenue_10k * (1.0 + rev_growth) + new_store_rev, 0.0, None
        ))
        self.revenue_growth_pct = rev_growth * 100.0

        # ── 6. 经营利润率：工资/配送/价格战/竞品降价/食品安全等成本项叠加 ───────
        wage_drag       = 1.60 * (pol["wage_index"] - 1.0)
        delivery_drag   = 0.90 * sp["delivery_cost_shock"] * (1.0 - 0.45 * float(pol["delivery_cap_on"])) * (1.0 - 0.35 * self.delivery_control_index)
        pw_drag         = PW_MARGIN_PENALTY_PP * float(self.is_price_war)
        safety_drag     = 2.20 * pol["food_safety_burden"]
        competitive_resilience = float(np.clip(
            0.18 * self.ai_cap * sp["ai_investment"]
            + 0.16 * self.mem_pen * sp["membership_push"]
            + 0.12 * self.delivery_control_index * self.line_score
            + 0.10 * bi_synergy,
            0.0, 0.28,
        ))
        competitor_price_drag = (
            3.10 * comp_price_gap + 0.55 * comp_promo * float(comp_is_price_war)
        ) * (1.0 - competitive_resilience)

        self.op_margin_pct = float(np.clip(
            6.2
            + 3.10 * self.point_score
            + 2.50 * self.line_score
            + 1.65 * self.plane_score
            + 1.90 * self.ai_cap
            + 1.05 * sp["ai_investment"] * self.line_score
            + 0.82 * sp["membership_push"] * self.plane_score
            + 2.05 * bi_synergy * (0.75 + 0.50 * self.line_score)
            + 1.30 * deal_boost
            + 0.45 * (consumer_trust - 0.50)
            + 0.42 * self.delivery_control_index * self.line_score
            + 0.38 * delivery_upgrade_effect * self.line_score
            + 0.75 * sp["price_war"] * price_war_resilience
            - 1.15 * sp["price_war"] * price_war_exposure
            + 0.68 * sp["delivery_cost_shock"] * delivery_resilience
            - 1.00 * sp["delivery_cost_shock"] * delivery_exposure
            - 0.65 * focus_penalty
            - 0.85 * execution_complexity
            - 2.55 * dynamic_comp_pressure * (1.0 + 0.16 * sp["price_war"])
            - 1.52 * self.risk_score
            - wage_drag
            - delivery_drag
            - pw_drag
            - competitor_price_drag
            - safety_drag
            + self.model.calibration["margin_offset_pp"]
            + rng.normal(0.0, 0.40),
            3.0, 22.0,
        ))

        # ── 7. 状态结转：累加门店数、算利润、保存份额供下一年对比 ─────────────
        self.store_count         += self.expected_new_stores
        self.op_profit_10k        = self.revenue_10k * self.op_margin_pct / 100.0
        self._prev_market_share   = self.market_share


# ═══════════════════════════════════════════════════════════════════════════════
# 【仿真引擎】YumChinaABM — Mesa Model，编排 801 个智能体与每年 11 步交互
# ═══════════════════════════════════════════════════════════════════════════════
# 初始化：从 CSV 创建 400 城市品牌 + 200 竞品 + 200 消费者池 + 1 政府；建城市/层级查找表。
# 每年 step()：政府→消费者预判→Logit 分份额→竞品反应→再分份额→Yum 决策→消费者反馈→记录。
# 举例：2027 年 price_war_stress 情景中，竞品先降价 → 份额重算 → KFC 跟进降价 → 利润率双杀。

class YumChinaABM(Model):
    """
    City-market ABM.  400 Yum CityBrandAgents compete with 200 explicit
    CompetitorAgents for 200 city-level ConsumerPoolAgents, with one
    GovernmentAgent setting the macro regulatory environment.

    Model step sequence (each year):
      ① GovernmentAgent.step()          — update policy_env
      ② ConsumerPoolAgent.begin/step()  — record start state, update prior trust
      ③ _compute_market_shares          — KFC / PH / competitor logit shares
      ④ CompetitorAgent.step() ×200     — rivals cut price or recover discipline
      ⑤ _compute_market_shares          — consumers react to rival price moves
      ⑥ CityBrandAgent.step() ×400      — Yum responds through price, expansion, ops
      ⑦ ConsumerPoolAgent.post_response — trust/sensitivity react to observed moves
      ⑧ _compute_market_shares          — record post-consumer-response macro state
    """

    def __init__(
        self,
        scenario_id: str,
        base_df: pd.DataFrame,
        calibration: dict | None = None,
        seed: int = 20260620,
    ) -> None:
        super().__init__(rng=seed)
        self.rng          = np.random.default_rng(seed)
        self.scenario_id     = scenario_id
        self.scenario_params = SCENARIOS[scenario_id]
        self.calibration     = calibration or {"revenue_growth_offset": 0.0, "margin_offset_pp": 0.0}
        self.current_step = 0

        # Shared signals (written by model, read by agents)
        self.price_war_signal    : dict[str, float] = {}
        self.competitor_price_war_signal: dict[str, float] = {}
        self.expansion_signal    : dict[str, float] = {}
        self.membership_momentum : float            = 0.0
        self.policy_env          : dict             = {"wage_index": 1.0, "delivery_cap_on": False, "food_safety_burden": 0.0}

        # Agents
        self.gov = GovernmentAgent(self)
        self._city_agents: list[CityBrandAgent] = []
        for _, row in base_df.iterrows():
            ag = CityBrandAgent(self, row, self.scenario_params)
            self._city_agents.append(ag)

        # Lookup tables
        self._tier_lookup: dict[str, list[CityBrandAgent]] = {}
        self._city_lookup: dict[str, list[CityBrandAgent]] = {}
        for ag in self._city_agents:
            self._tier_lookup.setdefault(ag.city_tier, []).append(ag)
            self._city_lookup.setdefault(ag.city, []).append(ag)

        city_context_rows: list[pd.Series] = []
        plps_cols = [
            "point_unit_economics_score_0_1",
            "line_operation_score_0_1",
            "plane_platform_score_0_1",
            "solid_ecosystem_score_0_1",
        ]
        numeric_context_cols = [
            "city_population_m",
            "city_gdp_per_capita_cny_2024",
            "demand_index_0_1",
            "competition_pressure_0_1",
            "risk_score_0_1",
            "delivery_sales_mix_pct",
            "city_active_member_penetration_proxy",
            "competitive_mcdonalds_store_count",
            "competitive_tastien_store_count",
            "competitive_wallace_store_count",
            "competitive_luckin_store_count",
        ]
        for _, grp in base_df.groupby("city", sort=False):
            row = grp.iloc[0].copy()
            for col in numeric_context_cols:
                if col in grp.columns:
                    row[col] = float(pd.to_numeric(grp[col], errors="coerce").fillna(0.0).mean())
            row["plps_city_mean_0_1"] = float(
                pd.to_numeric(grp[plps_cols].stack(), errors="coerce").fillna(0.5).mean()
            )
            city_context_rows.append(row)
        city_context = pd.DataFrame(city_context_rows)

        self._competitor_agents: list[CompetitorAgent] = []
        self._consumer_pools: list[ConsumerPoolAgent] = []
        for _, row in city_context.iterrows():
            self._competitor_agents.append(CompetitorAgent(self, row, self.scenario_params))
            self._consumer_pools.append(ConsumerPoolAgent(self, row))
        self._competitor_lookup: dict[str, CompetitorAgent] = {ag.city: ag for ag in self._competitor_agents}
        self._consumer_lookup: dict[str, ConsumerPoolAgent] = {ag.city: ag for ag in self._consumer_pools}
        self._competitor_tier_lookup: dict[str, list[CompetitorAgent]] = {}
        for ag in self._competitor_agents:
            self._competitor_tier_lookup.setdefault(ag.city_tier, []).append(ag)

        # Initialise market shares (so _prev_market_share is sensible from step 1)
        self._compute_market_shares()
        for ag in self._city_agents:
            ag._prev_market_share = ag.market_share
        for ag in self._competitor_agents:
            ag._prev_market_share = ag.market_share

        # Data collector for model-level emergence tracking
        self.datacollector = DataCollector(
            model_reporters={
                "pct_kfc_in_price_war":  lambda m: float(np.mean([a.is_price_war for a in m._city_agents if a.brand == "KFC"])),
                "avg_kfc_market_share":  lambda m: float(np.mean([a.market_share  for a in m._city_agents if a.brand == "KFC"])),
                "avg_ph_market_share":   lambda m: float(np.mean([a.market_share  for a in m._city_agents if a.brand == "Pizza Hut"])),
                "avg_competitor_market_share": lambda m: float(np.mean([a.market_share for a in m._competitor_agents])),
                "pct_competitors_in_price_war": lambda m: float(np.mean([a.is_price_war for a in m._competitor_agents])),
                "avg_consumer_trust": lambda m: float(np.mean([a.trust_index for a in m._consumer_pools])),
                "avg_delivery_control": lambda m: float(np.mean([a.delivery_control_index for a in m._city_agents])),
                "avg_owned_delivery_mix": lambda m: float(np.mean([a.owned_delivery_mix for a in m._city_agents])),
                "avg_local_value_pressure": lambda m: float(np.mean([a.local_value_pressure for a in m._competitor_agents])),
                "avg_coffee_snack_pressure": lambda m: float(np.mean([a.coffee_snack_pressure for a in m._competitor_agents])),
                "membership_momentum":   lambda m: m.membership_momentum,
                "avg_ai_capability":     lambda m: float(np.mean([a.ai_cap for a in m._city_agents])),
            },
        )
        self._results: list[dict] = []
        self._competitor_results: list[dict] = []
        self._consumer_results: list[dict] = []

    # ── 跨城信号：同层级价格战比例、扩张成功率、全国会员动量（agent 行动前计算）──
    def _compute_cross_city_signals(self) -> None:
        """Build signals that propagate between city agents before step()."""
        # Price war signal: fraction of KFC agents in same tier that are in price war
        for tier, agents in self._tier_lookup.items():
            kfc = [a for a in agents if a.brand == "KFC"]
            self.price_war_signal[tier] = float(np.mean([a.is_price_war for a in kfc])) if kfc else 0.0

        for tier, agents in self._competitor_tier_lookup.items():
            self.competitor_price_war_signal[tier] = float(np.mean([a.is_price_war for a in agents])) if agents else 0.0

        # Expansion signal: average success rate of all agents in same tier (last step)
        for tier, agents in self._tier_lookup.items():
            self.expansion_signal[tier] = float(np.mean([a.last_success_rate for a in agents])) if agents else 0.5

        # Membership momentum: national avg penetration relative to saturation target
        avg_pen = float(np.mean([a.mem_pen for a in self._city_agents]))
        self.membership_momentum = avg_pen * MEM_NATIONAL_TARGET_M / MEM_NATIONAL_TARGET_M  # normalised

    # ── 多项 Logit 分份额：每城 KFC / PH / 竞品按效用 softmax，写入 market_share ──
    def _compute_market_shares(self) -> None:
        """Multinomial logit per city. Each agent reads its own market share."""
        for city, agents in self._city_lookup.items():
            consumer = self._consumer_lookup.get(city)
            competitor = self._competitor_lookup.get(city)
            utils: dict[str, float] = {}
            for ag in agents:
                adjustment = consumer.yum_utility_adjustment(ag) if consumer is not None else 0.0
                utils[ag.brand] = ag.utility() + adjustment
            if competitor is not None:
                comp_adjustment = consumer.competitor_utility_adjustment(competitor) if consumer is not None else 0.0
                utils["Competitor"] = competitor.utility() + comp_adjustment
            else:
                comp_stores = agents[0].competitor_stores if agents else 0
                utils["Competitor"] = BRAND_ALPHA["Competitor"] + BETA_DENSITY * np.log1p(comp_stores)

            max_u   = max(utils.values())
            exp_u   = {b: np.exp(u - max_u) for b, u in utils.items()}
            total_e = sum(exp_u.values())

            for ag in agents:
                ag.market_share = float(exp_u.get(ag.brand, 0.0) / total_e)
            competitor_share = float(exp_u.get("Competitor", 0.0) / total_e)
            if competitor is not None:
                competitor.market_share = competitor_share
            if consumer is not None:
                consumer.update_market_state(float(sum(a.market_share for a in agents)), competitor_share)

    # ── 单年仿真主循环（2026→2028 各调用一次）：政府→消费者→份额→竞品→Yum→反馈→记录 ──
    def step(self) -> None:
        # ① Government sets policy environment
        self.gov.step()
        # ② Compute cross-city signals (before agents act)
        self._compute_cross_city_signals()
        # ③ Consumer pools record the yearly start state, then update from prior state
        pool_indices = list(range(len(self._consumer_pools)))
        self.rng.shuffle(pool_indices)
        for i in pool_indices:
            self._consumer_pools[i].begin_step()
            self._consumer_pools[i].step()
        # ④ Compute consumer-utility market shares before rival action
        self._compute_market_shares()
        # ⑤ Competitors react to Yum share, price and tier contagion
        comp_indices = list(range(len(self._competitor_agents)))
        self.rng.shuffle(comp_indices)
        for i in comp_indices:
            self._competitor_agents[i].step()
        self._compute_cross_city_signals()
        # ⑥ Consumers reallocate after competitor price / promotion action
        self._compute_market_shares()
        # ⑦ Yum city-brand agents update state (shuffled for fairness)
        indices = list(range(len(self._city_agents)))
        self.rng.shuffle(indices)
        for i in indices:
            self._city_agents[i].step()
        # ⑧ Consumers observe the Yum/rival moves, then shares re-clear
        self._compute_market_shares()
        self.rng.shuffle(pool_indices)
        for i in pool_indices:
            self._consumer_pools[i].post_response_feedback()
        # ⑨ Record post-consumer-response market shares for macro emergence
        self._compute_market_shares()
        for ag in self._city_agents:
            ag._prev_market_share = ag.market_share
        for ag in self._competitor_agents:
            ag._prev_market_share = ag.market_share
        # ⑩ Collect emergence metrics
        self.datacollector.collect(self)
        # ⑪ Store results
        year = 2026 + self.current_step
        for ag in self._city_agents:
            competitor = self._competitor_lookup.get(ag.city)
            consumer = self._consumer_lookup.get(ag.city)
            self._results.append({
                "agent_id":                   f"{year}_{self.scenario_id}_{ag.brand}_{ag.city}",
                "scenario_id":                self.scenario_id,
                "scenario_label":             self.scenario_params["label"],
                "strategy_combo_id":          self.scenario_params["strategy_combo_id"],
                "strategy_combo_label":       self.scenario_params["strategy_combo_label"],
                "pressure_profile_id":        self.scenario_params["pressure_profile_id"],
                "pressure_profile_label":     self.scenario_params["pressure_profile_label"],
                "active_levers":              self.scenario_params["active_levers"],
                "lever_count":                self.scenario_params["lever_count"],
                "year":                       year,
                "brand":                      ag.brand,
                "province":                   ag.province,
                "city":                       ag.city,
                "city_tier":                  ag.city_tier,
                "current_store_count":        ag.store_count,
                "current_revenue_10k_cny":    ag.revenue_10k,
                "op_margin_pct":              ag.op_margin_pct,
                "op_profit_10k_cny":          ag.op_profit_10k,
                "expected_net_new_stores":    ag.expected_new_stores,
                "store_success_probability":  ag.store_success_prob,
                "market_share":               ag.market_share,
                "is_price_war":               int(ag.is_price_war),
                "competitor_market_share":    competitor.market_share if competitor is not None else np.nan,
                "competitor_price_index":      competitor.price_index if competitor is not None else np.nan,
                "competitor_is_price_war":    int(competitor.is_price_war) if competitor is not None else 0,
                "competitor_promotion_intensity": competitor.promotion_intensity if competitor is not None else np.nan,
                "competitor_global_qsr_pressure": competitor.global_qsr_pressure if competitor is not None else np.nan,
                "competitor_local_value_pressure": competitor.local_value_pressure if competitor is not None else np.nan,
                "competitor_coffee_snack_pressure": competitor.coffee_snack_pressure if competitor is not None else np.nan,
                "dominant_competitor_archetype": competitor.dominant_competitor_archetype if competitor is not None else "",
                "consumer_trust_index":       consumer.trust_index if consumer is not None else np.nan,
                "consumer_price_sensitivity": consumer.price_sensitivity if consumer is not None else np.nan,
                "consumer_demand_pressure":   consumer.demand_pressure if consumer is not None else np.nan,
                "consumer_yum_share_delta_pp": consumer.last_yum_share_delta * 100.0 if consumer is not None else np.nan,
                "consumer_competitor_share_delta_pp": consumer.last_competitor_share_delta * 100.0 if consumer is not None else np.nan,
                "consumer_trust_delta_pp":    consumer.last_trust_delta * 100.0 if consumer is not None else np.nan,
                "urban_efficiency_share":     consumer.urban_efficiency_share if consumer is not None else np.nan,
                "student_value_share":        consumer.student_value_share if consumer is not None else np.nan,
                "family_weekend_share":       consumer.family_weekend_share if consumer is not None else np.nan,
                "small_town_explorer_share":  consumer.small_town_explorer_share if consumer is not None else np.nan,
                "dominant_consumer_persona":  consumer.dominant_persona if consumer is not None else "",
                "ai_capability":              ag.ai_cap,
                "membership_penetration":     ag.mem_pen,
                "reported_delivery_mix":      ag.reported_delivery_mix,
                "delivery_mix":               ag.delivery_mix,
                "self_delivery_control":      ag.self_delivery_control,
                "delivery_control_index":     ag.delivery_control_index,
                "owned_delivery_mix":         ag.owned_delivery_mix,
                "revenue_growth_pct":         ag.revenue_growth_pct,
                "point_unit_economics_score_0_1": ag.point_score,
                "line_operation_score_0_1":       ag.line_score,
                "plane_platform_score_0_1":       ag.plane_score,
                "solid_ecosystem_score_0_1":      ag.solid_score,
                "competition_pressure_0_1":       ag.comp_pressure,
                "risk_score_0_1":                 ag.risk_score,
            })
        for ag in self._competitor_agents:
            self._competitor_results.append({
                "agent_id": f"{year}_{self.scenario_id}_Competitor_{ag.city}",
                "scenario_id": self.scenario_id,
                "scenario_label": self.scenario_params["label"],
                "strategy_combo_id": self.scenario_params["strategy_combo_id"],
                "strategy_combo_label": self.scenario_params["strategy_combo_label"],
                "pressure_profile_id": self.scenario_params["pressure_profile_id"],
                "pressure_profile_label": self.scenario_params["pressure_profile_label"],
                "year": year,
                "province": ag.province,
                "city": ag.city,
                "city_tier": ag.city_tier,
                "competitor_store_count": ag.store_count,
                "competitor_market_share": ag.market_share,
                "competitor_price_index": ag.price_index,
                "competitor_target_price_index": ag.target_price_index,
                "competitor_promotion_intensity": ag.promotion_intensity,
                "competitor_service_quality": ag.service_quality,
                "competitor_is_price_war": int(ag.is_price_war),
                "competitor_price_cut_steps": ag.price_cut_steps,
                "competitor_last_share_loss": ag.last_share_loss,
                "competitive_mcdonalds_store_count": ag.mcdonalds_store_count,
                "competitive_tastien_store_count": ag.tastien_store_count,
                "competitive_wallace_store_count": ag.wallace_store_count,
                "luckin_proxy_store_count": ag.luckin_proxy_store_count,
                "competitor_global_qsr_pressure": ag.global_qsr_pressure,
                "competitor_local_value_pressure": ag.local_value_pressure,
                "competitor_coffee_snack_pressure": ag.coffee_snack_pressure,
                "dominant_competitor_archetype": ag.dominant_competitor_archetype,
                "competition_pressure_0_1": ag.comp_pressure,
                "demand_index_0_1": ag.demand_index,
            })
        for ag in self._consumer_pools:
            self._consumer_results.append({
                "agent_id": f"{year}_{self.scenario_id}_ConsumerPool_{ag.city}",
                "scenario_id": self.scenario_id,
                "scenario_label": self.scenario_params["label"],
                "strategy_combo_id": self.scenario_params["strategy_combo_id"],
                "strategy_combo_label": self.scenario_params["strategy_combo_label"],
                "pressure_profile_id": self.scenario_params["pressure_profile_id"],
                "pressure_profile_label": self.scenario_params["pressure_profile_label"],
                "year": year,
                "province": ag.province,
                "city": ag.city,
                "city_tier": ag.city_tier,
                "yum_market_share": ag.yum_share,
                "competitor_market_share": ag.competitor_share,
                "consumer_trust_index": ag.trust_index,
                "consumer_price_sensitivity": ag.price_sensitivity,
                "consumer_quality_sensitivity": ag.quality_sensitivity,
                "consumer_demand_pressure": ag.demand_pressure,
                "yum_share_delta_pp": ag.last_yum_share_delta * 100.0,
                "competitor_share_delta_pp": ag.last_competitor_share_delta * 100.0,
                "consumer_trust_delta_pp": ag.last_trust_delta * 100.0,
                "base_price_sensitivity": ag.base_price_sensitivity,
                "urban_efficiency_share": ag.urban_efficiency_share,
                "student_value_share": ag.student_value_share,
                "family_weekend_share": ag.family_weekend_share,
                "small_town_explorer_share": ag.small_town_explorer_share,
                "dominant_consumer_persona": ag.dominant_persona,
                "demand_index_0_1": ag.demand_index,
                "competition_pressure_0_1": ag.comp_pressure,
            })
        self.current_step += 1

    # ── 连跑 3 年（2026/2027/2028），返回城市品牌 agent 逐年明细 DataFrame ─────
    def run(self) -> pd.DataFrame:
        for _ in range(3):
            self.step()
        return pd.DataFrame(self._results)

    def competitor_results(self) -> pd.DataFrame:
        return pd.DataFrame(self._competitor_results)

    def consumer_results(self) -> pd.DataFrame:
        return pd.DataFrame(self._consumer_results)


# ═══════════════════════════════════════════════════════════════════════════════
# 【后处理流水线】数据读取 → 汇总 → 校准 → 敏感性 → 图表 → 报告
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_base_df() -> pd.DataFrame:
    """读取 200 城×2 品牌的输入面板。举例：model_input_abm_city_brand_panel.csv 每行是一个城市品牌 agent 的初始状态。"""
    path = MODEL_READY_DIR / "model_input_abm_city_brand_panel.csv"
    df   = pd.read_csv(path)
    return df


def summarize_results(agent_results: pd.DataFrame) -> pd.DataFrame:
    """按情景×年份×品牌汇总全国收入、利润、份额、价格战比例等。举例：2028 年 KFC 在 ai_store_ops 下的 total_revenue_cny_b。"""
    rows = []
    group_keys = [
        "scenario_id",
        "scenario_label",
        "strategy_combo_id",
        "strategy_combo_label",
        "pressure_profile_id",
        "pressure_profile_label",
        "active_levers",
        "lever_count",
        "year",
        "brand",
    ]
    for keys, grp in agent_results.groupby(group_keys):
        (
            sid,
            slabel,
            combo_id,
            combo_label,
            pressure_id,
            pressure_label,
            active_levers,
            lever_count,
            year,
            brand,
        ) = keys
        rev   = grp["current_revenue_10k_cny"].sum()
        profit= grp["op_profit_10k_cny"].sum()
        rows.append({
            "scenario_id":            sid,
            "scenario_label":         slabel,
            "strategy_combo_id":      combo_id,
            "strategy_combo_label":   combo_label,
            "pressure_profile_id":    pressure_id,
            "pressure_profile_label": pressure_label,
            "active_levers":          active_levers,
            "lever_count":            int(lever_count),
            "year":                   int(year),
            "brand":                  brand,
            "total_revenue_10k_cny":  rev,
            "total_revenue_cny_b":    rev / 100_000.0,
            "op_profit_cny_b":        profit / 100_000.0,
            "op_margin_pct":          100.0 * profit / rev if rev > 0 else float("nan"),
            "total_store_count":      grp["current_store_count"].sum(),
            "net_new_store_count":    grp["expected_net_new_stores"].sum(),
            "store_success_rate":     weighted_mean(grp["store_success_probability"], grp["current_store_count"].clip(lower=1.0)),
            "average_ai_capability":  weighted_mean(grp["ai_capability"], grp["current_store_count"].clip(lower=1.0)),
            "pct_cities_in_price_war":float(grp["is_price_war"].mean()),
            "avg_market_share":       float(grp["market_share"].mean()),
            "avg_membership_pen":     float(grp["membership_penetration"].mean()),
            "avg_competitor_share":   float(grp["competitor_market_share"].mean()) if "competitor_market_share" in grp else np.nan,
            "avg_competitor_price_index": float(grp["competitor_price_index"].mean()) if "competitor_price_index" in grp else np.nan,
            "pct_competitors_in_price_war": float(grp["competitor_is_price_war"].mean()) if "competitor_is_price_war" in grp else np.nan,
            "avg_competitor_global_qsr_pressure": float(grp["competitor_global_qsr_pressure"].mean()) if "competitor_global_qsr_pressure" in grp else np.nan,
            "avg_competitor_local_value_pressure": float(grp["competitor_local_value_pressure"].mean()) if "competitor_local_value_pressure" in grp else np.nan,
            "avg_competitor_coffee_snack_pressure": float(grp["competitor_coffee_snack_pressure"].mean()) if "competitor_coffee_snack_pressure" in grp else np.nan,
            "avg_consumer_trust_index": float(grp["consumer_trust_index"].mean()) if "consumer_trust_index" in grp else np.nan,
            "avg_consumer_price_sensitivity": float(grp["consumer_price_sensitivity"].mean()) if "consumer_price_sensitivity" in grp else np.nan,
            "avg_consumer_demand_pressure": float(grp["consumer_demand_pressure"].mean()) if "consumer_demand_pressure" in grp else np.nan,
            "avg_consumer_yum_share_delta_pp": float(grp["consumer_yum_share_delta_pp"].mean()) if "consumer_yum_share_delta_pp" in grp else np.nan,
            "avg_consumer_competitor_share_delta_pp": float(grp["consumer_competitor_share_delta_pp"].mean()) if "consumer_competitor_share_delta_pp" in grp else np.nan,
            "avg_consumer_trust_delta_pp": float(grp["consumer_trust_delta_pp"].mean()) if "consumer_trust_delta_pp" in grp else np.nan,
            "avg_urban_efficiency_share": float(grp["urban_efficiency_share"].mean()) if "urban_efficiency_share" in grp else np.nan,
            "avg_student_value_share": float(grp["student_value_share"].mean()) if "student_value_share" in grp else np.nan,
            "avg_family_weekend_share": float(grp["family_weekend_share"].mean()) if "family_weekend_share" in grp else np.nan,
            "avg_small_town_explorer_share": float(grp["small_town_explorer_share"].mean()) if "small_town_explorer_share" in grp else np.nan,
            "avg_reported_delivery_mix": float(grp["reported_delivery_mix"].mean()) if "reported_delivery_mix" in grp else np.nan,
            "avg_delivery_mix": float(grp["delivery_mix"].mean()) if "delivery_mix" in grp else np.nan,
            "avg_delivery_control_index": float(grp["delivery_control_index"].mean()) if "delivery_control_index" in grp else np.nan,
            "avg_owned_delivery_mix": float(grp["owned_delivery_mix"].mean()) if "owned_delivery_mix" in grp else np.nan,
        })
    return pd.DataFrame(rows)


def build_scenario_catalog_table() -> pd.DataFrame:
    rows = []
    for scenario_id, scenario in SCENARIOS.items():
        rows.append(
            {
                "scenario_id": scenario_id,
                "scenario_label": scenario["label"],
                "strategy_combo_id": scenario["strategy_combo_id"],
                "strategy_combo_label": scenario["strategy_combo_label"],
                "pressure_profile_id": scenario["pressure_profile_id"],
                "pressure_profile_label": scenario["pressure_profile_label"],
                "active_levers": scenario["active_levers"],
                "lever_count": scenario["lever_count"],
                "ai_investment": scenario["ai_investment"],
                "membership_push": scenario["membership_push"],
                "expansion_speed": scenario["expansion_speed"],
                "lower_tier_push": scenario["lower_tier_push"],
                "pizza_hut_deal": scenario["pizza_hut_deal"],
                "delivery_control_push": scenario["delivery_control_push"],
                "price_war": scenario["price_war"],
                "delivery_cost_shock": scenario["delivery_cost_shock"],
                "execution_focus": scenario["execution_focus"],
                "execution_complexity": scenario["execution_complexity"],
                "price_war_resilience": scenario["price_war_resilience"],
                "price_war_exposure": scenario["price_war_exposure"],
                "delivery_resilience": scenario["delivery_resilience"],
                "delivery_exposure": scenario["delivery_exposure"],
            }
        )
    catalog = pd.DataFrame(rows)
    return catalog.sort_values(
        ["pressure_profile_id", "lever_count", "strategy_combo_label", "scenario_id"],
        ascending=[True, True, True, True],
    )


def sanitize_markdown_table(df: pd.DataFrame) -> pd.DataFrame:
    safe = df.copy()
    for col in safe.columns:
        if not pd.api.types.is_numeric_dtype(safe[col]) and not pd.api.types.is_bool_dtype(safe[col]):
            safe[col] = safe[col].fillna("").astype(str).str.replace("|", "/", regex=False)
    return safe


def build_strategy_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    """终端年（2028）下，按同压力基线比较各策略组合，并保留相对无压力 baseline 的全局口径。"""
    terminal = summary[summary["year"].eq(summary["year"].max())].copy()

    global_baseline = (
        terminal[terminal["scenario_id"].eq(BASELINE_SCENARIO_ID)]
        [[
            "brand",
            "total_revenue_cny_b",
            "op_margin_pct",
            "store_success_rate",
            "net_new_store_count",
        ]]
        .rename(columns={
            "total_revenue_cny_b": "baseline_revenue_cny_b",
            "op_margin_pct": "baseline_op_margin_pct",
            "store_success_rate": "baseline_success_rate",
            "net_new_store_count": "baseline_net_new_store_count",
        })
    )
    pressure_baseline = (
        terminal[terminal["strategy_combo_id"].eq(BASELINE_STRATEGY_ID)]
        [[
            "brand",
            "pressure_profile_id",
            "total_revenue_cny_b",
            "op_margin_pct",
            "store_success_rate",
            "net_new_store_count",
        ]]
        .rename(columns={
            "total_revenue_cny_b": "pressure_baseline_revenue_cny_b",
            "op_margin_pct": "pressure_baseline_op_margin_pct",
            "store_success_rate": "pressure_baseline_success_rate",
            "net_new_store_count": "pressure_baseline_net_new_store_count",
        })
    )
    same_combo_no_pressure = (
        terminal[terminal["pressure_profile_id"].eq(NO_PRESSURE_ID)]
        [[
            "brand",
            "strategy_combo_id",
            "total_revenue_cny_b",
            "op_margin_pct",
            "store_success_rate",
            "net_new_store_count",
        ]]
        .rename(columns={
            "total_revenue_cny_b": "same_combo_no_pressure_revenue_cny_b",
            "op_margin_pct": "same_combo_no_pressure_op_margin_pct",
            "store_success_rate": "same_combo_no_pressure_success_rate",
            "net_new_store_count": "same_combo_no_pressure_net_new_store_count",
        })
    )
    merged = terminal.merge(global_baseline, on="brand", how="left")
    merged = merged.merge(pressure_baseline, on=["brand", "pressure_profile_id"], how="left")
    merged = merged.merge(same_combo_no_pressure, on=["brand", "strategy_combo_id"], how="left")

    merged["revenue_lift_vs_baseline_pct"] = (
        (merged["total_revenue_cny_b"] / merged["baseline_revenue_cny_b"] - 1.0) * 100.0
    )
    merged["op_margin_lift_vs_baseline_pp"] = merged["op_margin_pct"] - merged["baseline_op_margin_pct"]
    merged["success_lift_vs_baseline_pp"] = (
        merged["store_success_rate"] - merged["baseline_success_rate"]
    ) * 100.0
    merged["net_new_store_lift_vs_baseline"] = (
        merged["net_new_store_count"] - merged["baseline_net_new_store_count"]
    )

    merged["revenue_lift_vs_pressure_baseline_pct"] = (
        (merged["total_revenue_cny_b"] / merged["pressure_baseline_revenue_cny_b"] - 1.0) * 100.0
    )
    merged["op_margin_lift_vs_pressure_baseline_pp"] = (
        merged["op_margin_pct"] - merged["pressure_baseline_op_margin_pct"]
    )
    merged["success_lift_vs_pressure_baseline_pp"] = (
        merged["store_success_rate"] - merged["pressure_baseline_success_rate"]
    ) * 100.0
    merged["net_new_store_lift_vs_pressure_baseline"] = (
        merged["net_new_store_count"] - merged["pressure_baseline_net_new_store_count"]
    )

    merged["revenue_pressure_drag_vs_same_combo_pct"] = (
        (merged["total_revenue_cny_b"] / merged["same_combo_no_pressure_revenue_cny_b"] - 1.0) * 100.0
    )
    merged["op_margin_pressure_drag_vs_same_combo_pp"] = (
        merged["op_margin_pct"] - merged["same_combo_no_pressure_op_margin_pct"]
    )
    merged["success_pressure_drag_vs_same_combo_pp"] = (
        merged["store_success_rate"] - merged["same_combo_no_pressure_success_rate"]
    ) * 100.0

    merged["strategy_score"] = (
        0.40 * merged["revenue_lift_vs_pressure_baseline_pct"].clip(lower=-6, upper=12) / 12.0
        + 0.35 * merged["op_margin_lift_vs_pressure_baseline_pp"].clip(lower=-2.5, upper=4.0) / 4.0
        + 0.25 * merged["success_lift_vs_pressure_baseline_pp"].clip(lower=-6, upper=12) / 12.0
    )
    return merged.sort_values(
        ["brand", "pressure_profile_id", "strategy_score", "scenario_id"],
        ascending=[True, True, False, True],
    )


def build_pressure_leaderboard(comparison: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """输出每个品牌×压力条件下的 top-3 组合，以及 full-combo 是否仍是最优。"""
    candidates = comparison[comparison["strategy_combo_id"].ne(BASELINE_STRATEGY_ID)].copy()
    candidates["pressure_rank"] = (
        candidates.groupby(["brand", "pressure_profile_id"])["strategy_score"]
        .rank(method="dense", ascending=False)
    )
    leaders = candidates.sort_values(
        ["brand", "pressure_profile_id", "pressure_rank", "strategy_score"],
        ascending=[True, True, True, False],
    ).groupby(["brand", "pressure_profile_id"]).head(3)

    top1 = (
        leaders[leaders["pressure_rank"].eq(1.0)]
        [[
            "brand",
            "pressure_profile_id",
            "pressure_profile_label",
            "scenario_id",
            "scenario_label",
            "strategy_combo_id",
            "strategy_combo_label",
            "strategy_score",
        ]]
        .rename(columns={
            "scenario_id": "top_scenario_id",
            "scenario_label": "top_scenario_label",
            "strategy_combo_id": "top_strategy_combo_id",
            "strategy_combo_label": "top_strategy_combo_label",
            "strategy_score": "top_strategy_score",
        })
    )
    full_combo = (
        comparison[comparison["strategy_combo_id"].eq(FULL_COMBO_STRATEGY_ID)]
        [[
            "brand",
            "pressure_profile_id",
            "scenario_id",
            "scenario_label",
            "strategy_score",
        ]]
        .rename(columns={
            "scenario_id": "full_combo_scenario_id",
            "scenario_label": "full_combo_scenario_label",
            "strategy_score": "full_combo_strategy_score",
        })
    )
    diagnostic = top1.merge(full_combo, on=["brand", "pressure_profile_id"], how="left")
    diagnostic["full_combo_gap_score"] = (
        diagnostic["top_strategy_score"] - diagnostic["full_combo_strategy_score"]
    )
    diagnostic["full_combo_is_best"] = diagnostic["top_scenario_id"].eq(diagnostic["full_combo_scenario_id"])
    return leaders, diagnostic.sort_values(["brand", "pressure_profile_id"])


def build_emergence_tables(summary: pd.DataFrame, comparison: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """识别主导涌现机制（价格战传染/会员网络/信任反馈等）并打分。举例：price_war_stress → dominant_emergence_mechanism='competitor price-cut cascade'。"""
    timeseries = summary[
        [
            "scenario_id",
            "scenario_label",
            "year",
            "brand",
            "avg_market_share",
            "avg_membership_pen",
            "average_ai_capability",
            "pct_cities_in_price_war",
            "store_success_rate",
            "op_margin_pct",
            "total_revenue_cny_b",
            "avg_competitor_share",
            "avg_competitor_price_index",
            "pct_competitors_in_price_war",
            "avg_competitor_global_qsr_pressure",
            "avg_competitor_local_value_pressure",
            "avg_competitor_coffee_snack_pressure",
            "avg_consumer_trust_index",
            "avg_consumer_price_sensitivity",
            "avg_consumer_demand_pressure",
            "avg_consumer_yum_share_delta_pp",
            "avg_consumer_competitor_share_delta_pp",
            "avg_consumer_trust_delta_pp",
            "avg_urban_efficiency_share",
            "avg_student_value_share",
            "avg_family_weekend_share",
            "avg_small_town_explorer_share",
            "avg_reported_delivery_mix",
            "avg_delivery_mix",
            "avg_delivery_control_index",
            "avg_owned_delivery_mix",
        ]
    ].copy()
    rows = []
    comparison_lookup = comparison.set_index(["scenario_id", "brand"])
    for (scenario_id, brand), grp in timeseries.sort_values("year").groupby(["scenario_id", "brand"]):
        first = grp.iloc[0]
        last = grp.iloc[-1]
        peak_price_war = float(grp["pct_cities_in_price_war"].max() * 100.0)
        market_shift = float((last["avg_market_share"] - first["avg_market_share"]) * 100.0)
        membership_gain = float((last["avg_membership_pen"] - first["avg_membership_pen"]) * 100.0)
        ai_gain = float((last["average_ai_capability"] - first["average_ai_capability"]) * 100.0)
        success_gain = float((last["store_success_rate"] - first["store_success_rate"]) * 100.0)
        competitor_price_cut_peak = float(grp["pct_competitors_in_price_war"].max() * 100.0)
        competitor_share_shift = float((last["avg_competitor_share"] - first["avg_competitor_share"]) * 100.0)
        competitor_price_delta = float((last["avg_competitor_price_index"] - first["avg_competitor_price_index"]) * 100.0)
        consumer_trust_shift = float((last["avg_consumer_trust_index"] - first["avg_consumer_trust_index"]) * 100.0)
        consumer_price_sens_shift = float((last["avg_consumer_price_sensitivity"] - first["avg_consumer_price_sensitivity"]) * 100.0)
        delivery_control_gain = float((last["avg_delivery_control_index"] - first["avg_delivery_control_index"]) * 100.0)
        owned_delivery_gain = float((last["avg_owned_delivery_mix"] - first["avg_owned_delivery_mix"]) * 100.0)
        peak_yum_share_response = float(grp["avg_consumer_yum_share_delta_pp"].max())
        peak_competitor_share_response = float(grp["avg_consumer_competitor_share_delta_pp"].max())
        cumulative_trust_feedback = float(grp["avg_consumer_trust_delta_pp"].sum())
        if competitor_price_cut_peak >= 35 or peak_price_war >= 40:
            mechanism = "competitor price-cut cascade"
        elif peak_competitor_share_response >= 1.0:
            mechanism = "rival response contagion"
        elif competitor_share_shift <= -1.0 and market_shift >= 0.8:
            mechanism = "consumer utility migration"
        elif cumulative_trust_feedback >= 0.6 and market_shift >= 0.5:
            mechanism = "trust feedback loop"
        elif delivery_control_gain >= 1.0 and consumer_trust_shift >= 0.2:
            mechanism = "owned-delivery control loop"
        elif membership_gain >= 4.5:
            mechanism = "membership network effect"
        elif success_gain >= 2.5:
            mechanism = "peer expansion diffusion"
        elif ai_gain >= 2.5:
            mechanism = "AI learning feedback"
        else:
            mechanism = "consumer utility migration"
        comp_row = comparison_lookup.loc[(scenario_id, brand)] if (scenario_id, brand) in comparison_lookup.index else None
        rows.append(
            {
                "scenario_id": scenario_id,
                "scenario_label": str(last["scenario_label"]),
                "brand": brand,
                "market_share_shift_pp": market_shift,
                "membership_gain_pp": membership_gain,
                "ai_capability_gain_pp": ai_gain,
                "success_rate_gain_pp": success_gain,
                "terminal_price_war_city_pct": float(last["pct_cities_in_price_war"] * 100.0),
                "peak_price_war_city_pct": peak_price_war,
                "competitor_price_cut_peak_pct": competitor_price_cut_peak,
                "competitor_share_shift_pp": competitor_share_shift,
                "competitor_price_index_delta_pp": competitor_price_delta,
                "consumer_trust_shift_pp": consumer_trust_shift,
                "consumer_price_sensitivity_shift_pp": consumer_price_sens_shift,
                "delivery_control_gain_pp": delivery_control_gain,
                "owned_delivery_mix_gain_pp": owned_delivery_gain,
                "peak_yum_share_response_pp": peak_yum_share_response,
                "peak_competitor_share_response_pp": peak_competitor_share_response,
                "cumulative_consumer_trust_feedback_pp": cumulative_trust_feedback,
                "revenue_lift_vs_baseline_pct": float(comp_row["revenue_lift_vs_baseline_pct"]) if comp_row is not None else np.nan,
                "op_margin_lift_vs_baseline_pp": float(comp_row["op_margin_lift_vs_baseline_pp"]) if comp_row is not None else np.nan,
                "dominant_emergence_mechanism": mechanism,
            }
        )
    metrics = pd.DataFrame(rows)
    metrics["emergence_strength_score"] = (
        0.30 * metrics["market_share_shift_pp"].clip(lower=-2, upper=4) / 4.0
        + 0.25 * metrics["membership_gain_pp"].clip(lower=0, upper=8) / 8.0
        + 0.20 * metrics["success_rate_gain_pp"].clip(lower=-2, upper=6) / 6.0
        + 0.15 * metrics["ai_capability_gain_pp"].clip(lower=0, upper=6) / 6.0
        + 0.06 * metrics["peak_yum_share_response_pp"].clip(lower=0, upper=4) / 4.0
        + 0.04 * metrics["competitor_price_cut_peak_pct"].clip(lower=0, upper=100) / 100.0
        + 0.05 * metrics["delivery_control_gain_pp"].clip(lower=0, upper=4) / 4.0
    )
    return metrics.sort_values(["brand", "emergence_strength_score"], ascending=[True, False]), timeseries


def load_calibration_targets() -> dict:
    """从 ML 训练面板读取真实财报锚点：2024-2025 收入增速与经营利润率。举例：target_revenue_growth_pct ≈ 实际 YoY。"""
    ml_path = MODEL_READY_DIR / "model_input_ml_training_panel.csv"
    ml = pd.read_csv(ml_path)
    rev_obs = ml[ml["year"].isin([2024, 2025]) & ml["total_revenues_usd_m_observed_flag"].eq(1)].copy()
    ann_rev = rev_obs.groupby("year")["total_revenues_usd_m"].sum()
    if {2024, 2025}.issubset(set(ann_rev.index)):
        target_growth = float((ann_rev.loc[2025] / ann_rev.loc[2024] - 1.0) * 100.0)
        growth_note   = "2025 vs 2024 observed annual revenue"
    else:
        target_growth = float(ml["system_sales_growth_pct"].dropna().tail(4).mean())
        growth_note   = "fallback: trailing observed system sales growth"
    mar_obs = ml[ml["year"].isin([2024, 2025]) & ml["op_margin_pct_observed_flag"].eq(1)].copy()
    target_margin = float(mar_obs.sort_values("period").tail(4)["op_margin_pct"].mean())
    return {"target_revenue_growth_pct": target_growth, "target_op_margin_pct": target_margin,
            "growth_note": growth_note}


def build_baseline_calibration(base_df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """跑一遍 baseline，算 revenue_growth_offset / margin_offset_pp 使仿真贴近观测。举例：原始 margin 7.2% → 校准后 9.1% 对齐财报。"""
    targets = load_calibration_targets()
    zero_cal = {"revenue_growth_offset": 0.0, "margin_offset_pp": 0.0}

    model0 = YumChinaABM(BASELINE_SCENARIO_ID, base_df, calibration=zero_cal, seed=20260620)
    raw_results = model0.run()
    raw_2026 = raw_results[raw_results["year"].eq(2026)]
    raw_rev    = raw_2026["current_revenue_10k_cny"].sum()
    raw_profit = raw_2026["op_profit_10k_cny"].sum()
    raw_growth  = float(raw_2026["revenue_growth_pct"].mean())
    raw_margin  = 100.0 * raw_profit / raw_rev if raw_rev > 0 else 0.0

    calibration = {
        "revenue_growth_offset": (float(targets["target_revenue_growth_pct"]) - raw_growth) / 100.0,
        "margin_offset_pp":       float(targets["target_op_margin_pct"]) - raw_margin,
    }

    # Verify calibration
    model1 = YumChinaABM(BASELINE_SCENARIO_ID, base_df, calibration=calibration, seed=20260620)
    cal_results = model1.run()
    cal_2026  = cal_results[cal_results["year"].eq(2026)]
    cal_rev   = cal_2026["current_revenue_10k_cny"].sum()
    cal_profit= cal_2026["op_profit_10k_cny"].sum()
    cal_growth = float(cal_2026["revenue_growth_pct"].mean())
    cal_margin = 100.0 * cal_profit / cal_rev if cal_rev > 0 else 0.0

    report = pd.DataFrame([
        {"target": "revenue_growth_pct", "observed_anchor": targets["target_revenue_growth_pct"],
         "pre_cal": raw_growth,  "post_cal": cal_growth,  "offset": calibration["revenue_growth_offset"] * 100.0, "note": targets["growth_note"]},
        {"target": "op_margin_pct",      "observed_anchor": targets["target_op_margin_pct"],
         "pre_cal": raw_margin,  "post_cal": cal_margin,  "offset": calibration["margin_offset_pp"],               "note": "mean of latest 4 observed quarters 2024-2025"},
    ])
    return calibration, report


def select_sensitivity_scenarios(pressure_diagnostic: pd.DataFrame) -> list[str]:
    selected: list[str] = []
    baseline_ids = [
        BASELINE_SCENARIO_ID,
        "price_war_stress",
        "delivery_cost_shock",
        "compound_pressure_baseline",
        FULL_COMBO_STRATEGY_ID,
    ]
    for scenario_id in baseline_ids:
        if scenario_id in SCENARIOS and scenario_id not in selected:
            selected.append(scenario_id)
    for scenario_id in pressure_diagnostic["top_scenario_id"].drop_duplicates():
        if scenario_id in SCENARIOS and scenario_id not in selected:
            selected.append(str(scenario_id))
    return selected


def run_sensitivity(base_df: pd.DataFrame, calibration: dict, scenario_ids: list[str]) -> pd.DataFrame:
    """蒙特卡洛：只对条件最优组合与条件基线做稳健性验证，避免在全组合网格上盲目暴力重跑。"""
    rows = []
    rng  = np.random.default_rng(20260620)
    n_runs = int(os.environ.get("ABM_MC_RUNS", "24"))
    for scenario_id in scenario_ids:
        for run_id in range(n_runs):
            seed = int(rng.integers(0, 10_000_000))
            cal_jitter = {
                "revenue_growth_offset": calibration["revenue_growth_offset"] + rng.normal(0.0, 0.005),
                "margin_offset_pp":      calibration["margin_offset_pp"]      + rng.normal(0.0, 0.3),
            }
            model = YumChinaABM(scenario_id, base_df, calibration=cal_jitter, seed=seed)
            results = model.run()
            terminal = results[results["year"].eq(2028)].copy()
            summary  = summarize_results(terminal)
            summary["run_id"] = run_id
            rows.append(summary)
    return pd.concat(rows, ignore_index=True)


def summarize_sensitivity(sensitivity: pd.DataFrame) -> pd.DataFrame:
    """对 MC 结果取 P10/P50/P90 分位数。举例：price_war_stress 下 KFC margin 的 P10 反映最坏情况。"""
    sens_summary = (
        sensitivity[sensitivity["year"].eq(2028)]
        .groupby([
            "scenario_id",
            "scenario_label",
            "strategy_combo_id",
            "strategy_combo_label",
            "pressure_profile_id",
            "pressure_profile_label",
            "brand",
        ])[
            [
                "op_margin_pct",
                "total_revenue_cny_b",
                "store_success_rate",
                "pct_cities_in_price_war",
                "pct_competitors_in_price_war",
                "avg_competitor_share",
                "avg_consumer_trust_index",
                "avg_delivery_control_index",
                "avg_owned_delivery_mix",
            ]
        ]
        .quantile([0.1, 0.5, 0.9])
        .reset_index()
        .rename(columns={"level_3": "quantile"})
    )
    if "quantile" not in sens_summary.columns and "level_3" in sens_summary.columns:
        sens_summary = sens_summary.rename(columns={"level_3": "quantile"})
    if "quantile" not in sens_summary.columns and "level_2" in sens_summary.columns:
        sens_summary = sens_summary.rename(columns={"level_2": "quantile"})
    return sens_summary


# ═══════════════════════════════════════════════════════════════════════════════
# 【可视化】生成 7 张策略对比与涌现动态图，保存到 manifest/ABM/figures/
# ═══════════════════════════════════════════════════════════════════════════════
# 含：2028 利润率柱状图、收入 lift、开店成功率热力图、PLPS 四层得分、MC 分布、扩张候选城市、涌现时序。

def make_plots(
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    pressure_leaders: pd.DataFrame,
    pressure_diagnostic: pd.DataFrame,
    sensitivity: pd.DataFrame,
    base_df: pd.DataFrame,
    emergence_timeseries: pd.DataFrame,
) -> list[Path]:
    setup_plot_style()
    ensure_dirs(FIG_DIR)
    paths: list[Path] = []
    pressure_label_order = [PRESSURE_PROFILES[pid]["label"] for pid in PRESSURE_PROFILES]
    score_source = comparison[comparison["strategy_combo_id"].ne(BASELINE_STRATEGY_ID)].copy()

    # 1-2. Strategy-score heatmap by pressure profile (one per brand)
    for brand, out_name in [("KFC", "abm_kfc_pressure_combo_heatmap.png"), ("Pizza Hut", "abm_ph_pressure_combo_heatmap.png")]:
        brand_scores = score_source[score_source["brand"].eq(brand)].copy()
        row_order = (
            brand_scores[brand_scores["pressure_profile_id"].eq(NO_PRESSURE_ID)]
            .sort_values("strategy_score", ascending=False)["strategy_combo_label"]
            .tolist()
        )
        score_matrix = brand_scores.pivot_table(
            index="strategy_combo_label",
            columns="pressure_profile_label",
            values="strategy_score",
            aggfunc="mean",
        )
        ordered_rows = [label for label in row_order if label in score_matrix.index]
        score_matrix = score_matrix.reindex(index=ordered_rows, columns=pressure_label_order)
        plt.figure(figsize=(8.8, 6.4))
        sns.heatmap(score_matrix, annot=True, fmt=".2f", cmap="YlGnBu", center=0.0)
        plt.title(f"{brand} conditional strategy score by combo and pressure")
        plt.xlabel("")
        plt.ylabel("")
        paths.append(save_figure(FIG_DIR / out_name))

    # 3. Conditional top strategies: revenue vs margin lift against matched-pressure baseline
    top1 = pressure_leaders[pressure_leaders["pressure_rank"].eq(1.0)].copy()
    plt.figure(figsize=(10.2, 5.8))
    sns.scatterplot(
        data=top1,
        x="revenue_lift_vs_pressure_baseline_pct",
        y="op_margin_lift_vs_pressure_baseline_pp",
        hue="pressure_profile_label",
        style="brand",
        s=180,
    )
    for _, row in top1.iterrows():
        plt.text(
            float(row["revenue_lift_vs_pressure_baseline_pct"]) + 0.08,
            float(row["op_margin_lift_vs_pressure_baseline_pp"]) + 0.03,
            str(row["strategy_combo_label"]),
            fontsize=7.5,
        )
    plt.axhline(0, color="#333333", linewidth=0.8)
    plt.axvline(0, color="#333333", linewidth=0.8)
    plt.title("Top combo under each pressure: revenue and margin lift")
    plt.xlabel("Revenue lift vs matched-pressure baseline (%)")
    plt.ylabel("Operating margin lift vs matched-pressure baseline (pp)")
    paths.append(save_figure(FIG_DIR / "abm_pressure_top_strategy_frontier.png"))

    # 4. Full-combo gap diagnostic
    plt.figure(figsize=(10.2, 5.4))
    sns.barplot(
        data=pressure_diagnostic,
        x="pressure_profile_label",
        y="full_combo_gap_score",
        hue="brand",
        palette=["#D71920", "#4B78A8"],
    )
    plt.axhline(0, color="#333333", linewidth=0.8)
    plt.title("How much the conditional winner beats the full combo")
    plt.xlabel("")
    plt.ylabel("Top-score minus full-combo score")
    paths.append(save_figure(FIG_DIR / "abm_full_combo_gap_by_pressure.png"))

    # 5. Sensitivity margin distribution
    sens_term = sensitivity[sensitivity["year"].eq(2028)].copy()
    scenario_order = (
        sens_term.groupby(["scenario_id", "scenario_label"], as_index=False)["op_margin_pct"]
        .mean()
        .sort_values("op_margin_pct", ascending=False)["scenario_label"]
        .tolist()
    )
    sens_term["scenario_label"] = pd.Categorical(sens_term["scenario_label"], scenario_order, ordered=True)
    plt.figure(figsize=(12.0, 5.6))
    sns.boxplot(
        data=sens_term,
        x="scenario_label",
        y="op_margin_pct",
        hue="brand",
        palette=["#D71920", "#4B78A8"],
    )
    plt.xticks(rotation=25, ha="right")
    plt.title("Selected conditional-leader scenarios: Monte Carlo operating margin")
    plt.xlabel("")
    plt.ylabel("Operating margin (%)")
    paths.append(save_figure(FIG_DIR / "abm_sensitivity_margin_distribution.png"))

    # 6. PLPS layer scores
    plps_cols = [
        "point_unit_economics_score_0_1",
        "line_operation_score_0_1",
        "plane_platform_score_0_1",
        "solid_ecosystem_score_0_1",
    ]
    plps = base_df.groupby("brand")[plps_cols].mean()
    plps.columns = ["Point", "Line", "Plane", "Solid"]
    plps_long = plps.reset_index().melt(id_vars="brand", var_name="PLPS layer", value_name="score")
    plt.figure(figsize=(8.5, 5.2))
    sns.barplot(data=plps_long, x="PLPS layer", y="score", hue="brand", palette=["#D71920", "#4B78A8"])
    plt.ylim(0, 1)
    plt.title("PLPS layer strength from ABM input")
    plt.xlabel("")
    plt.ylabel("Relative index (0-1)")
    paths.append(save_figure(FIG_DIR / "abm_plps_layer_scores.png"))

    # 7. City expansion candidates (market share vs expansion priority)
    top_base = base_df.sort_values("expansion_priority_score_0_1", ascending=False).head(30).copy()
    top_base["label"] = top_base["brand"] + "-" + top_base["city"]
    plt.figure(figsize=(10.5, 7.2))
    sns.scatterplot(
        data=top_base, x="competition_pressure_0_1", y="expansion_priority_score_0_1",
        size="calibrated_city_store_count", hue="brand", palette=["#D71920", "#4B78A8"],
        sizes=(50, 500), alpha=0.78,
    )
    plt.title("Top City-Brand Expansion Candidates (True ABM Input)")
    plt.xlabel("Competition pressure (0-1)")
    plt.ylabel("Expansion priority (0-1)")
    paths.append(save_figure(FIG_DIR / "abm_city_expansion_candidates.png"))

    # 8. Emergent macro dynamics for one representative top scenario per pressure
    representative = (
        score_source.groupby(
            [
                "pressure_profile_id",
                "pressure_profile_label",
                "scenario_id",
                "scenario_label",
            ],
            as_index=False,
        )["strategy_score"].mean()
        .sort_values(["pressure_profile_id", "strategy_score"], ascending=[True, False])
        .groupby("pressure_profile_id")
        .head(1)
    )
    selected_ids = [BASELINE_SCENARIO_ID] + representative["scenario_id"].tolist()
    selected = emergence_timeseries[
        emergence_timeseries["scenario_id"].isin(selected_ids) & emergence_timeseries["brand"].eq("KFC")
    ].copy()
    selected["market_share_pct"] = selected["avg_market_share"] * 100.0
    selected["membership_pct"] = selected["avg_membership_pen"] * 100.0
    selected["price_war_pct"] = selected["pct_cities_in_price_war"] * 100.0
    selected["delivery_control_pct"] = selected["avg_delivery_control_index"] * 100.0
    plot_rows = selected.melt(
        id_vars=["scenario_id", "scenario_label", "year", "brand"],
        value_vars=["market_share_pct", "membership_pct", "price_war_pct", "delivery_control_pct"],
        var_name="emergence_metric",
        value_name="value_pct",
    )
    plt.figure(figsize=(11, 5.8))
    sns.lineplot(
        data=plot_rows,
        x="year",
        y="value_pct",
        hue="scenario_id",
        style="emergence_metric",
        markers=True,
        dashes=False,
    )
    plt.title("KFC emergence dynamics under representative pressure leaders")
    plt.xlabel("")
    plt.ylabel("Percent")
    paths.append(save_figure(FIG_DIR / "abm_true_emergence_dynamics.png"))

    return paths


# ═══════════════════════════════════════════════════════════════════════════════
# 【实验报告】拼装 Markdown：校准表、2028 排名、敏感性、涌现机制、答辩口径
# ═══════════════════════════════════════════════════════════════════════════════
# 输出 manifest/ABM/abm_experiment_report.md，供答辩直接引用 lift% 与机制叙事。

def write_report(
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    pressure_leaders: pd.DataFrame,
    pressure_diagnostic: pd.DataFrame,
    sensitivity_summary: pd.DataFrame,
    cal_report: pd.DataFrame,
    emergence_metrics: pd.DataFrame,
    figures: list[Path],
    scenario_catalog: pd.DataFrame,
) -> Path:
    combo_catalog = scenario_catalog[
        scenario_catalog["pressure_profile_id"].eq(NO_PRESSURE_ID)
    ][[
        "strategy_combo_label",
        "active_levers",
        "lever_count",
        "execution_focus",
        "execution_complexity",
        "delivery_control_push",
        "price_war_resilience",
        "price_war_exposure",
        "delivery_resilience",
        "delivery_exposure",
    ]].round(3)

    top3 = pressure_leaders[
        [
            "brand",
            "pressure_profile_label",
            "pressure_rank",
            "strategy_combo_label",
            "revenue_lift_vs_pressure_baseline_pct",
            "op_margin_lift_vs_pressure_baseline_pp",
            "success_lift_vs_pressure_baseline_pp",
            "strategy_score",
            "revenue_pressure_drag_vs_same_combo_pct",
        ]
    ].round(3)

    full_combo_check = pressure_diagnostic[
        [
            "brand",
            "pressure_profile_label",
            "top_strategy_combo_label",
            "full_combo_scenario_label",
            "full_combo_gap_score",
            "full_combo_is_best",
        ]
    ].round(3)

    frontier = comparison[
        [
            "brand",
            "pressure_profile_label",
            "strategy_combo_label",
            "total_revenue_cny_b",
            "op_margin_pct",
            "revenue_lift_vs_pressure_baseline_pct",
            "op_margin_lift_vs_pressure_baseline_pp",
            "strategy_score",
        ]
    ].sort_values(
        ["brand", "pressure_profile_label", "strategy_score"],
        ascending=[True, True, False],
    ).groupby(["brand", "pressure_profile_label"]).head(5).round(3)

    emergent_top = emergence_metrics[
        [
            "brand",
            "scenario_label",
            "market_share_shift_pp",
            "membership_gain_pp",
            "success_rate_gain_pp",
            "peak_price_war_city_pct",
            "competitor_price_cut_peak_pct",
            "consumer_trust_shift_pp",
            "delivery_control_gain_pp",
            "dominant_emergence_mechanism",
            "emergence_strength_score",
        ]
    ].sort_values(["brand", "emergence_strength_score"], ascending=[True, False]).groupby("brand").head(8).round(3)

    headline_answers = []
    for _, row in top3[top3["pressure_rank"].eq(1.0)].sort_values(["brand", "pressure_profile_label"]).iterrows():
        headline_answers.append(
            f"- {row['brand']} | {row['pressure_profile_label']}: `{row['strategy_combo_label']}` "
            f"(收入 +{row['revenue_lift_vs_pressure_baseline_pct']:.2f}%，利润率 +{row['op_margin_lift_vs_pressure_baseline_pp']:.2f}pp，score={row['strategy_score']:.3f})"
        )

    combo_catalog_md = sanitize_markdown_table(combo_catalog)
    cal_report_md = sanitize_markdown_table(cal_report.round(4))
    top3_md = sanitize_markdown_table(top3)
    full_combo_check_md = sanitize_markdown_table(full_combo_check)
    frontier_md = sanitize_markdown_table(frontier)
    sensitivity_md = sanitize_markdown_table(sensitivity_summary.round(3))
    emergent_top_md = sanitize_markdown_table(emergent_top)

    text = f"""# ABM-PLPS 真正 Mesa 智能体实验报告

## 实验定位

本报告使用 Mesa 3.x 框架实现真正的城市市场 ABM，策略主体仍为 400 个 Yum 城市品牌 agent，同时显式加入 200 个竞争者 agent、200 个消费者池 agent 和 1 个政府监管 agent。

这版 `ABM_true` 不再把 `combined_bi_strategy` 当作唯一黑盒组合，而是把五个正向杠杆拆成组件，再与四类压力画像组合：

- 策略组件数：`{scenario_catalog["strategy_combo_id"].nunique()}`
- 压力画像数：`{scenario_catalog["pressure_profile_id"].nunique()}`
- 总情景数：`{len(scenario_catalog)}`

**口径边界**：
- `total_revenue_cny_b` 是城市门店代理口径的仿真收入，用于比较 lift%、排序和机制链条，不等于 YUMC 官方财报预测。
- `strategy_score` 现在优先按“同压力条件下的 baseline”来算，因此它回答的是“在该压力环境里，什么组合最优”，而不是“与无压力 baseline 比谁看起来最亮眼”。

## 组合目录与组合约束

{markdown_table(combo_catalog_md, max_rows=40)}

## Baseline 校准

{markdown_table(cal_report_md, max_rows=4)}

## 条件 SOTA 结论

""" + "\n".join(headline_answers) + f"""

## 各压力条件 top-3 组合

{markdown_table(top3_md, max_rows=24)}

## Full Combo 诊断

{markdown_table(full_combo_check_md, max_rows=12)}

## 条件前沿 (2028)

{markdown_table(frontier_md, max_rows=24)}

## 敏感性检验 (P10/P50/P90)

{markdown_table(sensitivity_md, max_rows=36)}

## 宏观涌现指标

{markdown_table(emergent_top_md, max_rows=16)}

## 可视化文件

""" + "\n".join(f"- `{p.name}`" for p in figures) + """

## 答辩口径

- 这版 ABM 的核心修正不是“再多加几个场景”，而是把组合逻辑改成组件化，可回答“什么压力下什么组合最好”。
- 组合并非无成本叠加：代码里显式加入了 `execution_focus` 与 `execution_complexity`，避免“策略越多越好”的结构性偏置。
- 压力适配也不是口头解释，而是通过 `price_war_resilience/exposure` 与 `delivery_resilience/exposure` 进入扩张成功率、收入增速与利润率方程。
- 因此 `combined_bi_strategy` 若仍然领先，表示它在该条件下经受了复杂度和压力适配的检验；若不领先，说明更聚焦的组合更有效。
"""
    return write_text(OUTPUT_DIR / "abm_experiment_report.md", text)


# ═══════════════════════════════════════════════════════════════════════════════
# 【主入口】串联全流程：读数据 → 校准 → 全组合情景仿真 → MC → 存表/图/报告/元数据 JSON
# ═══════════════════════════════════════════════════════════════════════════════
# 直接运行：conda activate ml && python src/ABM/run_abm_true.py
# 举例：完成后 manifest/ABM/tables/ 下有 10 个 CSV，figures/ 下有 7 张 PNG。

def main() -> dict:
    ensure_dirs(OUTPUT_DIR, FIG_DIR, TABLE_DIR)
    base_df = prepare_base_df()
    scenario_catalog = build_scenario_catalog_table()
    city_count = int(base_df["city"].nunique())
    print(f"Loaded {len(base_df)} Yum city-brand agents ({city_count} cities)")
    print(f"Explicit market context agents: {city_count} competitors + {city_count} consumer pools + 1 government")
    print(
        f"Scenario design: {scenario_catalog['strategy_combo_id'].nunique()} strategy combos x "
        f"{scenario_catalog['pressure_profile_id'].nunique()} pressure profiles = {len(scenario_catalog)} scenarios"
    )

    # Calibrate baseline
    print("Calibrating baseline ...")
    calibration, cal_report = build_baseline_calibration(base_df)
    print(f"  revenue_growth_offset={calibration['revenue_growth_offset']:.4f}  margin_offset={calibration['margin_offset_pp']:.3f}")

    # Run full strategy-combo × pressure grid
    all_results: list[pd.DataFrame] = []
    all_competitors: list[pd.DataFrame] = []
    all_consumers: list[pd.DataFrame] = []
    for scenario_id in SCENARIOS:
        print(f"  scenario: {scenario_id}")
        model  = YumChinaABM(scenario_id, base_df, calibration=calibration, seed=20260620)
        result = model.run()
        all_results.append(result)
        all_competitors.append(model.competitor_results())
        all_consumers.append(model.consumer_results())

    agent_results = pd.concat(all_results, ignore_index=True)
    competitor_results = pd.concat(all_competitors, ignore_index=True)
    consumer_results = pd.concat(all_consumers, ignore_index=True)
    summary       = summarize_results(agent_results)
    comparison    = build_strategy_comparison(summary)
    pressure_leaders, pressure_diagnostic = build_pressure_leaderboard(comparison)

    # Sensitivity / Monte Carlo
    mc_runs = int(os.environ.get("ABM_MC_RUNS", "24"))
    sensitivity_scenarios = select_sensitivity_scenarios(pressure_diagnostic)
    print(f"Running sensitivity ({mc_runs} runs x {len(sensitivity_scenarios)} selected scenarios) ...")
    sensitivity = run_sensitivity(base_df, calibration, sensitivity_scenarios)
    sensitivity_summary = summarize_sensitivity(sensitivity)
    emergence_metrics, emergence_timeseries = build_emergence_tables(summary, comparison)

    # Save tables
    save_table(agent_results, TABLE_DIR / "abm_city_brand_agent_results.csv")
    save_table(competitor_results, TABLE_DIR / "abm_competitor_agent_results.csv")
    save_table(consumer_results, TABLE_DIR / "abm_consumer_pool_results.csv")
    save_table(scenario_catalog, TABLE_DIR / "abm_scenario_catalog.csv")
    save_table(cal_report,    TABLE_DIR / "abm_calibration_report.csv")
    save_table(summary,       TABLE_DIR / "abm_strategy_yearly_summary.csv")
    save_table(comparison,    TABLE_DIR / "abm_2028_strategy_comparison.csv")
    save_table(pressure_leaders, TABLE_DIR / "abm_pressure_condition_top3.csv")
    save_table(pressure_diagnostic, TABLE_DIR / "abm_full_combo_diagnostic.csv")
    save_table(sensitivity,   TABLE_DIR / "abm_monte_carlo_runs.csv")
    save_table(sensitivity_summary, TABLE_DIR / "abm_monte_carlo_summary.csv")
    save_table(emergence_metrics, TABLE_DIR / "abm_true_emergence_metrics.csv")
    save_table(emergence_timeseries, TABLE_DIR / "abm_true_emergence_timeseries.csv")

    figures = make_plots(
        summary,
        comparison,
        pressure_leaders,
        pressure_diagnostic,
        sensitivity,
        base_df,
        emergence_timeseries,
    )
    report  = write_report(
        summary,
        comparison,
        pressure_leaders,
        pressure_diagnostic,
        sensitivity_summary,
        cal_report,
        emergence_metrics,
        figures,
        scenario_catalog,
    )

    # Print pressure-conditional winners
    print("\nConditional top strategies by brand and pressure:")
    print(
        pressure_leaders[pressure_leaders["pressure_rank"].eq(1.0)][
            [
                "brand",
                "pressure_profile_label",
                "strategy_combo_label",
                "strategy_score",
                "revenue_lift_vs_pressure_baseline_pct",
                "op_margin_lift_vs_pressure_baseline_pp",
            ]
        ].to_string(index=False)
    )

    meta = {
        "module":         "ABM-PLPS-TrueMesa",
        "mesa_version":   "3.x",
        "agent_count":    len(base_df) + city_count + city_count + 1,
        "n_yum_city_brand_agents": int(len(base_df)),
        "n_competitor_agents": city_count,
        "n_consumer_pool_agents": city_count,
        "n_government_agents": 1,
        "city_count":     city_count,
        "scenario_count": int(len(scenario_catalog)),
        "strategy_combo_count": int(scenario_catalog["strategy_combo_id"].nunique()),
        "pressure_profile_count": int(scenario_catalog["pressure_profile_id"].nunique()),
        "input_rows":     int(len(base_df)),
        "agent_result_rows": int(len(agent_results)),
        "competitor_result_rows": int(len(competitor_results)),
        "consumer_pool_result_rows": int(len(consumer_results)),
        "scenarios":      SCENARIO_ORDER,
        "calibration":    calibration,
        "sensitivity_scenarios": sensitivity_scenarios,
        "emergence_mechanisms": [
            "consumer_utility_logit",
            "explicit_competitor_price_cut_response",
            "yum_price_war_contagion",
            "expansion_peer_diffusion",
            "membership_network_effect",
            "government_policy_shock",
            "strategy_execution_complexity",
            "pressure_fit_penalty_bonus",
        ],
        "scenario_catalog": str(TABLE_DIR / "abm_scenario_catalog.csv"),
        "pressure_condition_top3": str(TABLE_DIR / "abm_pressure_condition_top3.csv"),
        "full_combo_diagnostic": str(TABLE_DIR / "abm_full_combo_diagnostic.csv"),
        "competitor_agent_results": str(TABLE_DIR / "abm_competitor_agent_results.csv"),
        "consumer_pool_results": str(TABLE_DIR / "abm_consumer_pool_results.csv"),
        "emergence_metrics": str(TABLE_DIR / "abm_true_emergence_metrics.csv"),
        "emergence_timeseries": str(TABLE_DIR / "abm_true_emergence_timeseries.csv"),
        "report":  str(report),
        "figures": [str(p) for p in figures],
    }
    write_json(OUTPUT_DIR / "abm_run_metadata.json", meta)
    print(f"\nABM-True-Mesa complete - {len(agent_results)} agent-year rows")
    return meta


if __name__ == "__main__":
    main()
