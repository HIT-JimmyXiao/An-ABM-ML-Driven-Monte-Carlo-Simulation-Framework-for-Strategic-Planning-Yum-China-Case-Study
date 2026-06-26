"""
Build a KFC-only, PPT-style strategy portfolio slide from ABM_true outputs.

Purpose:
  Summarize the full 5-lever combination search into a small decision board:
  for each pressure regime, show the best and worst strategy bundles.

Inputs:
  final/manifest/ABM/tables/abm_2028_strategy_comparison.csv
  final/manifest/ABM/tables/abm_full_combo_diagnostic.csv

Outputs:
  final/manifest/ABM/tables/kfc_strategy_environment_best_worst.csv
  final/manifest/ABM/figures/kfc_strategy_environment_best_worst.{png,svg,pdf}
"""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import pandas as pd


FINAL_DIR = Path(__file__).resolve().parents[2]
ABM_DIR = FINAL_DIR / "manifest" / "ABM"
TABLE_DIR = ABM_DIR / "tables"
FIG_DIR = ABM_DIR / "figures"

PRESSURE_ORDER = [
    "No pressure",
    "Price-war pressure",
    "Delivery-cost pressure",
    "Compound pressure",
]

PRESSURE_TITLES = {
    "No pressure": ("CALM", "Market"),
    "Price-war pressure": ("PRICE WAR", "Margin attack"),
    "Delivery-cost pressure": ("DELIVERY COST", "Fulfillment shock"),
    "Compound pressure": ("COMPOUND", "Price + cost shock"),
}

SHORT_COMBO = {
    "AI": "AI",
    "Membership": "MEM",
    "Lower-tier": "LT",
    "Delivery": "DLV",
    "PH ownership": "PH",
    "Combined BI strategy": "FULL 5-LEVER",
}

LEVER_ID_TO_CHIP = {
    "ai_store_ops": "AI",
    "membership_personalization": "MEM",
    "lower_tier_franchise_expansion": "LT",
    "delivery_control_upgrade": "DLV",
    "pizza_hut_ownership_close": "PH",
}

CHIP_ORDER = ["AI", "MEM", "LT", "DLV", "PH"]


RED = "#E30613"
DEEP_RED = "#B40016"
BLACK = "#171717"
DARK = "#242424"
GRAY = "#6F757D"
MID_GRAY = "#A7ADB4"
LIGHT = "#F5F6F8"
CARD_BG = "#FFFFFF"
LINE = "#E2E5E9"


def fmt_signed(value: float, suffix: str = "") -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.2f}{suffix}"


def compact_combo(label: str) -> str:
    if label in SHORT_COMBO:
        return SHORT_COMBO[label]
    parts = [p.strip() for p in label.split("+")]
    return " + ".join(SHORT_COMBO.get(p, p) for p in parts)


def active_chips(active_levers: str) -> set[str]:
    if not isinstance(active_levers, str):
        return set()
    chips = set()
    for item in active_levers.split(","):
        key = item.strip()
        if key in LEVER_ID_TO_CHIP:
            chips.add(LEVER_ID_TO_CHIP[key])
    return chips


def build_summary() -> pd.DataFrame:
    comparison = pd.read_csv(TABLE_DIR / "abm_2028_strategy_comparison.csv")
    diagnostic = pd.read_csv(TABLE_DIR / "abm_full_combo_diagnostic.csv")

    kfc = comparison[
        (comparison["brand"] == "KFC")
        & (comparison["strategy_combo_id"] != "baseline_strategy")
    ].copy()

    rows: list[pd.Series] = []
    for pressure in PRESSURE_ORDER:
        g = kfc[kfc["pressure_profile_label"] == pressure].copy()
        ranked = g.sort_values("strategy_score", ascending=False).reset_index(drop=True)
        top = ranked.head(3).copy()
        bottom = ranked.tail(2).sort_values("strategy_score", ascending=True).copy()

        for rank, (_, row) in enumerate(top.iterrows(), start=1):
            out = row.copy()
            out["portfolio_rank_type"] = "best"
            out["portfolio_rank"] = rank
            rows.append(out)
        for rank, (_, row) in enumerate(bottom.iterrows(), start=1):
            out = row.copy()
            out["portfolio_rank_type"] = "worst"
            out["portfolio_rank"] = rank
            rows.append(out)

    summary = pd.DataFrame(rows)
    diag = diagnostic[
        (diagnostic["brand"] == "KFC")
        & (diagnostic["pressure_profile_label"].isin(PRESSURE_ORDER))
    ][
        [
            "pressure_profile_label",
            "top_strategy_combo_label",
            "top_strategy_score",
            "full_combo_strategy_score",
            "full_combo_gap_score",
        ]
    ].copy()
    summary = summary.merge(diag, on="pressure_profile_label", how="left")

    keep_cols = [
        "pressure_profile_label",
        "portfolio_rank_type",
        "portfolio_rank",
        "strategy_combo_id",
        "strategy_combo_label",
        "active_levers",
        "lever_count",
        "strategy_score",
        "revenue_lift_vs_pressure_baseline_pct",
        "op_margin_lift_vs_pressure_baseline_pp",
        "success_lift_vs_pressure_baseline_pp",
        "net_new_store_lift_vs_pressure_baseline",
        "top_strategy_combo_label",
        "top_strategy_score",
        "full_combo_strategy_score",
        "full_combo_gap_score",
    ]
    summary = summary[keep_cols]
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(
        TABLE_DIR / "kfc_strategy_environment_best_worst.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return summary


def draw_card(ax, x: float, y: float, w: float, h: float, pressure: str, data: pd.DataFrame) -> None:
    title, subtitle = PRESSURE_TITLES[pressure]
    best = data[data["portfolio_rank_type"] == "best"].sort_values("portfolio_rank")
    worst = data[data["portfolio_rank_type"] == "worst"].sort_values("portfolio_rank")
    winner = best.iloc[0]

    # Soft shadow and card.
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.006, y - 0.008),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.018",
            linewidth=0,
            facecolor="#DDE1E6",
            alpha=0.75,
            zorder=1,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.004,rounding_size=0.018",
            linewidth=1,
            edgecolor=LINE,
            facecolor=CARD_BG,
            zorder=2,
        )
    )

    # Header.
    ax.add_patch(
        FancyBboxPatch(
            (x, y + h - 0.11),
            w,
            0.11,
            boxstyle="round,pad=0.004,rounding_size=0.018",
            linewidth=0,
            facecolor=BLACK,
            zorder=3,
        )
    )
    ax.add_patch(Rectangle((x, y + h - 0.028), w, 0.028, color=RED, zorder=4))
    ax.text(x + 0.018, y + h - 0.045, title, color="white", fontsize=14, fontweight="bold", va="top", zorder=5)
    ax.text(x + 0.018, y + h - 0.080, subtitle, color="#C8CDD3", fontsize=8.5, va="top", zorder=5)

    gap = float(winner["full_combo_gap_score"])
    ax.text(
        x + w - 0.018,
        y + h - 0.056,
        f"Full gap\n{gap:.3f}",
        color="white",
        fontsize=8,
        ha="right",
        va="top",
        zorder=5,
    )

    # Winner DNA chips.
    chips = active_chips(winner["active_levers"])
    chip_y = y + h - 0.148
    chip_x = x + 0.018
    ax.text(x + 0.018, chip_y + 0.032, "WINNER DNA", color=GRAY, fontsize=7.5, fontweight="bold", zorder=5)
    for chip in CHIP_ORDER:
        active = chip in chips
        cw = 0.030 if chip != "MEM" else 0.038
        ax.add_patch(
            FancyBboxPatch(
                (chip_x, chip_y),
                cw,
                0.027,
                boxstyle="round,pad=0.002,rounding_size=0.007",
                linewidth=0.8,
                edgecolor=RED if active else "#D7DADE",
                facecolor=RED if active else LIGHT,
                zorder=4,
            )
        )
        ax.text(
            chip_x + cw / 2,
            chip_y + 0.0135,
            chip,
            color="white" if active else MID_GRAY,
            fontsize=6.5,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=5,
        )
        chip_x += cw + 0.006

    # Best rows.
    ax.text(x + 0.018, y + h - 0.190, "BEST PORTFOLIOS", color=RED, fontsize=8.5, fontweight="bold", zorder=5)
    row_y = y + h - 0.255
    row_h = 0.060
    for _, row in best.iterrows():
        rank = int(row["portfolio_rank"])
        is_top = rank == 1
        if is_top:
            ax.add_patch(Rectangle((x + 0.012, row_y - 0.010), w - 0.024, row_h, color="#FFF0F2", zorder=3))
        ax.add_patch(
            FancyBboxPatch(
                (x + 0.018, row_y + 0.017),
                0.026,
                0.026,
                boxstyle="round,pad=0.002,rounding_size=0.006",
                linewidth=0,
                facecolor=RED if is_top else "#3B3B3B",
                zorder=4,
            )
        )
        ax.text(x + 0.031, row_y + 0.030, str(rank), color="white", fontsize=8, fontweight="bold", ha="center", va="center", zorder=5)
        label = compact_combo(str(row["strategy_combo_label"]))
        ax.text(x + 0.052, row_y + 0.041, label, color=BLACK, fontsize=8.6, fontweight="bold", va="top", zorder=5)
        metric = (
            f"S {float(row['strategy_score']):.3f} | "
            f"Rev {fmt_signed(float(row['revenue_lift_vs_pressure_baseline_pct']), '%')} | "
            f"M {fmt_signed(float(row['op_margin_lift_vs_pressure_baseline_pp']), 'pp')}"
        )
        ax.text(x + 0.052, row_y + 0.015, metric, color=GRAY, fontsize=6.8, va="top", zorder=5)
        row_y -= row_h

    # Worst rows.
    worst_block_y = y + 0.055
    ax.add_patch(Rectangle((x + 0.012, worst_block_y - 0.018), w - 0.024, 0.145, color=LIGHT, zorder=3))
    ax.text(x + 0.018, worst_block_y + 0.109, "AVOID / LOW RETURN", color=BLACK, fontsize=8.3, fontweight="bold", zorder=5)
    row_y = worst_block_y + 0.070
    for _, row in worst.iterrows():
        label = compact_combo(str(row["strategy_combo_label"]))
        label = textwrap.shorten(label, width=25, placeholder="...")
        metric = (
            f"S {float(row['strategy_score']):.3f} | "
            f"Rev {fmt_signed(float(row['revenue_lift_vs_pressure_baseline_pct']), '%')} | "
            f"M {fmt_signed(float(row['op_margin_lift_vs_pressure_baseline_pp']), 'pp')}"
        )
        ax.text(x + 0.020, row_y, label, color=BLACK, fontsize=7.8, fontweight="bold", va="top", zorder=5)
        ax.text(x + 0.020, row_y - 0.024, metric, color=GRAY, fontsize=6.5, va="top", zorder=5)
        row_y -= 0.058


def draw_slide(summary: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": ["Arial", "DejaVu Sans", "sans-serif"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig = plt.figure(figsize=(16, 9), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Background and reference-PPT style red spine.
    ax.add_patch(Rectangle((0, 0), 1, 1, color="#FAFAFB", zorder=0))
    ax.add_patch(Rectangle((0.018, 0.055), 0.014, 0.89, color=RED, zorder=1))
    ax.add_patch(Rectangle((0.036, 0.055), 0.003, 0.89, color=BLACK, zorder=1))

    ax.text(0.058, 0.935, "KFC STRATEGY PORTFOLIO", color=BLACK, fontsize=26, fontweight="bold", va="top")
    ax.text(0.455, 0.935, "PRESSURE TEST", color=RED, fontsize=26, fontweight="bold", va="top")
    ax.text(
        0.058,
        0.885,
        "ABM_true 2028 search: 31 non-baseline investment bundles x 4 strategic environments | score combines revenue, margin, store success and expansion.",
        color=GRAY,
        fontsize=10.5,
        va="top",
    )

    # KPI strip.
    strip_x = 0.725
    strip_y = 0.858
    kpis = [("5", "levers"), ("31", "bundles"), ("4", "environments")]
    for i, (num, label) in enumerate(kpis):
        x = strip_x + i * 0.083
        ax.add_patch(
            FancyBboxPatch(
                (x, strip_y),
                0.073,
                0.070,
                boxstyle="round,pad=0.004,rounding_size=0.015",
                linewidth=0,
                facecolor=BLACK if i == 0 else "#ECEFF3",
                zorder=2,
            )
        )
        ax.text(x + 0.0365, strip_y + 0.046, num, ha="center", va="center", color="white" if i == 0 else BLACK, fontsize=19, fontweight="bold")
        ax.text(x + 0.0365, strip_y + 0.017, label, ha="center", va="center", color="#C9CED5" if i == 0 else GRAY, fontsize=7.7, fontweight="bold")

    # Four pressure cards.
    x0 = 0.055
    gap = 0.018
    card_w = (0.91 - 3 * gap) / 4
    card_y = 0.175
    card_h = 0.635
    for idx, pressure in enumerate(PRESSURE_ORDER):
        x = x0 + idx * (card_w + gap)
        draw_card(ax, x, card_y, card_w, card_h, pressure, summary[summary["pressure_profile_label"] == pressure])

    # Bottom conclusion band.
    ax.add_patch(
        FancyBboxPatch(
            (0.055, 0.055),
            0.91,
            0.085,
            boxstyle="round,pad=0.005,rounding_size=0.017",
            linewidth=0,
            facecolor=BLACK,
            zorder=2,
        )
    )
    ax.add_patch(Rectangle((0.055, 0.055), 0.020, 0.085, color=RED, zorder=3))
    ax.text(0.090, 0.112, "KFC DECISION", color="white", fontsize=9, fontweight="bold", va="center", zorder=4)
    ax.text(
        0.210,
        0.112,
        "Do not stack every initiative. Match the bundle to the environment: LT+DLV in calm markets; AI+MEM in price wars; AI+DLV when delivery cost or compound pressure dominates.",
        color="white",
        fontsize=10.5,
        va="center",
        zorder=4,
    )
    ax.text(0.090, 0.077, "Full 5-lever combo is never the KFC winner in this ABM run.", color="#C9CED5", fontsize=8.8, va="center", zorder=4)

    for ext in ["png", "svg", "pdf"]:
        out = FIG_DIR / f"kfc_strategy_environment_best_worst.{ext}"
        fig.savefig(out, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    summary = build_summary()
    draw_slide(summary)
    print("Wrote:")
    print(TABLE_DIR / "kfc_strategy_environment_best_worst.csv")
    print(FIG_DIR / "kfc_strategy_environment_best_worst.png")
    print(FIG_DIR / "kfc_strategy_environment_best_worst.svg")
    print(FIG_DIR / "kfc_strategy_environment_best_worst.pdf")


if __name__ == "__main__":
    main()
