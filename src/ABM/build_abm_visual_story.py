"""
Core conclusion:
Focused strategy bundles outperform the full-combo policy, and the winning bundle
switches with pressure regime.

Figure archetype:
Asymmetric mixed-modality figure set with one text-led hero board and two
supporting quantitative boards.

Target journal/output:
Report / slide-ready static figures with editable vector export.

Backend: Python

Final size:
Wide presentation/report boards, exported as SVG/PDF/TIFF/PNG.

Panel map:
  Figure 1: all-combo atlas for both brands
  Figure 2: winner storyboard cards for 8 brand-pressure cells
  Figure 3: evidence board (full-combo gap + winner ingredient frequency + text)

Evidence hierarchy:
  hero evidence:
    pressure-conditional winner matrix with metrics and strategy composition
  validation evidence:
    all-combo score atlas and full-combo gap bars
  controls/robustness:
    calibration anchors and Monte Carlo summary note

Statistics needed:
  baseline calibration anchors; conditional winner lifts; full-combo score gap

Source data needed:
  abm_2028_strategy_comparison.csv
  abm_pressure_condition_top3.csv
  abm_full_combo_diagnostic.csv
  abm_scenario_catalog.csv
  abm_calibration_report.csv

Image-integrity notes:
  All visuals are programmatic summaries of existing result tables; no raster
  image manipulation is used.

Reviewer risk:
  Avoid raw long labels, avoid label overlaps, and separate full-space overview
  from top-winner storytelling.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd


FINAL_DIR = Path(__file__).resolve().parents[2]
ABM_DIR = FINAL_DIR / "manifest" / "ABM"
TABLE_DIR = ABM_DIR / "tables"
FIG_DIR = ABM_DIR / "figures"

BRAND_ORDER = ["KFC", "Pizza Hut"]
PRESSURE_ORDER = [
    "No pressure",
    "Price-war pressure",
    "Delivery-cost pressure",
    "Compound pressure",
]

PRESSURE_SHORT = {
    "No pressure": "Calm market",
    "Price-war pressure": "Price war",
    "Delivery-cost pressure": "Delivery cost",
    "Compound pressure": "Compound",
}

PRESSURE_COLORS = {
    "No pressure": "#8AA367",
    "Price-war pressure": "#C64A4A",
    "Delivery-cost pressure": "#D58A2D",
    "Compound pressure": "#556FB5",
}

LEVER_RANK = {
    "ai_store_ops": 0,
    "membership_personalization": 1,
    "lower_tier_franchise_expansion": 2,
    "delivery_control_upgrade": 3,
    "pizza_hut_ownership_close": 4,
}

BRAND_COLORS = {
    "KFC": {
        "main": "#2E4D8B",
        "soft": "#E9EEF8",
        "ink": "#1E2D52",
    },
    "Pizza Hut": {
        "main": "#A65266",
        "soft": "#F7E8EE",
        "ink": "#5E2E39",
    },
}

NEUTRAL = {
    "paper": "#FAF8F4",
    "card": "#FDFCF9",
    "line": "#D7D1C7",
    "grid": "#E8E1D7",
    "text": "#242424",
    "muted": "#6C6963",
    "light": "#EFEAE2",
    "gold": "#D4A94F",
    "gold_soft": "#F4E9C8",
}


def apply_publication_style() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 9
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.linewidth"] = 0.9
    plt.rcParams["legend.frameon"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def export_bundle(fig: plt.Figure, stem: Path, dpi: int = 300) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = [
        stem.with_suffix(".svg"),
        stem.with_suffix(".pdf"),
        stem.with_suffix(".png"),
        stem.with_suffix(".tiff"),
    ]
    fig.savefig(outputs[0], bbox_inches="tight")
    fig.savefig(outputs[1], bbox_inches="tight")
    fig.savefig(outputs[2], dpi=dpi, bbox_inches="tight")
    fig.savefig(outputs[3], dpi=600, bbox_inches="tight")
    plt.close(fig)
    return outputs


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.02,
        1.02,
        label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        color=NEUTRAL["text"],
        ha="left",
        va="bottom",
    )


def draw_rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.0,
    radius: float = 0.04,
    alpha: float = 1.0,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


def load_inputs() -> dict[str, pd.DataFrame]:
    return {
        "comparison": pd.read_csv(TABLE_DIR / "abm_2028_strategy_comparison.csv"),
        "top3": pd.read_csv(TABLE_DIR / "abm_pressure_condition_top3.csv"),
        "diagnostic": pd.read_csv(TABLE_DIR / "abm_full_combo_diagnostic.csv"),
        "catalog": pd.read_csv(TABLE_DIR / "abm_scenario_catalog.csv"),
        "calibration": pd.read_csv(TABLE_DIR / "abm_calibration_report.csv"),
    }


def strategy_short(token: str) -> str:
    token = str(token).strip()
    explicit = {
        "ai_store_ops": "AI",
        "membership_personalization": "MEM",
        "lower_tier_franchise_expansion": "LT",
        "delivery_control_upgrade": "DLV",
        "pizza_hut_ownership_close": "PH",
        "baseline": "BASE",
    }
    if token in explicit:
        return explicit[token]
    words = [w for w in token.replace("-", "_").split("_") if w]
    if not words:
        return token[:4].upper()
    return "".join(w[0].upper() for w in words[:3])


def readable_combo_label(active_levers: str) -> str:
    if active_levers == "baseline":
        return "BASE"
    parts = [strategy_short(x) for x in active_levers.split(",") if x.strip()]
    return "+".join(parts)


def lever_catalog(catalog: pd.DataFrame) -> list[tuple[str, str, str]]:
    subset = (
        catalog[
            (catalog["pressure_profile_id"] == "no_pressure")
            & (catalog["lever_count"] == 1)
            & (catalog["active_levers"] != "baseline")
        ][["active_levers", "strategy_combo_label"]]
        .drop_duplicates()
        .assign(
            lever_rank=lambda x: x["active_levers"].map(lambda token: LEVER_RANK.get(str(token).strip(), 99)),
        )
        .sort_values(["lever_rank", "strategy_combo_label"])
    )
    items = []
    for _, row in subset.iterrows():
        lever = str(row["active_levers"]).strip()
        items.append((lever, strategy_short(lever), str(row["strategy_combo_label"])))
    return items


def winner_table(top3: pd.DataFrame) -> pd.DataFrame:
    winners = top3[top3["pressure_rank"].eq(1.0)].copy()
    winners["combo_short"] = winners["strategy_combo_label"].map(
        lambda x: "+".join(strategy_short(tok) for tok in str(x).replace(" + ", ",").split(","))
        if " + " not in str(x)
        else "+".join(strategy_short(tok.strip().lower().replace(" ", "_").replace("-", "_")) for tok in [])
    )
    return winners


def combo_tokens_from_label(label: str, catalog_row: pd.Series) -> list[str]:
    active = str(catalog_row["active_levers"])
    if active == "baseline":
        return []
    return [strategy_short(token.strip()) for token in active.split(",") if token.strip()]


def build_combo_metadata(catalog: pd.DataFrame) -> pd.DataFrame:
    base = catalog[
        (catalog["pressure_profile_id"] == "no_pressure")
        & (catalog["strategy_combo_id"] != "baseline_strategy")
    ][
        [
            "strategy_combo_id",
            "strategy_combo_label",
            "lever_count",
            "active_levers",
        ]
    ].drop_duplicates().copy()
    base["combo_short"] = base["active_levers"].map(readable_combo_label)
    base["combo_tokens"] = base["active_levers"].map(
        lambda s: [] if s == "baseline" else [strategy_short(x.strip()) for x in str(s).split(",") if x.strip()]
    )
    return base[
        [
            "strategy_combo_id",
            "strategy_combo_label",
            "combo_short",
            "combo_tokens",
            "lever_count",
            "active_levers",
        ]
    ]


def make_brand_cmap(main_hex: str) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "brand_cmap",
        [NEUTRAL["paper"], NEUTRAL["gold_soft"], main_hex],
    )


def build_combo_atlas(comparison: pd.DataFrame, combo_meta: pd.DataFrame, catalog: pd.DataFrame) -> list[Path]:
    score_source = comparison[comparison["strategy_combo_id"] != "baseline_strategy"].copy()
    lever_names = lever_catalog(catalog)
    lever_order = [abbr for _, abbr, _ in lever_names]
    max_score = float(score_source["strategy_score"].max())
    norm = Normalize(vmin=0.0, vmax=max_score)
    max_rows = max(
        combo_meta["strategy_combo_id"].nunique(),
        score_source["strategy_combo_id"].nunique(),
    )
    fig_height = 4.0 + 0.14 * max_rows * len(BRAND_ORDER)
    fig = plt.figure(figsize=(13.6, fig_height), facecolor="white")
    gs = fig.add_gridspec(
        3,
        3,
        height_ratios=[0.14, 1.0, 1.0],
        width_ratios=[2.0, 4.85, 0.24],
        hspace=0.14,
        wspace=0.05,
    )

    ax_title = fig.add_subplot(gs[0, :2])
    ax_title.axis("off")
    ax_title.text(
        0.0,
        0.82,
        "Pressure-conditional strategy atlas",
        fontsize=23,
        fontweight="bold",
        color=NEUTRAL["text"],
        ha="left",
    )
    ax_title.text(
        0.0,
        0.34,
        "All non-baseline bundles are shown. Left: composition matrix. Right: score under each pressure regime.",
        fontsize=10.8,
        color=NEUTRAL["muted"],
        ha="left",
    )
    draw_rounded_box(
        ax_title,
        0.74,
        0.26,
        0.22,
        0.46,
        fc=NEUTRAL["gold_soft"],
        ec=NEUTRAL["gold"],
        lw=1.0,
        radius=0.045,
    )
    ax_title.text(
        0.85,
        0.49,
        f"{combo_meta['strategy_combo_id'].nunique()} bundles per brand",
        transform=ax_title.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color=NEUTRAL["text"],
        ha="center",
        va="center",
    )

    cax = fig.add_subplot(gs[1:, 2])

    last_im = None
    for row_idx, brand in enumerate(BRAND_ORDER, start=1):
        brand_color = BRAND_COLORS[brand]["main"]
        brand_soft = BRAND_COLORS[brand]["soft"]
        brand_ink = BRAND_COLORS[brand]["ink"]

        brand_scores = score_source[score_source["brand"] == brand].copy()
        mean_scores = (
            brand_scores.groupby("strategy_combo_id", as_index=False)["strategy_score"]
            .mean()
            .rename(columns={"strategy_score": "mean_strategy_score"})
        )
        brand_meta = combo_meta.merge(mean_scores, on="strategy_combo_id", how="left")
        brand_meta = brand_meta.sort_values(
            ["lever_count", "mean_strategy_score", "combo_short"],
            ascending=[True, False, True],
        ).reset_index(drop=True)
        brand_order = brand_meta["strategy_combo_id"].tolist()
        winners_for_brand = set(
            brand_scores.groupby("pressure_profile_label")["strategy_score"]
            .idxmax()
            .map(lambda idx: str(brand_scores.loc[idx, "strategy_combo_id"]))
            .tolist()
        )
        matrix = (
            brand_scores.pivot_table(
                index="strategy_combo_id",
                columns="pressure_profile_label",
                values="strategy_score",
                aggfunc="mean",
            )
            .reindex(index=brand_order, columns=PRESSURE_ORDER)
        )

        ax_combo = fig.add_subplot(gs[row_idx, 0])
        ax_heat = fig.add_subplot(gs[row_idx, 1])

        ax_combo.set_facecolor("white")
        ax_heat.set_facecolor("white")

        n_rows = len(brand_meta)
        ax_combo.set_xlim(-3.85, len(lever_order) - 0.1)
        ax_combo.set_ylim(n_rows - 0.5, -0.8)
        ax_combo.axis("off")

        ax_combo.text(
            -3.7,
            -0.55,
            brand,
            fontsize=14.5,
            fontweight="bold",
            color=brand_ink,
            ha="left",
            va="bottom",
        )
        ax_combo.text(
            -1.62,
            -0.55,
            "bundle",
            fontsize=9.0,
            fontweight="bold",
            color=NEUTRAL["muted"],
            ha="left",
            va="bottom",
        )

        for j, lever_abbr in enumerate(lever_order):
            ax_combo.text(
                j,
                -0.55,
                lever_abbr,
                fontsize=9.5,
                fontweight="bold",
                color=NEUTRAL["muted"],
                ha="center",
                va="bottom",
            )

        group_bounds: list[tuple[float, float, int]] = []
        group_start = 0
        for i, (_, row) in enumerate(brand_meta.iterrows()):
            y = i
            combo_short = str(row["combo_short"])
            tokens = set(row["combo_tokens"])
            is_winner_row = row["strategy_combo_id"] in winners_for_brand
            ax_combo.text(
                -1.62,
                y,
                combo_short,
                fontsize=7.9,
                fontweight="bold" if is_winner_row else "normal",
                color=brand_ink if is_winner_row else NEUTRAL["text"],
                ha="left",
                va="center",
            )
            if is_winner_row:
                ax_combo.plot([-2.25, -2.05], [y, y], color=NEUTRAL["gold"], linewidth=2.4, solid_capstyle="round")
            for j, lever_abbr in enumerate(lever_order):
                is_on = lever_abbr in tokens
                fill = brand_color if is_on else NEUTRAL["light"]
                edge = brand_color if is_on else NEUTRAL["line"]
                draw_rounded_box(
                    ax_combo,
                    j - 0.34,
                    y - 0.22,
                    0.68,
                    0.44,
                    fc=fill,
                    ec=edge,
                    lw=0.7,
                    radius=0.08,
                    alpha=1.0 if is_on else 0.9,
                )
            if i < n_rows - 1 and int(row["lever_count"]) != int(brand_meta.iloc[i + 1]["lever_count"]):
                group_bounds.append((group_start, i, int(row["lever_count"])))
                group_start = i + 1
        group_bounds.append((group_start, n_rows - 1, int(brand_meta.iloc[-1]["lever_count"])))

        boundaries = [end + 0.5 for _, end, _ in group_bounds[:-1]]
        for start, end, lever_count in group_bounds:
            y_mid = 0.5 * (start + end)
            height = end - start + 1
            ax_combo.add_patch(
                Rectangle(
                    (-3.75, start - 0.5),
                    0.58,
                    height,
                    facecolor=brand_soft,
                    edgecolor="none",
                    alpha=0.55,
                    zorder=0,
                )
            )
            ax_combo.text(
                -3.46,
                y_mid,
                str(lever_count),
                fontsize=10.2,
                fontweight="bold",
                color=brand_color,
                ha="center",
                va="center",
            )
            ax_combo.text(
                -3.05,
                y_mid,
                "lever" if lever_count == 1 else "levers",
                fontsize=7.2,
                color=NEUTRAL["muted"],
                ha="left",
                va="center",
            )

        im = ax_heat.imshow(matrix.values, aspect="auto", cmap=make_brand_cmap(brand_color), norm=norm)
        last_im = im
        ax_heat.set_xticks(np.arange(len(PRESSURE_ORDER)))
        ax_heat.set_xticklabels(PRESSURE_SHORT.values(), fontsize=9.8, fontweight="bold")
        ax_heat.set_yticks(np.arange(n_rows))
        ax_heat.set_yticklabels([""] * n_rows)
        ax_heat.tick_params(axis="y", length=0)
        ax_heat.tick_params(axis="x", length=0)
        ax_heat.spines["left"].set_visible(False)
        ax_heat.spines["right"].set_visible(False)
        ax_heat.spines["top"].set_visible(False)

        for boundary in boundaries:
            ax_combo.axhline(boundary, color=NEUTRAL["line"], linewidth=0.9)
            ax_heat.axhline(boundary, color=NEUTRAL["line"], linewidth=0.9)

        for x in range(len(PRESSURE_ORDER) + 1):
            ax_heat.axvline(x - 0.5, color="white", linewidth=1.2, alpha=0.9)
        for y in range(n_rows + 1):
            ax_heat.axhline(y - 0.5, color="white", linewidth=1.2, alpha=0.75)

        for col_idx, pressure in enumerate(PRESSURE_ORDER):
            col = brand_scores[brand_scores["pressure_profile_label"] == pressure].sort_values(
                "strategy_score",
                ascending=False,
            )
            if col.empty:
                continue
            top_row = str(col.iloc[0]["strategy_combo_id"])
            heat_row = brand_order.index(top_row)
            rect = Rectangle(
                (col_idx - 0.5, heat_row - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor=NEUTRAL["gold"],
                linewidth=2.2,
            )
            ax_heat.add_patch(rect)
            score = float(col.iloc[0]["strategy_score"])
            ax_heat.text(
                col_idx,
                heat_row,
                f"{score:.2f}",
                ha="center",
                va="center",
                fontsize=9.8,
                fontweight="bold",
                color="white" if score > 0.38 else NEUTRAL["text"],
            )

    cb = fig.colorbar(last_im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.7)
    cb.set_label("Strategy score", fontsize=9.8, color=NEUTRAL["muted"])
    add_panel_label(fig.axes[1], "a")

    footer = fig.add_axes([0.08, 0.015, 0.86, 0.055])
    footer.axis("off")
    lever_legend = "  ".join(f"{abbr} = {name}" for _, abbr, name in lever_names)
    footer.text(0.0, 0.62, lever_legend, fontsize=8.7, color=NEUTRAL["muted"], ha="left", va="center")
    footer.text(
        0.0,
        0.16,
        "Gold outlines mark the winner in each pressure column. Sorting is by lever count, then by mean score within brand.",
        fontsize=8.4,
        color=NEUTRAL["muted"],
        ha="left",
        va="center",
    )
    return export_bundle(fig, FIG_DIR / "abm_strategy_atlas")


def build_winner_storyboard(top3: pd.DataFrame, catalog: pd.DataFrame) -> list[Path]:
    winners = top3[top3["pressure_rank"].eq(1.0)].copy()
    combo_meta = build_combo_metadata(catalog).set_index("strategy_combo_label")
    bundle_count = int(combo_meta.index.nunique())

    fig = plt.figure(figsize=(13.2, 8.0), facecolor="white")
    gs = fig.add_gridspec(3, 4, height_ratios=[0.24, 1.0, 1.0], hspace=0.24, wspace=0.16)

    ax_title = fig.add_subplot(gs[0, :])
    ax_title.axis("off")
    ax_title.text(
        0.0,
        0.78,
        "Winning bundles by pressure regime",
        fontsize=22,
        fontweight="bold",
        color=NEUTRAL["text"],
        ha="left",
    )
    ax_title.text(
        0.0,
        0.30,
        f"Hero message: the best bundle changes with pressure.\nEach card is the winner among {bundle_count} bundles for that brand.",
        fontsize=10.8,
        color=NEUTRAL["muted"],
        ha="left",
    )
    draw_rounded_box(
        ax_title,
        0.76,
        0.12,
        0.22,
        0.70,
        fc=NEUTRAL["gold_soft"],
        ec=NEUTRAL["gold"],
        lw=1.1,
        radius=0.05,
    )
    ax_title.text(
        0.87,
        0.54,
        "FULL loses\n8 / 8",
        transform=ax_title.transAxes,
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color=NEUTRAL["text"],
    )

    # column headers
    for col_idx, pressure in enumerate(PRESSURE_ORDER):
        header_ax = fig.add_subplot(gs[1, col_idx], frame_on=False)
        header_ax.axis("off")
        header_ax.text(
            0.5,
            1.08,
            PRESSURE_SHORT[pressure],
            transform=header_ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=PRESSURE_COLORS[pressure],
        )

    positions = {}
    for brand_idx, brand in enumerate(BRAND_ORDER):
        for pressure_idx, pressure in enumerate(PRESSURE_ORDER):
            positions[(brand, pressure)] = (brand_idx + 1, pressure_idx)

    for (brand, pressure), (grid_row, grid_col) in positions.items():
        ax = fig.add_subplot(gs[grid_row, grid_col])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        row = winners[
            (winners["brand"] == brand) & (winners["pressure_profile_label"] == pressure)
        ].iloc[0]
        combo_name = str(row["strategy_combo_label"])
        meta = combo_meta.loc[combo_name]
        combo_short = str(meta["combo_short"])
        tokens = list(meta["combo_tokens"])
        brand_color = BRAND_COLORS[brand]["main"]
        brand_soft = BRAND_COLORS[brand]["soft"]
        pressure_color = PRESSURE_COLORS[pressure]

        draw_rounded_box(ax, 0.02, 0.03, 0.96, 0.94, fc=NEUTRAL["card"], ec=NEUTRAL["line"], lw=1.0, radius=0.04)
        draw_rounded_box(ax, 0.03, 0.84, 0.94, 0.11, fc=pressure_color, ec=pressure_color, lw=0.0, radius=0.03)
        draw_rounded_box(ax, 0.05, 0.73, 0.23, 0.09, fc=brand_soft, ec=brand_color, lw=0.8, radius=0.04)
        ax.text(0.165, 0.775, brand, ha="center", va="center", fontsize=9.3, fontweight="bold", color=brand_color)

        ax.text(0.07, 0.62, combo_short, ha="left", va="center", fontsize=15.5, fontweight="bold", color=NEUTRAL["text"])
        ax.text(0.07, 0.53, combo_name, ha="left", va="center", fontsize=8.5, color=NEUTRAL["muted"])
        ax.text(0.07, 0.46, f"Best among {bundle_count} bundles", ha="left", va="center", fontsize=8.2, color=brand_color)

        ax.text(0.07, 0.34, f"Revenue  +{float(row['revenue_lift_vs_pressure_baseline_pct']):.2f}%", fontsize=11.2, color=NEUTRAL["text"], ha="left")
        ax.text(0.07, 0.25, f"Margin   +{float(row['op_margin_lift_vs_pressure_baseline_pp']):.2f} pp", fontsize=11.2, color=NEUTRAL["text"], ha="left")
        ax.text(0.07, 0.16, f"Score     {float(row['strategy_score']):.3f}", fontsize=10.4, color=NEUTRAL["muted"], ha="left")

        chip_y = 0.08
        chip_x = 0.07
        for token in tokens:
            draw_rounded_box(ax, chip_x, chip_y, 0.12, 0.07, fc=brand_soft, ec=brand_color, lw=0.8, radius=0.03)
            ax.text(chip_x + 0.06, chip_y + 0.035, token, ha="center", va="center", fontsize=8.4, fontweight="bold", color=brand_color)
            chip_x += 0.14

    left_row_ax = fig.add_axes([0.018, 0.17, 0.03, 0.57])
    left_row_ax.axis("off")
    left_row_ax.text(0.95, 0.75, "KFC", rotation=90, ha="right", va="center", fontsize=12, fontweight="bold", color=BRAND_COLORS["KFC"]["main"])
    left_row_ax.text(0.95, 0.24, "Pizza Hut", rotation=90, ha="right", va="center", fontsize=12, fontweight="bold", color=BRAND_COLORS["Pizza Hut"]["main"])

    add_panel_label(fig.axes[1], "b")
    return export_bundle(fig, FIG_DIR / "abm_winner_storyboard")


def build_supporting_evidence(
    diagnostic: pd.DataFrame,
    top3: pd.DataFrame,
    calibration: pd.DataFrame,
    catalog: pd.DataFrame,
) -> list[Path]:
    winners = top3[top3["pressure_rank"].eq(1.0)].copy()
    combo_meta = build_combo_metadata(catalog)
    meta_lookup = combo_meta.set_index("strategy_combo_label")
    bundle_count = int(combo_meta["strategy_combo_id"].nunique())

    freq_rows = []
    for _, row in winners.iterrows():
        brand = str(row["brand"])
        combo_name = str(row["strategy_combo_label"])
        tokens = meta_lookup.loc[combo_name, "combo_tokens"]
        for token in tokens:
            freq_rows.append({"brand": brand, "token": token})
    freq = (
        pd.DataFrame(freq_rows)
        .groupby(["token", "brand"])
        .size()
        .reset_index(name="count")
    )

    calib_growth = float(calibration.loc[calibration["target"] == "revenue_growth_pct", "post_cal"].iloc[0])
    calib_margin = float(calibration.loc[calibration["target"] == "op_margin_pct", "post_cal"].iloc[0])

    diag = diagnostic.copy()
    diag["cell_label"] = diag["brand"] + " | " + diag["pressure_profile_label"]
    diag = diag.sort_values("full_combo_gap_score", ascending=True)
    mean_gap = float(diag["full_combo_gap_score"].mean())
    full_loss_count = int((~diag["full_combo_is_best"]).sum())

    brand_story = {}
    for brand in BRAND_ORDER:
        subset = winners[winners["brand"] == brand]
        token_counter: Counter[str] = Counter()
        for combo_name in subset["strategy_combo_label"]:
            token_counter.update(meta_lookup.loc[str(combo_name), "combo_tokens"])
        top_token, top_token_count = token_counter.most_common(1)[0]
        brand_story[brand] = {
            "unique_bundles": int(subset["strategy_combo_label"].nunique()),
            "top_token": top_token,
            "top_token_count": int(top_token_count),
        }

    fig = plt.figure(figsize=(13.6, 8.2), facecolor="white")
    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.0, 0.92],
        width_ratios=[1.45, 1.05, 0.92],
        hspace=0.28,
        wspace=0.30,
    )

    ax_gap = fig.add_subplot(gs[0, 0])
    ax_freq = fig.add_subplot(gs[0, 1])
    ax_summary = fig.add_subplot(gs[0, 2])
    ax_text = fig.add_subplot(gs[1, :])

    y = np.arange(len(diag))
    bar_colors = [BRAND_COLORS[b]["main"] for b in diag["brand"]]
    ax_gap.barh(y, diag["full_combo_gap_score"], color=bar_colors, alpha=0.9, height=0.65)
    ax_gap.set_yticks(y)
    ax_gap.set_yticklabels(diag["cell_label"], fontsize=8.8)
    ax_gap.set_xlabel("Winner score minus full-combo score")
    ax_gap.set_title("FULL is never optimal", fontsize=13.8, fontweight="bold", loc="left")
    ax_gap.grid(axis="x", color=NEUTRAL["grid"], linewidth=0.8)
    ax_gap.axvline(mean_gap, color=NEUTRAL["gold"], linewidth=1.5, linestyle="--", alpha=0.9)
    for yi, val in enumerate(diag["full_combo_gap_score"]):
        ax_gap.text(float(val) + 0.008, yi, f"{float(val):.2f}", va="center", ha="left", fontsize=8.8, color=NEUTRAL["text"])
    ax_gap.text(
        -0.18,
        1.02,
        "c",
        transform=ax_gap.transAxes,
        fontsize=13,
        fontweight="bold",
        color=NEUTRAL["text"],
        ha="left",
        va="bottom",
    )

    token_order = sorted(freq["token"].unique(), key=lambda x: (-freq[freq["token"] == x]["count"].sum(), x))
    width = 0.34
    x = np.arange(len(token_order))
    for idx, brand in enumerate(BRAND_ORDER):
        brand_counts = [
            int(freq[(freq["token"] == token) & (freq["brand"] == brand)]["count"].sum())
            for token in token_order
        ]
        ax_freq.bar(
            x + (idx - 0.5) * width,
            brand_counts,
            width=width,
            color=BRAND_COLORS[brand]["main"],
            alpha=0.88,
            label=brand,
        )
        for xpos, val in zip(x + (idx - 0.5) * width, brand_counts):
            ax_freq.text(xpos, val + 0.08, str(val), ha="center", va="bottom", fontsize=8.5, color=NEUTRAL["text"])
    ax_freq.set_xticks(x)
    ax_freq.set_xticklabels(token_order, fontsize=9.2, fontweight="bold")
    ax_freq.set_ylim(0, 4.5)
    ax_freq.set_ylabel("Winner-cell count")
    ax_freq.set_title("Winning ingredients across 8 cells", fontsize=13.5, fontweight="bold", loc="left")
    ax_freq.grid(axis="y", color=NEUTRAL["grid"], linewidth=0.8)
    ax_freq.legend(loc="upper right", fontsize=8.8)

    ax_summary.set_xlim(0, 1)
    ax_summary.set_ylim(0, 1)
    ax_summary.axis("off")
    draw_rounded_box(ax_summary, 0.02, 0.02, 0.96, 0.96, fc=NEUTRAL["card"], ec=NEUTRAL["line"], lw=1.0, radius=0.04)
    metric_specs = [
        ("Search space", f"{bundle_count} bundles\nper brand", NEUTRAL["gold_soft"], NEUTRAL["gold"]),
        ("FULL result", f"{full_loss_count} / 8 cells\nFULL loses", BRAND_COLORS["KFC"]["soft"], BRAND_COLORS["KFC"]["main"]),
        ("Average gap", f"+{mean_gap:.3f}\nscore points", BRAND_COLORS["Pizza Hut"]["soft"], BRAND_COLORS["Pizza Hut"]["main"]),
    ]
    y0 = 0.71
    for idx, (title, value, fc, ec) in enumerate(metric_specs):
        box_y = y0 - idx * 0.31
        draw_rounded_box(ax_summary, 0.10, box_y, 0.80, 0.22, fc=fc, ec=ec, lw=1.0, radius=0.04)
        ax_summary.text(0.16, box_y + 0.16, title, fontsize=9.6, fontweight="bold", color=NEUTRAL["muted"], ha="left", va="center")
        ax_summary.text(0.16, box_y + 0.07, value, fontsize=12.0, fontweight="bold", color=NEUTRAL["text"], ha="left", va="center")

    ax_text.set_xlim(0, 1)
    ax_text.set_ylim(0, 1)
    ax_text.axis("off")

    draw_rounded_box(ax_text, 0.01, 0.06, 0.98, 0.88, fc=NEUTRAL["card"], ec=NEUTRAL["line"], lw=1.0, radius=0.03)
    draw_rounded_box(ax_text, 0.03, 0.16, 0.28, 0.66, fc=NEUTRAL["gold_soft"], ec=NEUTRAL["gold"], lw=0.9, radius=0.03)
    draw_rounded_box(ax_text, 0.36, 0.16, 0.28, 0.66, fc=BRAND_COLORS["KFC"]["soft"], ec=BRAND_COLORS["KFC"]["main"], lw=0.9, radius=0.03)
    draw_rounded_box(ax_text, 0.69, 0.16, 0.28, 0.66, fc=BRAND_COLORS["Pizza Hut"]["soft"], ec=BRAND_COLORS["Pizza Hut"]["main"], lw=0.9, radius=0.03)

    ax_text.text(0.05, 0.72, "How to read this", fontsize=11.6, fontweight="bold", color=NEUTRAL["text"], ha="left")
    ax_text.text(
        0.05,
        0.61,
        "This is a regime-switch map.\nRead pressure first,\nthen read the winning bundle.",
        fontsize=9.5,
        color=NEUTRAL["text"],
        ha="left",
        va="top",
        linespacing=1.42,
    )
    ax_text.text(
        0.05,
        0.34,
        f"Calibration anchors remain tight:\nrevenue growth {calib_growth:.3f}%\nmargin {calib_margin:.3f}%",
        fontsize=9.5,
        color=NEUTRAL["text"],
        ha="left",
        va="top",
        linespacing=1.42,
    )

    ax_text.text(0.38, 0.72, "KFC pattern", fontsize=11.6, fontweight="bold", color=BRAND_COLORS["KFC"]["main"], ha="left")
    ax_text.text(
        0.38,
        0.61,
        f"KFC uses {brand_story['KFC']['unique_bundles']} winning bundles\nacross 4 pressure states.\nRecurring ingredient:\n{brand_story['KFC']['top_token']} ({brand_story['KFC']['top_token_count']}/4 cells).",
        fontsize=9.5,
        color=NEUTRAL["text"],
        ha="left",
        va="top",
        linespacing=1.40,
    )

    ax_text.text(0.71, 0.72, "Pizza Hut pattern", fontsize=11.6, fontweight="bold", color=BRAND_COLORS["Pizza Hut"]["main"], ha="left")
    ax_text.text(
        0.71,
        0.61,
        f"Pizza Hut uses {brand_story['Pizza Hut']['unique_bundles']} winning bundles\nacross 4 pressure states.\nRecurring ingredient:\n{brand_story['Pizza Hut']['top_token']} ({brand_story['Pizza Hut']['top_token_count']}/4 cells).",
        fontsize=9.5,
        color=NEUTRAL["text"],
        ha="left",
        va="top",
        linespacing=1.40,
    )

    return export_bundle(fig, FIG_DIR / "abm_supporting_evidence")


def write_visual_brief(top3: pd.DataFrame, diagnostic: pd.DataFrame) -> Path:
    winners = top3[top3["pressure_rank"].eq(1.0)].copy()
    lines = []
    for brand in BRAND_ORDER:
        subset = winners[winners["brand"] == brand].set_index("pressure_profile_label")
        lines.append(f"### {brand}")
        for pressure in PRESSURE_ORDER:
            row = subset.loc[pressure]
            lines.append(
                f"- {pressure}: `{row['strategy_combo_label']}` | 收入 +{float(row['revenue_lift_vs_pressure_baseline_pct']):.2f}% | 利润率 +{float(row['op_margin_lift_vs_pressure_baseline_pp']):.2f}pp | score={float(row['strategy_score']):.3f}"
            )
        lines.append("")

    diag_block = diagnostic[
        ["brand", "pressure_profile_label", "top_strategy_combo_label", "full_combo_gap_score"]
    ].copy()

    def to_markdown_table(df: pd.DataFrame) -> str:
        header = "| " + " | ".join(df.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(df.columns)) + " |"
        rows = [
            "| " + " | ".join(str(v) for v in row) + " |"
            for row in df.itertuples(index=False, name=None)
        ]
        return "\n".join([header, sep] + rows)

    text = f"""# ABM 可视化分析摘要

## 核心结论

- 这组图不再把“全组合空间”和“条件最优故事”混在一张图里讲。
- `abm_strategy_atlas` 负责完整展示组合空间，`abm_winner_storyboard` 负责放大结论，`abm_supporting_evidence` 负责证明 FULL 为什么输。
- 当前可视化把所有非 baseline 组合编码为结构化 chips，而不是长文本堆叠。

## 条件最优组合

""" + "\n".join(lines) + """

## FULL 组合差距

""" + to_markdown_table(diag_block) + """

## 图件清单

- `abm_strategy_atlas.svg/.pdf/.png/.tiff`
- `abm_winner_storyboard.svg/.pdf/.png/.tiff`
- `abm_supporting_evidence.svg/.pdf/.png/.tiff`
"""
    out = ABM_DIR / "abm_visual_analysis_brief.md"
    out.write_text(text, encoding="utf-8")
    return out


def main() -> None:
    apply_publication_style()
    data = load_inputs()
    combo_meta = build_combo_metadata(data["catalog"])

    build_combo_atlas(data["comparison"], combo_meta, data["catalog"])
    build_winner_storyboard(data["top3"], data["catalog"])
    build_supporting_evidence(data["diagnostic"], data["top3"], data["calibration"], data["catalog"])
    brief_path = write_visual_brief(data["top3"], data["diagnostic"])
    print(f"Wrote visual brief: {brief_path}")


if __name__ == "__main__":
    main()
