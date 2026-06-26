from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FINAL_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = FINAL_DIR / "data"
MODEL_READY_DIR = DATA_DIR / "model_ready"
MANIFEST_DIR = FINAL_DIR / "manifest"
SRC_DIR = FINAL_DIR / "src"


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def save_table(df: pd.DataFrame, path: Path, index: bool = False) -> Path:
    ensure_dirs(path.parent)
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


def write_text(path: Path, text: str) -> Path:
    ensure_dirs(path.parent)
    path.write_text(text, encoding="utf-8")
    return path


def write_json(path: Path, payload: dict) -> Path:
    ensure_dirs(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
        }
    )


def save_figure(path: Path) -> Path:
    ensure_dirs(path.parent)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path


def minmax(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    lo = s.min()
    hi = s.max()
    if np.isclose(hi, lo):
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - lo) / (hi - lo)


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    w = pd.to_numeric(weights, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    total = w.sum()
    if total <= 0:
        return float(np.mean(v)) if len(v) else 0.0
    return float(np.average(v, weights=w))


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator is None or abs(float(denominator)) < 1e-12:
        return default
    return float(numerator) / float(denominator)


def regression_metrics(actual: Iterable[float], predicted: Iterable[float]) -> dict[str, float]:
    a = np.asarray(list(actual), dtype=float)
    p = np.asarray(list(predicted), dtype=float)
    err = p - a
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    # Use |actual| > 1.0 as MAPE threshold so near-zero values (like 0% SSSG or 1% margin)
    # don't inflate MAPE to meaningless levels (e.g., 981%) for percentage targets.
    mask = np.abs(a) > 1.0
    mape = float(np.mean(np.abs(err[mask] / a[mask])) * 100) if mask.any() else np.nan
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    r2 = 1.0 - safe_divide(ss_res, ss_tot, default=np.nan) if ss_tot > 1e-12 else np.nan
    return {"rmse": rmse, "mae": mae, "mape_pct": mape, "r2": r2}


def direction_accuracy(periods: pd.Series, actual: pd.Series, predicted: pd.Series) -> float:
    frame = pd.DataFrame({"period": periods, "actual": actual, "predicted": predicted}).dropna()
    if len(frame) < 2:
        return np.nan
    frame = frame.sort_values("period")
    prev_actual = frame["actual"].shift(1)
    # Direction: did the model correctly predict whether this period is above/below last period?
    actual_delta = frame["actual"] - prev_actual
    pred_delta = frame["predicted"] - prev_actual
    mask = actual_delta.notna() & pred_delta.notna() & prev_actual.notna()
    if mask.sum() == 0:
        return np.nan
    return float((np.sign(actual_delta[mask]) == np.sign(pred_delta[mask])).mean())


def markdown_table(df: pd.DataFrame, max_rows: int = 12) -> str:
    display = df.head(max_rows).copy()
    try:
        return display.to_markdown(index=False)
    except Exception:
        return "\n".join(
            [
                "| " + " | ".join(map(str, display.columns)) + " |",
                "| " + " | ".join(["---"] * len(display.columns)) + " |",
                *[
                    "| " + " | ".join(map(str, row)) + " |"
                    for row in display.astype(str).to_numpy()
                ],
            ]
        )
