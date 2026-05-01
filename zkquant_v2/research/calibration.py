from __future__ import annotations

import numpy as np
import pandas as pd


def brier_score(frame: pd.DataFrame, prob_col: str, label_col: str) -> float:
    if frame.empty:
        return 0.0
    prob = pd.to_numeric(frame[prob_col], errors="coerce").clip(0.0, 1.0)
    label = pd.to_numeric(frame[label_col], errors="coerce")
    mask = prob.notna() & label.notna()
    if not mask.any():
        return 0.0
    return float(((prob.loc[mask] - label.loc[mask]) ** 2).mean())


def calibration_table(frame: pd.DataFrame, prob_col: str, label_col: str, bins: int = 10) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["bin", "count", "avg_prob", "empirical_rate", "abs_gap"])
    prob = pd.to_numeric(frame[prob_col], errors="coerce").clip(0.0, 1.0)
    label = pd.to_numeric(frame[label_col], errors="coerce")
    valid = pd.DataFrame({"prob": prob, "label": label}).dropna()
    if valid.empty:
        return pd.DataFrame(columns=["bin", "count", "avg_prob", "empirical_rate", "abs_gap"])
    valid["bin"] = pd.cut(valid["prob"], bins=np.linspace(0.0, 1.0, bins + 1), include_lowest=True, labels=False)
    grouped = valid.groupby("bin", dropna=False)
    table = grouped.agg(count=("label", "size"), avg_prob=("prob", "mean"), empirical_rate=("label", "mean")).reset_index()
    table["abs_gap"] = (table["avg_prob"] - table["empirical_rate"]).abs()
    return table


def expected_calibration_error(frame: pd.DataFrame, prob_col: str, label_col: str, bins: int = 10) -> float:
    table = calibration_table(frame, prob_col, label_col, bins=bins)
    if table.empty:
        return 0.0
    total = float(table["count"].sum())
    if total <= 0:
        return 0.0
    return float((table["count"] / total * table["abs_gap"]).sum())
