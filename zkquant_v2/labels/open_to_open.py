from __future__ import annotations

import numpy as np
import pandas as pd

from zkquant_v2.config import LabelConfig
from zkquant_v2.data_registry import validate_label_timeline


def make_open_to_open_labels(
    prices: pd.DataFrame,
    config: LabelConfig | None = None,
    instrument_col: str = "instrument",
    date_col: str = "date",
    open_col: str = "open",
    dropna: bool = True,
) -> pd.DataFrame:
    """Create next-session open-to-open labels.

    A signal observed on t is assumed to enter at open(t+1) and exit at
    open(t+2).  Future opens are only written to label columns.
    """

    cfg = config or LabelConfig()
    required = {instrument_col, date_col, open_col}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"missing price columns: {sorted(missing)}")

    df = prices.copy()
    df[date_col] = pd.to_datetime(df[date_col]).dt.normalize()
    df[open_col] = pd.to_numeric(df[open_col], errors="coerce")
    df = df.sort_values([instrument_col, date_col]).reset_index(drop=True)

    group = df.groupby(instrument_col, sort=False)
    df["signal_date"] = df[date_col]
    df["trade_date"] = group[date_col].shift(-1)
    df["label_date"] = group[date_col].shift(-2)
    df["entry_open"] = group[open_col].shift(-1)
    df["exit_open"] = group[open_col].shift(-2)
    if "tradable_open" in df.columns:
        df["entry_tradable_open"] = group["tradable_open"].shift(-1).eq(True)
        df["exit_tradable_open"] = group["tradable_open"].shift(-2).eq(True)
    else:
        df["entry_tradable_open"] = True
        df["exit_tradable_open"] = True
    if "auction_open_fill_rate" in df.columns:
        df["entry_fill_rate"] = pd.to_numeric(group["auction_open_fill_rate"].shift(-1), errors="coerce").fillna(0.0)
    else:
        df["entry_fill_rate"] = df["entry_tradable_open"].astype(float)
    if "auction_close_fill_rate" in df.columns:
        df["exit_fill_rate"] = pd.to_numeric(group["auction_close_fill_rate"].shift(-2), errors="coerce").fillna(0.0)
    else:
        df["exit_fill_rate"] = df["exit_tradable_open"].astype(float)

    df["y_open_to_open"] = df["exit_open"] / df["entry_open"] - 1.0
    df["y_cost"] = cfg.cost.total_rate
    df["y_net"] = df["y_open_to_open"] - df["y_cost"]
    df["y_hit"] = (df["y_net"] > cfg.min_hit_return).astype("Int64")
    df["y_bad"] = (df["y_open_to_open"] <= cfg.bad_return_threshold).astype("Int64")
    df["y_fill_rate"] = pd.concat([df["entry_fill_rate"], df["exit_fill_rate"]], axis=1).min(axis=1).clip(0.0, 1.0)
    df["y_unfilled_rate"] = 1.0 - df["y_fill_rate"]
    df["y_fillable"] = ((df["entry_tradable_open"] & df["exit_tradable_open"]) & (df["y_fill_rate"] > 0)).astype("Int64")
    df["y_fill_fail"] = (1 - df["y_fillable"].astype(int)).astype("Int64")
    df["y_utility"] = (
        df["y_net"]
        - cfg.bad_loss_penalty * df["y_bad"].astype(float)
        - cfg.fill_fail_penalty * df["y_fill_fail"].astype(float)
        - cfg.unfilled_penalty * df["y_unfilled_rate"].astype(float)
    )

    label_cols = [
        "trade_date",
        "label_date",
        "entry_open",
        "exit_open",
        "y_open_to_open",
        "y_cost",
        "y_net",
        "y_hit",
        "y_bad",
        "y_fill_rate",
        "y_unfilled_rate",
        "y_fillable",
        "y_fill_fail",
        "y_utility",
    ]
    df[label_cols] = df[label_cols].replace([np.inf, -np.inf], np.nan)

    if dropna:
        df = df.dropna(subset=["trade_date", "label_date", "entry_open", "exit_open", "y_open_to_open"])
        df = df.reset_index(drop=True)

    if not df.empty:
        validate_label_timeline(df)
    return df
