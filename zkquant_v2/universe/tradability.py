from __future__ import annotations

import numpy as np
import pandas as pd


def _num(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(default, index=df.index, dtype=float)


def add_tradability_flags(
    frame: pd.DataFrame,
    min_money: float = 20_000_000.0,
    limit_tolerance: float = 0.001,
) -> pd.DataFrame:
    """Attach conservative daily tradeability flags.

    This is an MVP proxy. Once `stk_limit`, `suspend_d`, and auction tables are
    available, those tables should drive the same output columns.
    """

    df = frame.copy()
    open_ = _num(df, "open")
    high = _num(df, "high")
    low = _num(df, "low")
    close = _num(df, "close")
    volume = _num(df, "volume", 0.0).fillna(0.0)
    money = _num(df, "money", 0.0).fillna(0.0)
    preclose = _num(df, "preclose")
    up_limit = _num(df, "up_limit")
    down_limit = _num(df, "down_limit")
    external_suspended = (
        df["is_suspended_external"].fillna(False).astype(bool)
        if "is_suspended_external" in df.columns
        else pd.Series(False, index=df.index)
    )

    price_valid = (open_ > 0) & (high > 0) & (low > 0) & (close > 0)
    has_trade = (volume > 0) & (money >= min_money)
    df["is_price_valid"] = price_valid.fillna(False)
    df["is_suspended"] = ((~has_trade) | external_suspended).fillna(True)

    if up_limit.notna().any():
        near_up = open_ >= up_limit * (1.0 - limit_tolerance)
    else:
        near_up = open_ >= preclose * (1.10 - limit_tolerance)
    if down_limit.notna().any():
        near_down = open_ <= down_limit * (1.0 + limit_tolerance)
    else:
        near_down = open_ <= preclose * (0.90 + limit_tolerance)

    one_price = (open_ == high) & (high == low) & (low == close)
    df["limit_up_open"] = near_up.fillna(False)
    df["limit_down_open"] = near_down.fillna(False)
    if up_limit.notna().any() or down_limit.notna().any():
        limit_up_close = close >= up_limit * (1.0 - limit_tolerance)
        limit_down_close = close <= down_limit * (1.0 + limit_tolerance)
    else:
        limit_up_close = close >= preclose * (1.10 - limit_tolerance)
        limit_down_close = close <= preclose * (0.90 + limit_tolerance)
    df["limit_up_close"] = limit_up_close.fillna(False)
    df["limit_down_close"] = limit_down_close.fillna(False)
    df["limit_lock_open"] = (df["limit_up_open"] | df["limit_down_open"] | one_price).fillna(False)
    df["limit_lock_close"] = (df["limit_up_close"] | df["limit_down_close"] | one_price).fillna(False)
    df["tradable_open"] = (df["is_price_valid"] & ~df["is_suspended"] & ~df["limit_lock_open"]).astype(bool)
    df["tradable_close"] = (df["is_price_valid"] & ~df["is_suspended"] & ~df["limit_lock_close"]).astype(bool)
    df["liquidity_ok"] = (money >= min_money).astype(bool)
    return df


def filter_tradable_open(
    frame: pd.DataFrame,
    require_tradable_open: bool = True,
) -> pd.DataFrame:
    if not require_tradable_open or "tradable_open" not in frame.columns:
        return frame.copy()
    return frame.loc[frame["tradable_open"].astype(bool)].reset_index(drop=True)
