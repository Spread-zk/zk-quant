from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureConfig:
    momentum_windows: tuple[int, ...] = (3, 5, 10, 20)
    volatility_windows: tuple[int, ...] = (5, 10, 20)
    liquidity_windows: tuple[int, ...] = (5, 20)


BASE_STATIC_FEATURE_COLUMNS = [
    "ret_1d",
    "money_log",
    "turnover",
    "illiquidity",
    "range_pct",
    "close_pos",
    "intraday_ret",
    "gap_ret",
    "excess_change",
    "baseline_score",
]


def feature_columns_for_config(config: FeatureConfig | None = None) -> list[str]:
    cfg = config or FeatureConfig()
    columns = list(BASE_STATIC_FEATURE_COLUMNS)
    columns.extend([f"ret_{window}d" for window in cfg.momentum_windows])
    columns.extend([f"vol_{window}d" for window in cfg.volatility_windows])
    for window in cfg.liquidity_windows:
        columns.extend([f"money_ma{window}_ratio", f"turnover_ma{window}_ratio"])
    columns.extend([f"drawdown_{window}d" for window in cfg.momentum_windows if window >= 5])

    rank_source_cols = [
        "ret_1d",
        *[f"ret_{window}d" for window in cfg.momentum_windows],
        "money_log",
        "turnover",
        "illiquidity",
        "range_pct",
        "close_pos",
        "intraday_ret",
        "gap_ret",
        *[f"vol_{window}d" for window in cfg.volatility_windows],
        *[f"drawdown_{window}d" for window in cfg.momentum_windows if window >= 5],
    ]
    columns.extend([f"{col}_pct_rank" for col in rank_source_cols])

    seen = set()
    deduped = []
    for col in columns:
        if col not in seen:
            seen.add(col)
            deduped.append(col)
    return deduped


BASELINE_FEATURE_COLUMNS = feature_columns_for_config()


def _date_pct_rank(series: pd.Series, ascending: bool = True) -> pd.Series:
    return series.rank(pct=True, ascending=ascending).fillna(0.5)


def _numeric_column(df: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column in df.columns:
        return pd.to_numeric(df[column], errors="coerce")
    return pd.Series(default, index=df.index, dtype=float)


def _rolling_by_instrument(
    group: pd.core.groupby.DataFrameGroupBy,
    column: str,
    window: int,
    method: str,
) -> pd.Series:
    min_periods = max(2, min(5, window))
    series = group[column]
    if method == "mean":
        return series.transform(lambda s: s.rolling(window, min_periods=min_periods).mean())
    if method == "std":
        return series.transform(lambda s: s.rolling(window, min_periods=min_periods).std())
    if method == "max":
        return series.transform(lambda s: s.rolling(window, min_periods=min_periods).max())
    raise ValueError(f"unsupported rolling method: {method}")


def add_baseline_features(
    prices: pd.DataFrame,
    config: FeatureConfig | None = None,
    instrument_col: str = "instrument",
    date_col: str = "date",
) -> pd.DataFrame:
    """Add a simple no-training baseline score using only same-day/past data."""

    cfg = config or FeatureConfig()
    df = prices.copy()
    df[date_col] = pd.to_datetime(df[date_col]).dt.normalize()
    df = df.sort_values([instrument_col, date_col]).reset_index(drop=True)

    group = df.groupby(instrument_col, sort=False)
    close = _numeric_column(df, "adj_close") if "adj_close" in df.columns else _numeric_column(df, "close")
    open_ = _numeric_column(df, "open")
    high = _numeric_column(df, "high")
    low = _numeric_column(df, "low")
    preclose = _numeric_column(df, "adj_preclose") if "adj_preclose" in df.columns else _numeric_column(df, "preclose")

    if "preclose" in df.columns:
        df["ret_1d"] = close / preclose - 1.0
    else:
        df["ret_1d"] = close / group["close"].shift(1) - 1.0

    for window in cfg.momentum_windows:
        df[f"ret_{window}d"] = close / group["close"].shift(window) - 1.0

    money = _numeric_column(df, "money", 0.0).fillna(0.0)
    df["money_log"] = np.log1p(money)
    df["turnover"] = _numeric_column(df, "huanshoulv", 0.0).fillna(0.0)
    df["illiquidity"] = df["ret_1d"].abs() / (money + 1.0)
    df["range_pct"] = high / low - 1.0
    df["close_pos"] = (close - low) / (high - low).replace(0, np.nan)
    raw_close = _numeric_column(df, "close")
    raw_preclose = _numeric_column(df, "preclose")
    df["intraday_ret"] = raw_close / open_ - 1.0
    df["gap_ret"] = open_ / raw_preclose - 1.0
    df["excess_change"] = _numeric_column(df, "excess_change", 0.0).fillna(0.0)

    for window in cfg.volatility_windows:
        df[f"vol_{window}d"] = _rolling_by_instrument(group, "ret_1d", window, "std")
    for window in cfg.liquidity_windows:
        money_ma = _rolling_by_instrument(group, "money", window, "mean")
        turnover_ma = _rolling_by_instrument(group, "turnover", window, "mean")
        df[f"money_ma{window}_ratio"] = money / money_ma - 1.0
        df[f"turnover_ma{window}_ratio"] = df["turnover"] / turnover_ma - 1.0
    for window in cfg.momentum_windows:
        if window >= 5:
            rolling_high = _rolling_by_instrument(group, "close", window, "max")
            df[f"drawdown_{window}d"] = close / rolling_high - 1.0

    by_date = df.groupby(date_col, sort=False)
    rank_ascending_overrides = {"illiquidity": False}
    for col in feature_columns_for_config(cfg):
        if col in df.columns and not col.endswith("_pct_rank") and col != "baseline_score":
            ascending = rank_ascending_overrides.get(col, True)
            df[f"{col}_pct_rank"] = by_date[col].transform(lambda s, asc=ascending: _date_pct_rank(s, ascending=asc))

    ret_5_col = "ret_5d_pct_rank" if "ret_5d_pct_rank" in df.columns else "ret_1d_pct_rank"
    ret_20_col = "ret_20d_pct_rank" if "ret_20d_pct_rank" in df.columns else ret_5_col
    vol_20_col = "vol_20d_pct_rank" if "vol_20d_pct_rank" in df.columns else None
    df["baseline_score"] = (
        0.30 * df[ret_5_col].fillna(0.5)
        + 0.20 * df[ret_20_col].fillna(0.5)
        + 0.20 * df["money_log_pct_rank"].fillna(0.5)
        + 0.10 * df["turnover_pct_rank"].fillna(0.5)
        + 0.10 * df["illiquidity_pct_rank"].fillna(0.5)
        + 0.05 * df["close_pos_pct_rank"].fillna(0.5)
        + 0.05 * (1.0 - df[vol_20_col].fillna(0.5) if vol_20_col else 0.5)
    )
    return df.replace([np.inf, -np.inf], np.nan)
