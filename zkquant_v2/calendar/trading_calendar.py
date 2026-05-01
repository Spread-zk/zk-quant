from __future__ import annotations

import pandas as pd


def _normalize_dates(values: pd.Series | pd.Index | list[object]) -> pd.DatetimeIndex:
    dates = pd.to_datetime(pd.Series(values)).dropna().dt.normalize().unique()
    return pd.DatetimeIndex(sorted(dates))


def build_trading_calendar(frame: pd.DataFrame, date_col: str = "date") -> pd.DatetimeIndex:
    if frame.empty:
        return pd.DatetimeIndex([])
    return _normalize_dates(frame[date_col])


def expand_to_trading_calendar(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex | None = None,
    instrument_col: str = "instrument",
    date_col: str = "date",
) -> pd.DataFrame:
    """Expand each instrument to every date in the trading calendar.

    Missing rows are kept as explicit non-price rows so suspension/tradability
    logic can see them instead of silently dropping them.
    """

    if frame.empty:
        return frame.copy()
    if instrument_col not in frame.columns or date_col not in frame.columns:
        raise ValueError(f"frame requires {instrument_col} and {date_col}")
    df = frame.copy()
    df[date_col] = pd.to_datetime(df[date_col]).dt.normalize()
    cal = calendar if calendar is not None else build_trading_calendar(df, date_col=date_col)
    instruments = pd.Index(sorted(df[instrument_col].dropna().unique()), name=instrument_col)
    full_index = pd.MultiIndex.from_product([instruments, cal], names=[instrument_col, date_col])
    expanded = df.set_index([instrument_col, date_col]).sort_index()
    expanded = expanded.reindex(full_index)
    expanded["has_price_row"] = expanded["open"].notna() if "open" in expanded.columns else False
    return expanded.reset_index()


def next_session(calendar: pd.DatetimeIndex, date: object, offset: int = 1) -> pd.Timestamp | None:
    if offset < 1:
        raise ValueError("offset must be >= 1")
    if len(calendar) == 0:
        return None
    ts = pd.Timestamp(date).normalize()
    pos = calendar.searchsorted(ts, side="right")
    target = pos + offset - 1
    if target >= len(calendar):
        return None
    return pd.Timestamp(calendar[target])


def previous_session(calendar: pd.DatetimeIndex, date: object, offset: int = 1) -> pd.Timestamp | None:
    if offset < 1:
        raise ValueError("offset must be >= 1")
    if len(calendar) == 0:
        return None
    ts = pd.Timestamp(date).normalize()
    pos = calendar.searchsorted(ts, side="left") - offset
    if pos < 0:
        return None
    return pd.Timestamp(calendar[pos])
