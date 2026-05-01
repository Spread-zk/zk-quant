from __future__ import annotations

import pandas as pd

from zkquant_v2.data_loader import normalize_symbol


SZ_MAINBOARD_PREFIXES = ("000", "001", "002", "003")
SH_MAINBOARD_PREFIXES = ("600", "601", "603", "605")


def is_mainboard_symbol(symbol: object) -> bool:
    text = normalize_symbol(symbol)
    code, _, market = text.partition(".")
    if market == "SZ":
        return code.startswith(SZ_MAINBOARD_PREFIXES)
    if market == "SH":
        return code.startswith(SH_MAINBOARD_PREFIXES)
    return False


def filter_mainboard(
    frame: pd.DataFrame,
    instrument_col: str = "instrument",
    name_col: str = "stock_name",
) -> pd.DataFrame:
    df = frame.copy()
    mask = df[instrument_col].map(is_mainboard_symbol)
    if name_col in df.columns:
        names = df[name_col].astype(str)
        mask &= ~names.str.contains("ST|閫€", case=False, regex=True, na=False)
    return df.loc[mask].reset_index(drop=True)


def apply_basic_tradeable_filter(
    frame: pd.DataFrame,
    min_money: float = 20_000_000.0,
    instrument_col: str = "instrument",
) -> pd.DataFrame:
    df = frame.copy()
    mask = df[instrument_col].notna()
    for col in ("open", "high", "low", "close"):
        if col in df.columns:
            mask &= df[col].notna() & (df[col] > 0)
    if "volume" in df.columns:
        mask &= df["volume"].fillna(0) > 0
    if "money" in df.columns:
        mask &= df["money"].fillna(0) >= min_money
    return df.loc[mask].reset_index(drop=True)
