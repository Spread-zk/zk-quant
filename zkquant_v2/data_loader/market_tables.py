from __future__ import annotations

from pathlib import Path

import pandas as pd

from zkquant_v2.data_loader.csv_loader import normalize_symbol


def _read_optional_csv(path: str | Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    file = Path(path)
    if not file.exists():
        raise FileNotFoundError(f"market table does not exist: {file}")
    return pd.read_csv(file)


def _normalize_key_columns(
    frame: pd.DataFrame,
    instrument_col: str = "instrument",
    date_col: str = "date",
) -> pd.DataFrame:
    df = frame.copy()
    if instrument_col not in df.columns:
        for alt in ("ts_code", "stock_code", "symbol"):
            if alt in df.columns:
                df[instrument_col] = df[alt]
                break
    if date_col not in df.columns:
        for alt in ("trade_date", "ann_date", "datetime"):
            if alt in df.columns:
                df[date_col] = df[alt]
                break
    missing = {instrument_col, date_col} - set(df.columns)
    if missing:
        raise ValueError(f"market table missing key columns: {sorted(missing)}")
    df[instrument_col] = df[instrument_col].map(normalize_symbol)
    df[date_col] = pd.to_datetime(df[date_col].astype(str), errors="coerce").dt.normalize()
    return df.dropna(subset=[instrument_col, date_col])


def normalize_suspend_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["instrument", "date", "is_suspended_external", "suspend_type"])
    df = _normalize_key_columns(frame)
    if "suspend_type" not in df.columns:
        df["suspend_type"] = df.get("suspend_timing", "unknown")
    out = df[["instrument", "date", "suspend_type"]].copy()
    out["is_suspended_external"] = True
    return out.drop_duplicates(["instrument", "date"], keep="last")


def normalize_limit_table(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["instrument", "date", "up_limit", "down_limit"])
    df = _normalize_key_columns(frame)
    rename = {}
    for col in ("up_limit", "down_limit"):
        if col not in df.columns:
            alt = f"{col}_price"
            if alt in df.columns:
                rename[alt] = col
    df = df.rename(columns=rename)
    for col in ("up_limit", "down_limit"):
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[["instrument", "date", "up_limit", "down_limit"]].drop_duplicates(["instrument", "date"], keep="last")


def normalize_auction_table(frame: pd.DataFrame, session: str) -> pd.DataFrame:
    if session not in {"open", "close"}:
        raise ValueError("auction session must be 'open' or 'close'")
    columns = [
        "instrument",
        "date",
        f"auction_{session}_volume",
        f"auction_{session}_amount",
        f"auction_{session}_vwap",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    df = _normalize_key_columns(frame)
    rename = {}
    volume_candidates = ("volume", "vol", "auction_volume")
    amount_candidates = ("amount", "money", "auction_amount")
    vwap_candidates = ("vwap", "auction_vwap")
    for candidate in volume_candidates:
        if candidate in df.columns:
            rename[candidate] = f"auction_{session}_volume"
            break
    for candidate in amount_candidates:
        if candidate in df.columns:
            rename[candidate] = f"auction_{session}_amount"
            break
    for candidate in vwap_candidates:
        if candidate in df.columns:
            rename[candidate] = f"auction_{session}_vwap"
            break
    df = df.rename(columns=rename)
    for col in columns[2:]:
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[columns].drop_duplicates(["instrument", "date"], keep="last")


def merge_market_tables(
    prices: pd.DataFrame,
    suspend_table: pd.DataFrame | None = None,
    limit_table: pd.DataFrame | None = None,
    auction_open_table: pd.DataFrame | None = None,
    auction_close_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    df = prices.copy()
    for table in (normalize_suspend_table(suspend_table) if suspend_table is not None else pd.DataFrame(),):
        if not table.empty:
            df = df.merge(table, on=["instrument", "date"], how="left")
    limit = normalize_limit_table(limit_table) if limit_table is not None else pd.DataFrame()
    if not limit.empty:
        df = df.merge(limit, on=["instrument", "date"], how="left")
    auction_open = normalize_auction_table(auction_open_table, "open") if auction_open_table is not None else pd.DataFrame()
    if not auction_open.empty:
        df = df.merge(auction_open, on=["instrument", "date"], how="left")
    auction_close = normalize_auction_table(auction_close_table, "close") if auction_close_table is not None else pd.DataFrame()
    if not auction_close.empty:
        df = df.merge(auction_close, on=["instrument", "date"], how="left")
    if "is_suspended_external" in df.columns:
        df["is_suspended_external"] = df["is_suspended_external"].eq(True)
    return df


def load_market_tables(
    suspend_csv: str | Path | None = None,
    limit_csv: str | Path | None = None,
    auction_open_csv: str | Path | None = None,
    auction_close_csv: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        normalize_suspend_table(_read_optional_csv(suspend_csv)),
        normalize_limit_table(_read_optional_csv(limit_csv)),
        normalize_auction_table(_read_optional_csv(auction_open_csv), "open"),
        normalize_auction_table(_read_optional_csv(auction_close_csv), "close"),
    )
