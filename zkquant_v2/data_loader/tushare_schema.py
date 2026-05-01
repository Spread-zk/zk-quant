from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TushareTableSpec:
    name: str
    required_columns: tuple[str, ...]
    date_columns: tuple[str, ...] = ("trade_date",)
    note: str = ""


TUSHARE_TABLE_SPECS: dict[str, TushareTableSpec] = {
    "daily": TushareTableSpec(
        name="daily",
        required_columns=("ts_code", "trade_date", "open", "high", "low", "close", "pre_close", "vol", "amount"),
        note="Raw daily bars. Do not replace with dynamic pro_bar qfq/hfq output.",
    ),
    "adj_factor": TushareTableSpec(
        name="adj_factor",
        required_columns=("ts_code", "trade_date", "adj_factor"),
        note="Stable adjustment factor joined by ts_code/trade_date.",
    ),
    "stk_limit": TushareTableSpec(
        name="stk_limit",
        required_columns=("ts_code", "trade_date", "up_limit", "down_limit"),
        note="Limit price table for buy/sell feasibility masks.",
    ),
    "suspend_d": TushareTableSpec(
        name="suspend_d",
        required_columns=("ts_code", "trade_date"),
        note="Suspension table. Extra columns are preserved by callers.",
    ),
    "stk_auction_o": TushareTableSpec(
        name="stk_auction_o",
        required_columns=("ts_code", "trade_date", "vol", "amount"),
        note="Opening auction volume/amount, used for fill-rate estimation.",
    ),
    "stk_auction_c": TushareTableSpec(
        name="stk_auction_c",
        required_columns=("ts_code", "trade_date", "vol", "amount"),
        note="Closing auction volume/amount, used for exit fill-rate estimation.",
    ),
}


def get_tushare_table_spec(name: str) -> TushareTableSpec:
    normalized = name.strip().lower()
    if normalized not in TUSHARE_TABLE_SPECS:
        raise KeyError(f"unknown tushare table spec: {name!r}")
    return TUSHARE_TABLE_SPECS[normalized]


def validate_tushare_table(frame: pd.DataFrame, table_name: str) -> pd.DataFrame:
    spec = get_tushare_table_spec(table_name)
    missing = set(spec.required_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{spec.name} missing required columns: {sorted(missing)}")
    checked = frame.copy()
    for col in spec.date_columns:
        if col in checked.columns:
            checked[col] = pd.to_datetime(checked[col].astype(str), errors="coerce").dt.normalize()
            if checked[col].isna().any():
                raise ValueError(f"{spec.name}.{col} contains invalid dates")
    return checked


def describe_tushare_specs() -> list[dict[str, object]]:
    return [
        {
            "name": spec.name,
            "required_columns": list(spec.required_columns),
            "date_columns": list(spec.date_columns),
            "note": spec.note,
        }
        for spec in TUSHARE_TABLE_SPECS.values()
    ]
