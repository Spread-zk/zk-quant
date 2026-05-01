from __future__ import annotations

import pandas as pd


PRICE_COLUMNS = ("open", "high", "low", "close", "preclose", "vwap")


def add_factor_adjusted_prices(
    frame: pd.DataFrame,
    factor_col: str = "factor",
    price_cols: tuple[str, ...] = PRICE_COLUMNS,
    output_prefix: str = "adj_",
) -> pd.DataFrame:
    """Build stable adjusted prices from raw prices and per-row adjustment factor.

    This avoids dynamic `pro_bar` qfq/hfq series. For return-style features,
    using raw_price * factor is sufficient because the anchor constant cancels.
    """

    if factor_col not in frame.columns:
        return frame.copy()
    df = frame.copy()
    factor = pd.to_numeric(df[factor_col], errors="coerce")
    for col in price_cols:
        if col in df.columns:
            df[f"{output_prefix}{col}"] = pd.to_numeric(df[col], errors="coerce") * factor
    df["adjustment_source"] = f"raw_price_times_{factor_col}"
    return df


def assert_no_dynamic_adjusted_source(frame: pd.DataFrame, source_col: str = "source_provenance") -> None:
    if source_col not in frame.columns:
        return
    sources = frame[source_col].astype(str).str.lower()
    bad = sources.str.contains("pro_bar|qfq|hfq", regex=True, na=False)
    if bad.any():
        raise ValueError("dynamic adjusted pro_bar/qfq/hfq source is not allowed in v2 training data")
