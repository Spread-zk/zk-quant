from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AuctionFillConfig:
    participation_rate: float = 0.05
    min_fill_rate: float = 0.0
    locked_fill_rate: float = 0.0


def estimate_auction_fill_rate(
    order_shares: pd.Series | float,
    auction_volume: pd.Series | float,
    locked: pd.Series | bool = False,
    config: AuctionFillConfig | None = None,
) -> pd.Series:
    cfg = config or AuctionFillConfig()
    orders = pd.Series(order_shares, dtype=float) if not isinstance(order_shares, pd.Series) else pd.to_numeric(order_shares, errors="coerce")
    volume = pd.Series(auction_volume, index=orders.index, dtype=float) if not isinstance(auction_volume, pd.Series) else pd.to_numeric(auction_volume, errors="coerce")
    locked_series = pd.Series(locked, index=orders.index).astype(bool) if not isinstance(locked, pd.Series) else locked.astype(bool)
    capacity = volume.fillna(0.0).clip(lower=0.0) * cfg.participation_rate
    fill = (capacity / orders.replace(0, np.nan)).clip(lower=cfg.min_fill_rate, upper=1.0).fillna(0.0)
    fill = fill.mask(locked_series, cfg.locked_fill_rate)
    return fill.astype(float)


def add_auction_fill_features(
    frame: pd.DataFrame,
    nav: float,
    target_weight: float,
    price_col: str = "open",
    auction_volume_col: str = "auction_open_volume",
    locked_col: str = "limit_lock_open",
    output_col: str = "auction_fill_rate",
    order_shares_col: str = "order_shares_est",
    config: AuctionFillConfig | None = None,
) -> pd.DataFrame:
    df = frame.copy()
    if price_col not in df.columns:
        raise ValueError(f"missing price column for auction fill model: {price_col}")
    price = pd.to_numeric(df[price_col], errors="coerce")
    order_shares = (nav * target_weight / price).replace([np.inf, -np.inf], np.nan)
    auction_volume = pd.to_numeric(df.get(auction_volume_col, 0.0), errors="coerce")
    locked = df.get(locked_col, False)
    df[order_shares_col] = order_shares
    df[output_col] = estimate_auction_fill_rate(order_shares, auction_volume, locked=locked, config=config)
    df[f"{output_col}_unfilled"] = 1.0 - df[output_col]
    return df
