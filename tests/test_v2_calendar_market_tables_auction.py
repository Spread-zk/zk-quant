import pandas as pd

from zkquant_v2.calendar import expand_to_trading_calendar
from zkquant_v2.data_loader import merge_market_tables, normalize_auction_table, normalize_limit_table, normalize_suspend_table
from zkquant_v2.execution import AuctionFillConfig, estimate_auction_fill_rate
from zkquant_v2.universe import add_tradability_flags


def test_expand_to_calendar_adds_missing_non_price_rows():
    frame = pd.DataFrame(
        {
            "instrument": ["000001.SZ", "000001.SZ"],
            "date": pd.to_datetime(["2026-01-01", "2026-01-03"]),
            "open": [10.0, 10.2],
        }
    )
    calendar = pd.DatetimeIndex(pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]))

    expanded = expand_to_trading_calendar(frame, calendar=calendar)

    assert len(expanded) == 3
    assert expanded.loc[expanded["date"] == pd.Timestamp("2026-01-02"), "has_price_row"].iloc[0] == False


def test_market_tables_merge_drive_tradability_flags():
    prices = pd.DataFrame(
        {
            "instrument": ["000001.SZ", "000001.SZ"],
            "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "open": [10.0, 11.0],
            "high": [10.5, 11.0],
            "low": [9.8, 11.0],
            "close": [10.2, 11.0],
            "preclose": [9.9, 10.0],
            "volume": [1000, 1000],
            "money": [50_000_000, 50_000_000],
        }
    )
    suspend = normalize_suspend_table(pd.DataFrame({"ts_code": ["000001.SZ"], "trade_date": ["20260101"], "suspend_type": ["S"]}))
    limits = normalize_limit_table(pd.DataFrame({"ts_code": ["000001.SZ"], "trade_date": ["20260102"], "up_limit": [11.0], "down_limit": [9.0]}))

    merged = merge_market_tables(prices, suspend_table=suspend, limit_table=limits)
    flagged = add_tradability_flags(merged)

    assert flagged.loc[0, "is_suspended"]
    assert flagged.loc[1, "limit_lock_open"]
    assert not flagged.loc[1, "tradable_open"]


def test_auction_fill_rate_respects_capacity_and_locked_state():
    fill = estimate_auction_fill_rate(
        pd.Series([1000.0, 1000.0]),
        pd.Series([20_000.0, 20_000.0]),
        locked=pd.Series([False, True]),
        config=AuctionFillConfig(participation_rate=0.05),
    )

    assert fill.iloc[0] == 1.0
    assert fill.iloc[1] == 0.0


def test_auction_table_normalization_and_merge():
    prices = pd.DataFrame(
        {
            "instrument": ["000001.SZ"],
            "date": pd.to_datetime(["2026-01-01"]),
            "open": [10.0],
        }
    )
    auction = normalize_auction_table(
        pd.DataFrame({"ts_code": ["000001.SZ"], "trade_date": ["20260101"], "vol": [10000], "amount": [100000], "vwap": [10.0]}),
        "open",
    )
    merged = merge_market_tables(prices, auction_open_table=auction)

    assert merged.loc[0, "auction_open_volume"] == 10000
    assert merged.loc[0, "auction_open_vwap"] == 10.0
