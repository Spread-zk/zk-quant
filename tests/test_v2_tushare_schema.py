import pandas as pd
import pytest

from zkquant_v2.data_loader import describe_tushare_specs, validate_tushare_table


def test_tushare_schema_validates_required_columns_and_dates():
    frame = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "trade_date": ["20260102"],
            "up_limit": [11.0],
            "down_limit": [9.0],
        }
    )

    checked = validate_tushare_table(frame, "stk_limit")

    assert checked.loc[0, "trade_date"] == pd.Timestamp("2026-01-02")


def test_tushare_schema_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        validate_tushare_table(pd.DataFrame({"ts_code": ["000001.SZ"]}), "daily")


def test_tushare_specs_are_describable_for_cli():
    names = {item["name"] for item in describe_tushare_specs()}

    assert {"daily", "adj_factor", "stk_limit", "suspend_d", "stk_auction_o", "stk_auction_c"} <= names
