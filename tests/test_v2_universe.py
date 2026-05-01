import pandas as pd

from zkquant_v2.universe import apply_basic_tradeable_filter, filter_mainboard, is_mainboard_symbol


def test_mainboard_symbol_filter():
    assert is_mainboard_symbol("000001.SZ")
    assert is_mainboard_symbol("600000.SH")
    assert not is_mainboard_symbol("300001.SZ")
    assert not is_mainboard_symbol("688001.SH")


def test_mainboard_and_tradeable_filters():
    frame = pd.DataFrame(
        {
            "instrument": ["000001.SZ", "300001.SZ", "600000.SH", "688001.SH"],
            "stock_name": ["A", "B", "ST娴嬭瘯", "D"],
            "open": [10, 10, 10, 10],
            "high": [11, 11, 11, 11],
            "low": [9, 9, 9, 9],
            "close": [10, 10, 10, 10],
            "volume": [100, 100, 100, 100],
            "money": [30_000_000, 30_000_000, 30_000_000, 30_000_000],
        }
    )

    mainboard = filter_mainboard(frame)
    tradeable = apply_basic_tradeable_filter(mainboard)

    assert tradeable["instrument"].tolist() == ["000001.SZ"]
