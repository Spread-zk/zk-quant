import pandas as pd
import pytest

from zkquant_v2.data_loader import add_factor_adjusted_prices, assert_no_dynamic_adjusted_source
from zkquant_v2.data_registry import add_asof_metadata, assert_asof_ready
from zkquant_v2.execution import FeeRule, estimate_round_trip_cost_rate, select_fee_rule
from zkquant_v2.labels import make_open_to_open_labels
from zkquant_v2.universe import add_tradability_flags


def test_asof_metadata_detects_late_feature_ready_time():
    frame = pd.DataFrame({"date": [pd.Timestamp("2026-01-01")], "value": [1]})
    ready = add_asof_metadata(frame, decision_time="18:00:00")
    assert_asof_ready(ready)

    late = ready.copy()
    late["feature_ready_ts"] = pd.Timestamp("2026-01-01 19:00:00")
    with pytest.raises(ValueError):
        assert_asof_ready(late)


def test_factor_adjusted_prices_and_dynamic_source_guard():
    frame = pd.DataFrame(
        {
            "close": [10.0, 11.0],
            "open": [9.5, 10.5],
            "factor": [2.0, 2.5],
            "source_provenance": ["csv_import", "csv_import"],
        }
    )
    adjusted = add_factor_adjusted_prices(frame)

    assert adjusted["adj_close"].tolist() == [20.0, 27.5]
    assert_no_dynamic_adjusted_source(adjusted)

    bad = adjusted.copy()
    bad["source_provenance"] = "pro_bar_qfq"
    with pytest.raises(ValueError):
        assert_no_dynamic_adjusted_source(bad)


def test_tradability_flags_feed_fillable_label():
    frame = pd.DataFrame(
        {
            "instrument": ["000001.SZ"] * 4,
            "date": pd.date_range("2026-01-01", periods=4, freq="D"),
            "open": [10.0, 10.1, 10.2, 10.3],
            "high": [10.5, 10.6, 10.7, 10.8],
            "low": [9.8, 9.9, 10.0, 10.1],
            "close": [10.2, 10.3, 10.4, 10.5],
            "preclose": [9.9, 10.2, 10.3, 10.4],
            "volume": [1000, 0, 1000, 1000],
            "money": [50_000_000, 0, 50_000_000, 50_000_000],
        }
    )
    flagged = add_tradability_flags(frame)
    labels = make_open_to_open_labels(flagged)

    assert flagged.loc[1, "is_suspended"]
    assert int(labels.iloc[0]["y_fillable"]) == 0
    assert int(labels.iloc[0]["y_fill_fail"]) == 1


def test_auction_fill_rate_penalizes_utility():
    frame = pd.DataFrame(
        {
            "instrument": ["000001.SZ"] * 4,
            "date": pd.date_range("2026-01-01", periods=4, freq="D"),
            "open": [10.0, 10.1, 10.2, 10.3],
            "tradable_open": [True, True, True, True],
            "auction_open_fill_rate": [1.0, 0.25, 1.0, 1.0],
            "auction_close_fill_rate": [1.0, 1.0, 0.5, 1.0],
        }
    )
    labels = make_open_to_open_labels(frame)

    assert labels.iloc[0]["y_fill_rate"] == 0.25
    assert labels.iloc[0]["y_unfilled_rate"] == 0.75
    assert labels.iloc[0]["y_utility"] < labels.iloc[0]["y_net"]


def test_versioned_fee_rule_selection_and_round_trip_cost():
    rules = (
        FeeRule(exchange="SH", effective_date=pd.Timestamp("2020-01-01"), broker_commission=0.0002),
        FeeRule(exchange="SH", effective_date=pd.Timestamp("2026-07-06"), broker_commission=0.0001),
    )

    assert select_fee_rule("2026-01-01", "SH", rules).broker_commission == pytest.approx(0.0002)
    assert select_fee_rule("2026-07-06", "SH", rules).broker_commission == pytest.approx(0.0001)
    assert estimate_round_trip_cost_rate("2026-07-06", "SH", rules=rules) > 0.0005
