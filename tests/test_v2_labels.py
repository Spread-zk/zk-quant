import pandas as pd
import pytest

from zkquant_v2.config import CostConfig, LabelConfig
from zkquant_v2.data_registry import assert_feature_columns_are_clean
from zkquant_v2.labels import make_open_to_open_labels


def test_open_to_open_labels_use_future_opens_only_as_labels():
    prices = pd.DataFrame(
        {
            "instrument": ["000001.SZ"] * 4,
            "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06"]),
            "open": [10.0, 11.0, 12.1, 12.0],
        }
    )
    labels = make_open_to_open_labels(
        prices,
        LabelConfig(cost=CostConfig(round_trip_bps=10.0)),
    )

    first = labels.iloc[0]
    assert first["signal_date"] == pd.Timestamp("2026-01-01")
    assert first["trade_date"] == pd.Timestamp("2026-01-02")
    assert first["label_date"] == pd.Timestamp("2026-01-05")
    assert first["y_open_to_open"] == pytest.approx(0.10)
    assert first["y_net"] == pytest.approx(0.099)
    assert int(first["y_hit"]) == 1


def test_open_to_open_labels_mark_bad_trades():
    prices = pd.DataFrame(
        {
            "instrument": ["000001.SZ"] * 3,
            "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05"]),
            "open": [10.0, 10.0, 9.7],
        }
    )
    labels = make_open_to_open_labels(
        prices,
        LabelConfig(cost=CostConfig(round_trip_bps=0.0), bad_return_threshold=-0.02),
    )

    assert labels.iloc[0]["y_open_to_open"] == pytest.approx(-0.03)
    assert int(labels.iloc[0]["y_bad"]) == 1
    assert labels.iloc[0]["y_utility"] < labels.iloc[0]["y_net"]


def test_feature_audit_rejects_label_columns():
    with pytest.raises(ValueError):
        assert_feature_columns_are_clean(["score", "money", "y_net"])
