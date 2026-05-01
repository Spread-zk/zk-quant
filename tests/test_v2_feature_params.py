import pandas as pd

from zkquant_v2.features import FeatureConfig, add_baseline_features, feature_columns_for_config


def test_feature_config_adds_windowed_features_without_future_columns():
    frame = pd.DataFrame(
        {
            "instrument": ["000001.SZ"] * 8,
            "date": pd.date_range("2026-01-01", periods=8, freq="D"),
            "open": [10 + i for i in range(8)],
            "high": [10.5 + i for i in range(8)],
            "low": [9.5 + i for i in range(8)],
            "close": [10.2 + i for i in range(8)],
            "preclose": [10 + i for i in range(8)],
            "money": [50_000_000 + i * 1000 for i in range(8)],
            "huanshoulv": [0.01 + i * 0.001 for i in range(8)],
        }
    )
    cfg = FeatureConfig(momentum_windows=(3, 5), volatility_windows=(3,), liquidity_windows=(3,))

    featured = add_baseline_features(frame, config=cfg)
    columns = feature_columns_for_config(cfg)

    assert "ret_3d" in columns
    assert "vol_3d" in columns
    assert "money_ma3_ratio" in columns
    assert "drawdown_5d" in columns
    assert "baseline_score" in featured.columns
    assert not any(col.startswith("y_") for col in columns)
