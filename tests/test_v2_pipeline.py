import pandas as pd

from zkquant_v2.pipeline import run_mvp_smoke_backtest


def test_mvp_smoke_pipeline_runs_on_local_csv_dir(tmp_path):
    for instrument, opens in {
        "000001.SZ": [10.0, 10.1, 10.2, 10.3, 10.4, 10.5],
        "000002.SZ": [20.0, 20.2, 20.1, 20.4, 20.7, 20.8],
        "300001.SZ": [30.0, 30.1, 30.2, 30.3, 30.4, 30.5],
    }.items():
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=6, freq="D"),
                "stock_code": instrument,
                "stock_name": "sample",
                "open": opens,
                "high": [x * 1.01 for x in opens],
                "low": [x * 0.99 for x in opens],
                "close": [x * 1.005 for x in opens],
                "preclose": opens,
                "volume": 100_000,
                "money": 50_000_000,
                "huanshoulv": 0.01,
            }
        )
        frame.to_csv(tmp_path / f"{instrument}.csv", index=False)

    result = run_mvp_smoke_backtest(tmp_path, topk=1)

    assert result.rows_loaded == 18
    assert result.rows_after_universe == 12
    assert result.rows_labeled > 0
    assert "topk_utility" in result.backtest.metrics


def test_training_pipeline_can_expand_calendar(tmp_path):
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01", "2026-01-03", "2026-01-04", "2026-01-05"]),
            "stock_code": "000001.SZ",
            "stock_name": "sample",
            "open": [10.0, 10.2, 10.3, 10.4],
            "high": [10.5, 10.7, 10.8, 10.9],
            "low": [9.8, 10.0, 10.1, 10.2],
            "close": [10.2, 10.3, 10.4, 10.5],
            "preclose": [9.9, 10.2, 10.3, 10.4],
            "volume": 100_000,
            "money": 50_000_000,
            "huanshoulv": 0.01,
        }
    )
    frame.to_csv(tmp_path / "000001.SZ.csv", index=False)

    result = run_mvp_smoke_backtest(tmp_path, topk=1, expand_calendar=True)

    assert result.rows_after_universe >= result.rows_loaded
