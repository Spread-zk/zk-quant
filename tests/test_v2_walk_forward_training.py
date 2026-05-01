import pandas as pd

from zkquant_v2.config import BacktestConfig
from zkquant_v2.models import MetaRankerConfig
from zkquant_v2.research import run_walk_forward_training
from zkquant_v2.splits import WalkForwardConfig


def test_walk_forward_training_scores_only_test_windows():
    rows = []
    for day in pd.date_range("2026-01-01", periods=18, freq="D"):
        for instrument, value in [("a", 0.1), ("b", 0.9), ("c", 0.3)]:
            rows.append(
                {
                    "signal_date": day,
                    "instrument": instrument,
                    "feature": value,
                    "y_utility": value,
                    "y_net": value - 0.2,
                }
            )
    frame = pd.DataFrame(rows)

    result = run_walk_forward_training(
        frame,
        feature_columns=["feature"],
        target_col="y_utility",
        split_config=WalkForwardConfig(train_days=8, test_days=4, step_days=4),
        model_config=MetaRankerConfig(max_iter=20, min_train_rows=10, min_samples_leaf=2),
        backtest_config=BacktestConfig(topk=1),
    )

    assert result.metrics["stock_hit_rate"] == 1.0
    assert result.window_metrics["train_rows"].min() > 0
    assert result.scored["signal_date"].min() > frame["signal_date"].min()
    assert set(result.selected["instrument"]) == {"b"}
    assert "no_trade_rate" in result.dynamic_metrics
    assert not result.dynamic_daily.empty
