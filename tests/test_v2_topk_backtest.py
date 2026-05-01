import pandas as pd
import pytest

from zkquant_v2.backtest import run_topk_backtest, summarize_topk_metrics
from zkquant_v2.config import BacktestConfig


def test_topk_backtest_selects_highest_score_per_day():
    frame = pd.DataFrame(
        {
            "signal_date": pd.to_datetime(["2026-01-01"] * 3 + ["2026-01-02"] * 3),
            "instrument": ["a", "b", "c", "a", "b", "c"],
            "score": [0.2, 0.9, 0.1, 0.7, 0.1, 0.6],
            "y_net": [0.01, 0.03, -0.02, -0.01, 0.04, 0.02],
        }
    )

    result = run_topk_backtest(frame, "score", BacktestConfig(topk=2))

    assert result.selected.groupby("signal_date").size().tolist() == [2, 2]
    assert result.daily["daily_return"].tolist() == pytest.approx([0.02, 0.005])
    assert result.metrics["daily_win_rate"] == pytest.approx(1.0)
    assert result.metrics["stock_hit_rate"] == pytest.approx(0.75)
    assert "topk_utility" in result.metrics


def test_topk_metrics_penalize_tail_loss_and_drawdown():
    stable_daily = pd.DataFrame(
        {
            "daily_return": [0.01, 0.01, 0.01],
            "turnover": [0.2, 0.2, 0.2],
            "trade_count": [3, 3, 3],
        }
    )
    risky_daily = pd.DataFrame(
        {
            "daily_return": [0.10, -0.20, 0.12],
            "turnover": [1.0, 1.0, 1.0],
            "trade_count": [3, 3, 3],
        }
    )
    selected = pd.DataFrame({"y_net": [0.01, 0.01, 0.01]})

    stable = summarize_topk_metrics(stable_daily, selected)
    risky = summarize_topk_metrics(risky_daily, selected)

    assert risky["max_drawdown"] < stable["max_drawdown"]
    assert risky["tail_loss_rate"] > stable["tail_loss_rate"]
    assert stable["topk_utility"] > risky["topk_utility"]


def test_empty_backtest_is_stable():
    empty = pd.DataFrame(columns=["signal_date", "instrument", "score", "y_net"])
    result = run_topk_backtest(empty, "score", BacktestConfig(topk=3))
    assert result.metrics["cum_return"] == 0.0
    assert result.selected.empty
