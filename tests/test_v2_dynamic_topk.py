import pandas as pd

from zkquant_v2.backtest import run_dynamic_topk_backtest
from zkquant_v2.risk import TopKGateConfig, apply_topk_confidence_gate


def test_confidence_gate_strong_signal_selects_top3():
    frame = pd.DataFrame(
        {
            "instrument": [f"s{i}" for i in range(10)],
            "score": [10.0, 7.0, 6.0, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        }
    )

    decision = apply_topk_confidence_gate(frame, "score", config=TopKGateConfig(max_k=3))

    assert decision.trade_mode in {"TOP2", "TOP3"}
    assert len(decision.selected) >= 2
    assert decision.selected[0] == "s0"
    assert 0.0 <= decision.confidence <= 1.0


def test_confidence_gate_weak_signal_can_no_trade():
    frame = pd.DataFrame(
        {
            "instrument": [f"s{i}" for i in range(10)],
            "score": [-0.001, -0.002, -0.003, -0.004, -0.005, -0.006, -0.007, -0.008, -0.009, -0.010],
        }
    )

    decision = apply_topk_confidence_gate(frame, "score", config=TopKGateConfig(max_k=3))

    assert decision.trade_mode == "NO_TRADE"
    assert decision.selected == []


def test_dynamic_topk_backtest_is_stable_and_limits_selection():
    rows = []
    for date in pd.date_range("2026-01-01", periods=3, freq="D"):
        for i in range(5):
            rows.append(
                {
                    "signal_date": date,
                    "instrument": f"s{i}",
                    "score": 5 - i,
                    "y_net": 0.01 * (5 - i),
                }
            )
    frame = pd.DataFrame(rows)

    result = run_dynamic_topk_backtest(frame, "score", TopKGateConfig(max_k=3))

    assert result.daily["trade_count"].max() <= 3
    assert "no_trade_rate" in result.metrics
    assert "topk_utility" in result.metrics
