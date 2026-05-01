import pandas as pd
import pytest

from zkquant_v2.execution import PaperOrderConfig, plan_equal_weight_paper_orders


def test_paper_order_planner_respects_lot_and_cash_constraints():
    candidates = pd.DataFrame(
        {
            "instrument": ["a", "b", "c"],
            "entry_open": [10.0, 20.0, 1000.0],
            "model_score": [3.0, 2.0, 1.0],
        }
    )

    plan = plan_equal_weight_paper_orders(
        candidates,
        PaperOrderConfig(cash=10_000.0, max_positions=3, lot_size=100, cash_buffer=0.0, max_position_weight=1 / 3),
    )

    buy_orders = [order for order in plan["orders"] if order["side"] == "BUY"]
    assert [order["instrument"] for order in buy_orders] == ["a", "b"]
    assert all(order["shares"] % 100 == 0 for order in buy_orders)
    assert plan["cash_used"] <= 10_000.0


def test_paper_order_planner_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing order planning columns"):
        plan_equal_weight_paper_orders(pd.DataFrame({"instrument": ["a"]}))
