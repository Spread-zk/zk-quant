from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PaperOrderConfig:
    cash: float = 100_000.0
    max_positions: int = 3
    lot_size: int = 100
    cash_buffer: float = 0.02
    max_position_weight: float = 1.0 / 3.0


def plan_equal_weight_paper_orders(
    candidates: pd.DataFrame,
    config: PaperOrderConfig | None = None,
    instrument_col: str = "instrument",
    price_col: str = "entry_open",
    score_col: str = "model_score",
) -> dict[str, object]:
    cfg = config or PaperOrderConfig()
    if candidates.empty:
        return {"orders": [], "selected": [], "cash_used": 0.0, "cash_left": cfg.cash, "reason": "empty_candidates"}
    missing = {instrument_col, price_col, score_col} - set(candidates.columns)
    if missing:
        raise ValueError(f"missing order planning columns: {sorted(missing)}")

    tradable = candidates.copy()
    tradable[price_col] = pd.to_numeric(tradable[price_col], errors="coerce")
    tradable[score_col] = pd.to_numeric(tradable[score_col], errors="coerce")
    tradable = tradable.dropna(subset=[price_col, score_col])
    tradable = tradable.loc[tradable[price_col] > 0].sort_values(score_col, ascending=False)
    tradable = tradable.head(max(0, cfg.max_positions))
    if tradable.empty:
        return {"orders": [], "selected": [], "cash_used": 0.0, "cash_left": cfg.cash, "reason": "no_valid_price"}

    investable_cash = max(0.0, cfg.cash * (1.0 - cfg.cash_buffer))
    target_cash = min(investable_cash / max(len(tradable), 1), cfg.cash * cfg.max_position_weight)
    orders: list[dict[str, object]] = []
    cash_used = 0.0
    for _, row in tradable.iterrows():
        price = float(row[price_col])
        raw_shares = int(target_cash // price)
        lots = raw_shares // cfg.lot_size
        shares = lots * cfg.lot_size
        notional = shares * price
        if shares <= 0 or cash_used + notional > investable_cash:
            orders.append(
                {
                    "instrument": str(row[instrument_col]),
                    "side": "SKIP",
                    "shares": 0,
                    "price": price,
                    "notional": 0.0,
                    "reason": "cash_below_one_lot",
                }
            )
            continue
        cash_used += notional
        orders.append(
            {
                "instrument": str(row[instrument_col]),
                "side": "BUY",
                "shares": int(shares),
                "price": price,
                "notional": float(notional),
                "reason": "paper_equal_weight",
            }
        )

    return {
        "orders": orders,
        "selected": [order["instrument"] for order in orders if order["side"] == "BUY"],
        "cash_used": float(cash_used),
        "cash_left": float(cfg.cash - cash_used),
        "reason": "ok",
    }
