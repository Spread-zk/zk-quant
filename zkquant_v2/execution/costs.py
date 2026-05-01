from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FeeRule:
    exchange: str
    effective_date: pd.Timestamp
    stamp_tax_sell: float = 0.0005
    regulatory_fee: float = 0.00002
    handling_fee: float = 0.0000341
    broker_commission: float = 0.0001
    min_commission: float = 0.0


DEFAULT_A_SHARE_FEE_RULES = (
    FeeRule(exchange="SH", effective_date=pd.Timestamp("1900-01-01")),
    FeeRule(exchange="SZ", effective_date=pd.Timestamp("1900-01-01")),
)


def select_fee_rule(
    trade_date: object,
    exchange: str = "SH",
    rules: tuple[FeeRule, ...] = DEFAULT_A_SHARE_FEE_RULES,
) -> FeeRule:
    ts = pd.Timestamp(trade_date).normalize()
    exchange_upper = exchange.upper()
    candidates = [rule for rule in rules if rule.exchange.upper() == exchange_upper and rule.effective_date <= ts]
    if not candidates:
        raise ValueError(f"no fee rule for exchange={exchange} trade_date={trade_date}")
    return sorted(candidates, key=lambda rule: rule.effective_date)[-1]


def estimate_one_side_cost_rate(
    trade_date: object,
    side: str,
    exchange: str = "SH",
    impact_bps: float = 0.0,
    rules: tuple[FeeRule, ...] = DEFAULT_A_SHARE_FEE_RULES,
) -> float:
    rule = select_fee_rule(trade_date, exchange=exchange, rules=rules)
    base = rule.regulatory_fee + rule.handling_fee + rule.broker_commission
    stamp = rule.stamp_tax_sell if side.lower() == "sell" else 0.0
    impact = impact_bps / 10_000.0
    return float(base + stamp + impact)


def estimate_round_trip_cost_rate(
    trade_date: object,
    exchange: str = "SH",
    buy_impact_bps: float = 0.0,
    sell_impact_bps: float = 0.0,
    rules: tuple[FeeRule, ...] = DEFAULT_A_SHARE_FEE_RULES,
) -> float:
    return estimate_one_side_cost_rate(trade_date, "buy", exchange, buy_impact_bps, rules) + estimate_one_side_cost_rate(
        trade_date, "sell", exchange, sell_impact_bps, rules
    )
