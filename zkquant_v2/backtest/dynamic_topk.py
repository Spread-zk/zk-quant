from __future__ import annotations

import pandas as pd

from zkquant_v2.backtest.topk import TopKBacktestResult, summarize_topk_metrics
from zkquant_v2.risk import TopKGateConfig, apply_topk_confidence_gate


def run_dynamic_topk_backtest(
    frame: pd.DataFrame,
    score_col: str,
    gate_config: TopKGateConfig | None = None,
    date_col: str = "signal_date",
    instrument_col: str = "instrument",
    return_col: str = "y_net",
) -> TopKBacktestResult:
    required = {date_col, instrument_col, score_col, return_col}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing dynamic backtest columns: {sorted(missing)}")

    if frame.empty:
        metrics = summarize_topk_metrics(pd.DataFrame(), pd.DataFrame(), return_col)
        return TopKBacktestResult(metrics=metrics, daily=pd.DataFrame(), selected=pd.DataFrame())

    df = frame.copy()
    df[date_col] = pd.to_datetime(df[date_col]).dt.normalize()
    selected_parts: list[pd.DataFrame] = []
    daily_rows: list[dict[str, object]] = []
    previous_holdings: set[str] = set()

    for date, day in df.groupby(date_col, sort=True):
        decision = apply_topk_confidence_gate(day, score_col=score_col, instrument_col=instrument_col, config=gate_config)
        if decision.selected:
            selected = day[day[instrument_col].astype(str).isin(decision.selected)].copy()
            selected["_selected_order"] = selected[instrument_col].astype(str).map(
                {instrument: idx for idx, instrument in enumerate(decision.selected)}
            )
            selected = selected.sort_values("_selected_order").drop(columns=["_selected_order"])
            selected["rank"] = range(1, len(selected) + 1)
            selected["trade_mode"] = decision.trade_mode
            selected["confidence"] = decision.confidence
            selected_parts.append(selected)
            holdings = set(decision.selected)
            daily_return = float(pd.to_numeric(selected[return_col], errors="coerce").mean())
        else:
            holdings = set()
            daily_return = 0.0

        turnover = (
            0.0
            if not previous_holdings and not holdings
            else 1.0 - len(holdings & previous_holdings) / max(len(holdings), len(previous_holdings), 1)
        )
        previous_holdings = holdings
        daily_rows.append(
            {
                "signal_date": pd.Timestamp(date),
                "daily_return": daily_return,
                "trade_count": len(holdings),
                "turnover": float(turnover),
                "trade_mode": decision.trade_mode,
                "confidence": decision.confidence,
            }
        )

    selected_all = pd.concat(selected_parts, ignore_index=True) if selected_parts else pd.DataFrame()
    daily = pd.DataFrame(daily_rows)
    metrics = summarize_topk_metrics(daily, selected_all, return_col)
    metrics["no_trade_rate"] = float((daily["trade_count"] == 0).mean()) if not daily.empty else 0.0
    metrics["avg_confidence"] = float(daily["confidence"].mean()) if not daily.empty else 0.0
    return TopKBacktestResult(metrics=metrics, daily=daily, selected=selected_all)
