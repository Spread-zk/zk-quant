from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from zkquant_v2.config import BacktestConfig


@dataclass(frozen=True)
class TopKBacktestResult:
    metrics: dict[str, float]
    daily: pd.DataFrame
    selected: pd.DataFrame


def _finite(value: float, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _max_drawdown(daily_returns: pd.Series) -> float:
    if daily_returns.empty:
        return 0.0
    equity = (1.0 + daily_returns.fillna(0.0)).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min())


def _topk_utility(metrics: dict[str, float]) -> float:
    clipped_cum_return = float(np.clip(metrics["cum_return"], -0.5, 0.5))
    payoff_score = float(np.clip(metrics["payoff_ratio"] / 3.0, 0.0, 1.0))
    p25_score = float(np.clip(metrics["p25_daily_return"] * 20.0, -0.5, 0.5))
    return (
        clipped_cum_return
        + 0.50 * metrics["daily_win_rate"]
        + 0.30 * metrics["stock_hit_rate"]
        + 0.20 * payoff_score
        + 0.20 * p25_score
        - 0.70 * abs(metrics["max_drawdown"])
        - 0.50 * metrics["tail_loss_rate"]
        - 0.10 * metrics["avg_turnover"]
    )


def summarize_topk_metrics(
    daily: pd.DataFrame,
    selected: pd.DataFrame,
    return_col: str = "y_net",
    tail_loss_threshold: float = -0.02,
) -> dict[str, float]:
    if daily.empty:
        base = {
            "cum_return": 0.0,
            "period_return": 0.0,
            "daily_win_rate": 0.0,
            "stock_hit_rate": 0.0,
            "avg_daily_return": 0.0,
            "median_daily_return": 0.0,
            "p25_daily_return": 0.0,
            "p10_daily_return": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "payoff_ratio": 0.0,
            "max_drawdown": 0.0,
            "tail_loss_rate": 0.0,
            "avg_turnover": 0.0,
            "avg_trade_count": 0.0,
            "cost_adjusted_return": 0.0,
        }
        base["topk_utility"] = _topk_utility(base)
        return base

    returns = pd.to_numeric(daily["daily_return"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    stock_returns = (
        pd.to_numeric(selected[return_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if return_col in selected.columns
        else pd.Series(dtype=float)
    )
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    avg_win = _finite(wins.mean())
    avg_loss = _finite(losses.mean())
    payoff_ratio = abs(avg_win / avg_loss) if avg_loss < 0 else (1.0 if avg_win > 0 else 0.0)

    metrics = {
        "cum_return": _finite((1.0 + returns).prod() - 1.0),
        "period_return": _finite(returns.sum()),
        "daily_win_rate": _finite((returns > 0).mean()),
        "stock_hit_rate": _finite((stock_returns > 0).mean()),
        "avg_daily_return": _finite(returns.mean()),
        "median_daily_return": _finite(returns.median()),
        "p25_daily_return": _finite(returns.quantile(0.25)),
        "p10_daily_return": _finite(returns.quantile(0.10)),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff_ratio": _finite(payoff_ratio),
        "max_drawdown": _max_drawdown(returns),
        "tail_loss_rate": _finite((returns <= tail_loss_threshold).mean()),
        "avg_turnover": _finite(pd.to_numeric(daily.get("turnover", 0.0), errors="coerce").mean()),
        "avg_trade_count": _finite(pd.to_numeric(daily.get("trade_count", 0.0), errors="coerce").mean()),
        "cost_adjusted_return": _finite((1.0 + returns).prod() - 1.0),
    }
    metrics["topk_utility"] = _finite(_topk_utility(metrics))
    return metrics


def run_topk_backtest(
    frame: pd.DataFrame,
    score_col: str,
    config: BacktestConfig | None = None,
    date_col: str = "signal_date",
    instrument_col: str = "instrument",
    return_col: str = "y_net",
) -> TopKBacktestResult:
    cfg = config or BacktestConfig()
    required = {date_col, instrument_col, score_col, return_col}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing backtest columns: {sorted(missing)}")
    if cfg.topk < 1:
        raise ValueError("topk must be >= 1")

    df = frame.copy()
    df[date_col] = pd.to_datetime(df[date_col]).dt.normalize()
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    df[return_col] = pd.to_numeric(df[return_col], errors="coerce")
    df = df.dropna(subset=[date_col, instrument_col, score_col, return_col])
    if df.empty:
        metrics = summarize_topk_metrics(pd.DataFrame(), pd.DataFrame(), return_col, cfg.tail_loss_threshold)
        return TopKBacktestResult(metrics=metrics, daily=pd.DataFrame(), selected=pd.DataFrame())

    selected_parts = []
    daily_rows = []
    previous_holdings: set[str] = set()
    for date, day in df.groupby(date_col, sort=True):
        ranked = day.sort_values(score_col, ascending=False).head(cfg.topk).copy()
        if len(ranked) < cfg.min_score_count:
            continue
        holdings = set(ranked[instrument_col].astype(str))
        turnover = 1.0 if not previous_holdings else 1.0 - len(holdings & previous_holdings) / max(len(holdings), len(previous_holdings), 1)
        previous_holdings = holdings
        ranked["rank"] = range(1, len(ranked) + 1)
        selected_parts.append(ranked)
        daily_rows.append(
            {
                "signal_date": pd.Timestamp(date),
                "daily_return": float(ranked[return_col].mean()),
                "trade_count": int(len(ranked)),
                "turnover": float(turnover),
            }
        )

    selected = pd.concat(selected_parts, ignore_index=True) if selected_parts else pd.DataFrame()
    daily = pd.DataFrame(daily_rows)
    metrics = summarize_topk_metrics(daily, selected, return_col, cfg.tail_loss_threshold)
    return TopKBacktestResult(metrics=metrics, daily=daily, selected=selected)
