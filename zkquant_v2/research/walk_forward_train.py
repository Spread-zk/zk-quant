from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from zkquant_v2.backtest import TopKBacktestResult, run_dynamic_topk_backtest, run_topk_backtest
from zkquant_v2.config import BacktestConfig
from zkquant_v2.models import MetaRankerConfig, build_meta_ranker
from zkquant_v2.risk import TopKGateConfig
from zkquant_v2.splits import WalkForwardConfig, make_walk_forward_windows, split_frame


@dataclass(frozen=True)
class WalkForwardRunResult:
    metrics: dict[str, float]
    benchmark_metrics: dict[str, dict[str, float]]
    dynamic_metrics: dict[str, float]
    window_metrics: pd.DataFrame
    scored: pd.DataFrame
    selected: pd.DataFrame
    daily: pd.DataFrame
    dynamic_selected: pd.DataFrame
    dynamic_daily: pd.DataFrame
    feature_columns: list[str]
    target_col: str
    score_col: str

    def to_summary(self) -> dict[str, object]:
        return {
            "target_col": self.target_col,
            "score_col": self.score_col,
            "feature_columns": self.feature_columns,
            "window_count": int(len(self.window_metrics)),
            "metrics": self.metrics,
            "benchmark_metrics": self.benchmark_metrics,
            "dynamic_metrics": self.dynamic_metrics,
            "windows": self.window_metrics.to_dict(orient="records"),
        }


def run_walk_forward_training(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_col: str = "y_utility",
    score_col: str = "model_score",
    benchmark_score_cols: list[str] | None = None,
    split_config: WalkForwardConfig | None = None,
    model_config: MetaRankerConfig | None = None,
    backtest_config: BacktestConfig | None = None,
    include_dynamic_gate: bool = True,
    dynamic_gate_config: TopKGateConfig | None = None,
    date_col: str = "signal_date",
) -> WalkForwardRunResult:
    cfg = split_config or WalkForwardConfig()
    bt_cfg = backtest_config or BacktestConfig()
    windows = make_walk_forward_windows(frame[date_col], cfg)

    scored_parts: list[pd.DataFrame] = []
    window_rows: list[dict[str, object]] = []
    for window in windows:
        train, test = split_frame(frame, window, date_col=date_col)
        if train.empty or test.empty:
            continue
        ranker = build_meta_ranker(feature_columns, model_config)
        ranker.fit(train, target_col=target_col)
        scored = ranker.score_frame(test, score_col=score_col)
        scored["window_id"] = window.window_id
        scored_parts.append(scored)

        bt = run_topk_backtest(scored, score_col=score_col, config=bt_cfg)
        row = window.as_dict()
        row.update(
            {
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "selected_rows": int(len(bt.selected)),
                "topk_utility": bt.metrics["topk_utility"],
                "cum_return": bt.metrics["cum_return"],
                "daily_win_rate": bt.metrics["daily_win_rate"],
                "stock_hit_rate": bt.metrics["stock_hit_rate"],
                "max_drawdown": bt.metrics["max_drawdown"],
            }
        )
        window_rows.append(row)

    scored_all = pd.concat(scored_parts, ignore_index=True) if scored_parts else pd.DataFrame()
    overall = run_topk_backtest(scored_all, score_col=score_col, config=bt_cfg)
    dynamic = run_dynamic_topk_backtest(scored_all, score_col=score_col, gate_config=dynamic_gate_config) if include_dynamic_gate else None
    dynamic_metrics = dynamic.metrics if dynamic is not None else {}
    benchmarks: dict[str, dict[str, float]] = {}
    for benchmark_col in benchmark_score_cols or ["baseline_score"]:
        if benchmark_col in scored_all.columns:
            benchmarks[benchmark_col] = run_topk_backtest(scored_all, score_col=benchmark_col, config=bt_cfg).metrics
    window_metrics = pd.DataFrame(window_rows)
    return WalkForwardRunResult(
        metrics=overall.metrics,
        benchmark_metrics=benchmarks,
        dynamic_metrics=dynamic_metrics,
        window_metrics=window_metrics,
        scored=scored_all,
        selected=overall.selected,
        daily=overall.daily,
        dynamic_selected=dynamic.selected if dynamic is not None else pd.DataFrame(),
        dynamic_daily=dynamic.daily if dynamic is not None else pd.DataFrame(),
        feature_columns=list(feature_columns),
        target_col=target_col,
        score_col=score_col,
    )
