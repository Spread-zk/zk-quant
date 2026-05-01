from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import pandas as pd

from zkquant_v2.backtest import run_dynamic_topk_backtest, run_topk_backtest, summarize_topk_metrics
from zkquant_v2.config import BacktestConfig
from zkquant_v2.models import MetaRankerConfig, build_meta_ranker
from zkquant_v2.research.parameter_search import ParameterSearchConfig, run_parameter_search
from zkquant_v2.risk import TopKGateConfig
from zkquant_v2.splits import WalkForwardConfig, make_walk_forward_windows, split_frame


def _json_ready(value):
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


@dataclass(frozen=True)
class NestedWalkForwardResult:
    fixed_metrics: dict[str, float]
    dynamic_metrics: dict[str, float]
    outer_windows: pd.DataFrame
    scored: pd.DataFrame
    fixed_daily: pd.DataFrame
    fixed_selected: pd.DataFrame
    dynamic_daily: pd.DataFrame
    dynamic_selected: pd.DataFrame

    def to_summary(self) -> dict[str, object]:
        return {
            "fixed_metrics": self.fixed_metrics,
            "dynamic_metrics": self.dynamic_metrics,
            "outer_window_count": int(len(self.outer_windows)),
            "outer_windows": self.outer_windows.to_dict(orient="records"),
        }

    def write_artifacts(self, output_dir: str | Path) -> dict[str, str]:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        artifacts = {
            "summary_json": path / "summary.json",
            "outer_windows_csv": path / "outer_windows.csv",
            "scored_csv": path / "scored.csv",
            "fixed_selected_csv": path / "fixed_selected.csv",
            "fixed_daily_csv": path / "fixed_daily.csv",
            "dynamic_selected_csv": path / "dynamic_selected.csv",
            "dynamic_daily_csv": path / "dynamic_daily.csv",
        }
        artifacts["summary_json"].write_text(
            json.dumps(_json_ready(self.to_summary()), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        self.outer_windows.to_csv(artifacts["outer_windows_csv"], index=False, encoding="utf-8-sig")
        self.scored.to_csv(artifacts["scored_csv"], index=False, encoding="utf-8-sig")
        self.fixed_selected.to_csv(artifacts["fixed_selected_csv"], index=False, encoding="utf-8-sig")
        self.fixed_daily.to_csv(artifacts["fixed_daily_csv"], index=False, encoding="utf-8-sig")
        self.dynamic_selected.to_csv(artifacts["dynamic_selected_csv"], index=False, encoding="utf-8-sig")
        self.dynamic_daily.to_csv(artifacts["dynamic_daily_csv"], index=False, encoding="utf-8-sig")
        return {name: str(file_path) for name, file_path in artifacts.items()}


def _model_config_from_row(row: pd.Series) -> MetaRankerConfig:
    return MetaRankerConfig(
        model_type=str(row.get("model_type", "sklearn")),
        max_iter=int(row["max_iter"]),
        learning_rate=float(row["learning_rate"]),
        max_leaf_nodes=int(row["max_leaf_nodes"]),
        min_samples_leaf=int(row["min_samples_leaf"]),
        expected_return_weight=float(row.get("expected_return_weight", 1.0)),
        hit_weight=float(row.get("hit_weight", 0.02)),
        bad_weight=float(row.get("bad_weight", 0.05)),
        fill_weight=float(row.get("fill_weight", 0.01)),
    )


def run_nested_walk_forward(
    frame: pd.DataFrame,
    feature_columns: list[str],
    outer_config: WalkForwardConfig | None = None,
    search_config: ParameterSearchConfig | None = None,
    score_col: str = "nested_model_score",
    date_col: str = "signal_date",
) -> NestedWalkForwardResult:
    outer_cfg = outer_config or WalkForwardConfig(train_days=240, test_days=20)
    search_cfg = search_config or ParameterSearchConfig(max_trials=8)
    outer_windows = make_walk_forward_windows(frame[date_col], outer_cfg)

    scored_parts: list[pd.DataFrame] = []
    fixed_daily_parts: list[pd.DataFrame] = []
    fixed_selected_parts: list[pd.DataFrame] = []
    dynamic_daily_parts: list[pd.DataFrame] = []
    dynamic_selected_parts: list[pd.DataFrame] = []
    outer_rows: list[dict[str, object]] = []

    for outer in outer_windows:
        outer_train, outer_test = split_frame(frame, outer, date_col=date_col)
        if outer_train.empty or outer_test.empty:
            continue
        search = run_parameter_search(outer_train, feature_columns, search_cfg)
        if search.empty:
            continue
        best = search.iloc[0]
        target = str(best["target"])
        topk = int(best["topk"])
        dynamic_min_top1_score = best["dynamic_min_top1_score"]
        dynamic_min_top1_score = None if pd.isna(dynamic_min_top1_score) else float(dynamic_min_top1_score)

        ranker = build_meta_ranker(feature_columns, _model_config_from_row(best)).fit(outer_train, target_col=target)
        scored = ranker.score_frame(outer_test, score_col=score_col)
        scored["outer_window_id"] = outer.window_id
        scored_parts.append(scored)

        fixed = run_topk_backtest(scored, score_col=score_col, config=BacktestConfig(topk=topk))
        dynamic = run_dynamic_topk_backtest(
            scored,
            score_col=score_col,
            gate_config=TopKGateConfig(max_k=min(topk, 3), min_top1_score=dynamic_min_top1_score),
        )
        if not fixed.daily.empty:
            fixed_daily = fixed.daily.copy()
            fixed_daily["outer_window_id"] = outer.window_id
            fixed_daily_parts.append(fixed_daily)
        if not fixed.selected.empty:
            fixed_selected = fixed.selected.copy()
            fixed_selected["outer_window_id"] = outer.window_id
            fixed_selected_parts.append(fixed_selected)
        if not dynamic.daily.empty:
            dynamic_daily = dynamic.daily.copy()
            dynamic_daily["outer_window_id"] = outer.window_id
            dynamic_daily_parts.append(dynamic_daily)
        if not dynamic.selected.empty:
            dynamic_selected = dynamic.selected.copy()
            dynamic_selected["outer_window_id"] = outer.window_id
            dynamic_selected_parts.append(dynamic_selected)

        row = outer.as_dict()
        row.update(
            {
                "train_rows": int(len(outer_train)),
                "test_rows": int(len(outer_test)),
                "selected_target": target,
                "selected_topk": topk,
                "selected_model_type": str(best.get("model_type", "sklearn")),
                "selected_max_iter": int(best["max_iter"]),
                "selected_learning_rate": float(best["learning_rate"]),
                "selected_max_leaf_nodes": int(best["max_leaf_nodes"]),
                "selected_min_samples_leaf": int(best["min_samples_leaf"]),
                "selected_expected_return_weight": float(best.get("expected_return_weight", 1.0)),
                "selected_hit_weight": float(best.get("hit_weight", 0.02)),
                "selected_bad_weight": float(best.get("bad_weight", 0.05)),
                "selected_fill_weight": float(best.get("fill_weight", 0.01)),
                "inner_dynamic_topk_utility": float(best["dynamic_topk_utility"]),
                "outer_fixed_topk_utility": fixed.metrics["topk_utility"],
                "outer_dynamic_topk_utility": dynamic.metrics["topk_utility"],
                "outer_dynamic_no_trade_rate": dynamic.metrics.get("no_trade_rate", 0.0),
            }
        )
        outer_rows.append(row)

    scored_all = pd.concat(scored_parts, ignore_index=True) if scored_parts else pd.DataFrame()
    fixed_daily_all = pd.concat(fixed_daily_parts, ignore_index=True) if fixed_daily_parts else pd.DataFrame()
    fixed_selected_all = pd.concat(fixed_selected_parts, ignore_index=True) if fixed_selected_parts else pd.DataFrame()
    dynamic_daily_all = pd.concat(dynamic_daily_parts, ignore_index=True) if dynamic_daily_parts else pd.DataFrame()
    dynamic_selected_all = pd.concat(dynamic_selected_parts, ignore_index=True) if dynamic_selected_parts else pd.DataFrame()

    fixed_metrics = summarize_topk_metrics(fixed_daily_all, fixed_selected_all)
    dynamic_metrics = summarize_topk_metrics(dynamic_daily_all, dynamic_selected_all)
    if not dynamic_daily_all.empty:
        dynamic_metrics["no_trade_rate"] = float((dynamic_daily_all["trade_count"] == 0).mean())
        dynamic_metrics["avg_confidence"] = float(dynamic_daily_all["confidence"].mean())
    return NestedWalkForwardResult(
        fixed_metrics=fixed_metrics,
        dynamic_metrics=dynamic_metrics,
        outer_windows=pd.DataFrame(outer_rows),
        scored=scored_all,
        fixed_daily=fixed_daily_all,
        fixed_selected=fixed_selected_all,
        dynamic_daily=dynamic_daily_all,
        dynamic_selected=dynamic_selected_all,
    )
