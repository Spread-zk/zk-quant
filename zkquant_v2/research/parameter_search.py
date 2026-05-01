from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import pandas as pd

from zkquant_v2.config import BacktestConfig
from zkquant_v2.models import MetaRankerConfig
from zkquant_v2.risk import TopKGateConfig
from zkquant_v2.splits import WalkForwardConfig
from zkquant_v2.research.walk_forward_train import run_walk_forward_training


@dataclass(frozen=True)
class ParameterSearchConfig:
    targets: tuple[str, ...] = ("y_net", "y_utility")
    topks: tuple[int, ...] = (1, 3, 5)
    model_types: tuple[str, ...] = ("sklearn",)
    train_days: tuple[int, ...] = (80, 120)
    test_days: tuple[int, ...] = (20,)
    max_iters: tuple[int, ...] = (50, 100)
    learning_rates: tuple[float, ...] = (0.03, 0.05)
    max_leaf_nodes: tuple[int, ...] = (7, 15)
    min_samples_leaf: tuple[int, ...] = (10, 30)
    expected_return_weights: tuple[float, ...] = (1.0,)
    hit_weights: tuple[float, ...] = (0.02,)
    bad_weights: tuple[float, ...] = (0.05,)
    fill_weights: tuple[float, ...] = (0.01,)
    dynamic_min_top1_scores: tuple[float | None, ...] = (0.0,)
    max_trials: int | None = None


def run_parameter_search(
    frame: pd.DataFrame,
    feature_columns: list[str],
    config: ParameterSearchConfig | None = None,
) -> pd.DataFrame:
    cfg = config or ParameterSearchConfig()
    rows: list[dict[str, object]] = []
    combos = product(
        cfg.targets,
        cfg.topks,
        cfg.model_types,
        cfg.train_days,
        cfg.test_days,
        cfg.max_iters,
        cfg.learning_rates,
        cfg.max_leaf_nodes,
        cfg.min_samples_leaf,
        cfg.expected_return_weights,
        cfg.hit_weights,
        cfg.bad_weights,
        cfg.fill_weights,
        cfg.dynamic_min_top1_scores,
    )
    for idx, (
        target,
        topk,
        model_type,
        train_days,
        test_days,
        max_iter,
        learning_rate,
        max_leaf_nodes,
        min_samples_leaf,
        expected_return_weight,
        hit_weight,
        bad_weight,
        fill_weight,
        dynamic_min_top1_score,
    ) in enumerate(combos):
        if cfg.max_trials is not None and idx >= cfg.max_trials:
            break

        result = run_walk_forward_training(
            frame,
            feature_columns=feature_columns,
            target_col=target,
            split_config=WalkForwardConfig(train_days=train_days, test_days=test_days),
            model_config=MetaRankerConfig(
                model_type=model_type,
                max_iter=max_iter,
                learning_rate=learning_rate,
                max_leaf_nodes=max_leaf_nodes,
                min_samples_leaf=min_samples_leaf,
                expected_return_weight=expected_return_weight,
                hit_weight=hit_weight,
                bad_weight=bad_weight,
                fill_weight=fill_weight,
            ),
            backtest_config=BacktestConfig(topk=topk),
            dynamic_gate_config=TopKGateConfig(max_k=min(topk, 3), min_top1_score=dynamic_min_top1_score),
        )
        fixed = result.metrics
        dynamic = result.dynamic_metrics
        row = {
            "trial_id": idx,
            "target": target,
            "topk": topk,
            "model_type": model_type,
            "train_days": train_days,
            "test_days": test_days,
            "max_iter": max_iter,
            "learning_rate": learning_rate,
            "max_leaf_nodes": max_leaf_nodes,
            "min_samples_leaf": min_samples_leaf,
            "expected_return_weight": expected_return_weight,
            "hit_weight": hit_weight,
            "bad_weight": bad_weight,
            "fill_weight": fill_weight,
            "dynamic_min_top1_score": dynamic_min_top1_score,
            "window_count": len(result.window_metrics),
            "fixed_topk_utility": fixed.get("topk_utility", 0.0),
            "fixed_cum_return": fixed.get("cum_return", 0.0),
            "fixed_stock_hit_rate": fixed.get("stock_hit_rate", 0.0),
            "fixed_max_drawdown": fixed.get("max_drawdown", 0.0),
            "dynamic_topk_utility": dynamic.get("topk_utility", 0.0),
            "dynamic_cum_return": dynamic.get("cum_return", 0.0),
            "dynamic_stock_hit_rate": dynamic.get("stock_hit_rate", 0.0),
            "dynamic_max_drawdown": dynamic.get("max_drawdown", 0.0),
            "dynamic_no_trade_rate": dynamic.get("no_trade_rate", 0.0),
        }
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.sort_values(
        ["dynamic_topk_utility", "fixed_topk_utility", "dynamic_stock_hit_rate", "dynamic_max_drawdown"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
