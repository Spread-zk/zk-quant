from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

from zkquant_v2.config import BacktestConfig, CostConfig, LabelConfig
from zkquant_v2.data_loader import describe_tushare_specs
from zkquant_v2.datasets import build_training_frame
from zkquant_v2.features import FeatureConfig
from zkquant_v2.models import MetaRankerConfig
from zkquant_v2.monitoring import (
    build_monitoring_report,
    build_root_cause_report,
    write_monitoring_report,
    write_root_cause_report,
)
from zkquant_v2.pipeline import smoke_summary_dict
from zkquant_v2.research import (
    ParameterSearchConfig,
    build_run_manifest,
    frame_fingerprint,
    run_nested_walk_forward,
    run_parameter_search,
    run_walk_forward_training,
    write_run_manifest,
)
from zkquant_v2.risk import TopKGateConfig
from zkquant_v2.splits import WalkForwardConfig


def _parse_int_tuple(value: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    if value is None or value == "":
        return default
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def _parse_float_tuple(value: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    if value is None or value == "":
        return default
    return tuple(float(item.strip()) for item in value.split(",") if item.strip())


def _parse_optional_float_tuple(value: str | None, default: tuple[float | None, ...]) -> tuple[float | None, ...]:
    if value is None or value == "":
        return default
    parsed: list[float | None] = []
    for item in value.split(","):
        text = item.strip().lower()
        if not text:
            continue
        parsed.append(None if text in {"none", "null"} else float(text))
    return tuple(parsed)


def _parse_optional_float_value(value: str | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, float):
        return value
    text = value.strip().lower()
    if text in {"", "none", "null"}:
        return None
    return float(text)


def _parse_str_tuple(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None or value == "":
        return default
    return tuple(item.strip() for item in value.split(",") if item.strip())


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


def _label_config_from_args(args: argparse.Namespace) -> LabelConfig:
    return LabelConfig(
        cost=CostConfig(round_trip_bps=args.cost_bps, slippage_bps=args.slippage_bps),
        bad_return_threshold=args.bad_return_threshold,
        bad_loss_penalty=args.bad_loss_penalty,
        fill_fail_penalty=args.fill_fail_penalty,
        unfilled_penalty=args.unfilled_penalty,
    )


def _feature_config_from_args(args: argparse.Namespace) -> FeatureConfig:
    return FeatureConfig(
        momentum_windows=_parse_int_tuple(args.momentum_windows, FeatureConfig().momentum_windows),
        volatility_windows=_parse_int_tuple(args.volatility_windows, FeatureConfig().volatility_windows),
        liquidity_windows=_parse_int_tuple(args.liquidity_windows, FeatureConfig().liquidity_windows),
    )


def _cmd_smoke_backtest(args: argparse.Namespace) -> int:
    summary = smoke_summary_dict(
        csv_dir=args.csv_dir,
        max_files=args.max_files,
        topk=args.topk,
        min_money=args.min_money,
        label_config=_label_config_from_args(args),
        feature_config=_feature_config_from_args(args),
        expand_calendar=args.expand_calendar,
    )
    print(json.dumps(_json_ready(summary), ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_show_tushare_specs(args: argparse.Namespace) -> int:
    print(json.dumps(_json_ready({"tables": describe_tushare_specs()}), ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_train_walk_forward(args: argparse.Namespace) -> int:
    training = build_training_frame(
        csv_dir=args.csv_dir,
        max_files=args.max_files,
        min_money=args.min_money,
        label_config=_label_config_from_args(args),
        feature_config=_feature_config_from_args(args),
        expand_calendar=args.expand_calendar,
        suspend_csv=args.suspend_csv,
        limit_csv=args.limit_csv,
        auction_open_csv=args.auction_open_csv,
        auction_close_csv=args.auction_close_csv,
        auction_nav=args.auction_nav,
        auction_target_weight=args.auction_target_weight,
        auction_participation_rate=args.auction_participation_rate,
    )
    result = run_walk_forward_training(
        training.frame,
        feature_columns=training.feature_columns,
        target_col=args.target,
        split_config=WalkForwardConfig(
            train_days=args.train_days,
            test_days=args.test_days,
            step_days=args.step_days,
            gap_days=args.gap_days,
            expanding=args.expanding,
        ),
        model_config=MetaRankerConfig(
            model_type=args.model_type,
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=args.min_samples_leaf,
            expected_return_weight=args.expected_return_weight,
            hit_weight=args.hit_weight,
            bad_weight=args.bad_weight,
            fill_weight=args.fill_weight,
            min_train_rows=args.min_train_rows,
            random_state=args.random_state,
        ),
        backtest_config=BacktestConfig(topk=args.topk),
        dynamic_gate_config=TopKGateConfig(
            max_k=min(args.topk, 3),
            top3_threshold=args.gate_top3_threshold,
            top2_threshold=args.gate_top2_threshold,
            top1_threshold=args.gate_top1_threshold,
            min_top1_score=_parse_optional_float_value(args.gate_min_top1_score),
        ),
    )
    summary = result.to_summary()
    artifacts = None
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        scored_csv = output_dir / "scored.csv"
        selected_csv = output_dir / "selected.csv"
        daily_csv = output_dir / "daily.csv"
        dynamic_selected_csv = output_dir / "dynamic_selected.csv"
        dynamic_daily_csv = output_dir / "dynamic_daily.csv"
        window_csv = output_dir / "window_metrics.csv"
        result.scored.to_csv(scored_csv, index=False, encoding="utf-8-sig")
        result.selected.to_csv(selected_csv, index=False, encoding="utf-8-sig")
        result.daily.to_csv(daily_csv, index=False, encoding="utf-8-sig")
        result.dynamic_selected.to_csv(dynamic_selected_csv, index=False, encoding="utf-8-sig")
        result.dynamic_daily.to_csv(dynamic_daily_csv, index=False, encoding="utf-8-sig")
        result.window_metrics.to_csv(window_csv, index=False, encoding="utf-8-sig")
        monitoring = build_monitoring_report(
            frame=training.frame,
            feature_columns=training.feature_columns,
            target_columns=training.target_columns,
            scored=result.scored,
            daily=result.dynamic_daily,
            selected=result.dynamic_selected,
            window_metrics=result.window_metrics,
            score_col=result.score_col,
            target_col=result.target_col,
        )
        artifacts = {
            "scored_csv": str(scored_csv),
            "selected_csv": str(selected_csv),
            "daily_csv": str(daily_csv),
            "dynamic_selected_csv": str(dynamic_selected_csv),
            "dynamic_daily_csv": str(dynamic_daily_csv),
            "window_metrics_csv": str(window_csv),
            "monitoring_report_json": write_monitoring_report(output_dir, monitoring),
            "root_cause_report_json": write_root_cause_report(output_dir, build_root_cause_report(monitoring)),
        }
    summary.update(
        {
            "rows_loaded": training.rows_loaded,
            "rows_after_universe": training.rows_after_universe,
            "rows_labeled": int(len(training.frame)),
        }
    )
    if artifacts:
        manifest = build_run_manifest(
            run_name="train_walk_forward",
            config=vars(args),
            metrics={"metrics": result.metrics, "dynamic_metrics": result.dynamic_metrics},
            artifacts=artifacts,
            data_fingerprint=frame_fingerprint(training.frame, columns=training.feature_columns + training.target_columns),
        )
        artifacts["run_manifest_json"] = write_run_manifest(args.output_dir, manifest)
        summary["artifacts"] = artifacts
    print(json.dumps(_json_ready(summary), ensure_ascii=False, indent=2, default=str))
    return 0


def _search_config_from_args(args: argparse.Namespace) -> ParameterSearchConfig:
    return ParameterSearchConfig(
        targets=tuple(item.strip() for item in args.targets.split(",") if item.strip()),
        topks=_parse_int_tuple(args.topks, (1, 3)),
        model_types=_parse_str_tuple(args.model_types, ("sklearn",)),
        train_days=_parse_int_tuple(args.train_days_grid, (80, 120)),
        test_days=_parse_int_tuple(args.test_days_grid, (20,)),
        max_iters=_parse_int_tuple(args.max_iters, (30, 60)),
        learning_rates=_parse_float_tuple(args.learning_rates, (0.03, 0.05)),
        max_leaf_nodes=_parse_int_tuple(args.max_leaf_nodes_grid, (7, 15)),
        min_samples_leaf=_parse_int_tuple(args.min_samples_leaf_grid, (10, 30)),
        expected_return_weights=_parse_float_tuple(args.expected_return_weights, (1.0,)),
        hit_weights=_parse_float_tuple(args.hit_weights, (0.02,)),
        bad_weights=_parse_float_tuple(args.bad_weights, (0.05,)),
        fill_weights=_parse_float_tuple(args.fill_weights, (0.01,)),
        dynamic_min_top1_scores=_parse_optional_float_tuple(args.dynamic_min_top1_scores, (0.0,)),
        max_trials=args.max_trials,
    )


def _cmd_search_params(args: argparse.Namespace) -> int:
    training = build_training_frame(
        csv_dir=args.csv_dir,
        max_files=args.max_files,
        min_money=args.min_money,
        label_config=_label_config_from_args(args),
        feature_config=_feature_config_from_args(args),
        expand_calendar=args.expand_calendar,
        suspend_csv=args.suspend_csv,
        limit_csv=args.limit_csv,
        auction_open_csv=args.auction_open_csv,
        auction_close_csv=args.auction_close_csv,
        auction_nav=args.auction_nav,
        auction_target_weight=args.auction_target_weight,
        auction_participation_rate=args.auction_participation_rate,
    )
    search = run_parameter_search(
        training.frame,
        training.feature_columns,
        _search_config_from_args(args),
    )
    artifacts = None
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        search_csv = output_dir / "parameter_search.csv"
        search.to_csv(search_csv, index=False, encoding="utf-8-sig")
        artifacts = {"parameter_search_csv": str(search_csv)}
    payload = {
        "rows_loaded": training.rows_loaded,
        "rows_after_universe": training.rows_after_universe,
        "rows_labeled": int(len(training.frame)),
        "feature_count": len(training.feature_columns),
        "trial_count": int(len(search)),
        "top_results": search.head(args.show_top).to_dict(orient="records"),
    }
    if artifacts:
        monitoring = build_monitoring_report(
            frame=training.frame,
            feature_columns=training.feature_columns,
            target_columns=training.target_columns,
        )
        artifacts["monitoring_report_json"] = write_monitoring_report(args.output_dir, monitoring)
        artifacts["root_cause_report_json"] = write_root_cause_report(
            args.output_dir,
            build_root_cause_report(monitoring),
        )
        manifest = build_run_manifest(
            run_name="search_params",
            config=vars(args),
            metrics={"trial_count": int(len(search)), "best": search.head(1).to_dict(orient="records")},
            artifacts=artifacts,
            data_fingerprint=frame_fingerprint(training.frame, columns=training.feature_columns + training.target_columns),
        )
        artifacts["run_manifest_json"] = write_run_manifest(args.output_dir, manifest)
        payload["artifacts"] = artifacts
    print(json.dumps(_json_ready(payload), ensure_ascii=False, indent=2, default=str))
    return 0


def _cmd_nested_walk_forward(args: argparse.Namespace) -> int:
    training = build_training_frame(
        csv_dir=args.csv_dir,
        max_files=args.max_files,
        min_money=args.min_money,
        label_config=_label_config_from_args(args),
        feature_config=_feature_config_from_args(args),
        expand_calendar=args.expand_calendar,
        suspend_csv=args.suspend_csv,
        limit_csv=args.limit_csv,
        auction_open_csv=args.auction_open_csv,
        auction_close_csv=args.auction_close_csv,
        auction_nav=args.auction_nav,
        auction_target_weight=args.auction_target_weight,
        auction_participation_rate=args.auction_participation_rate,
    )
    result = run_nested_walk_forward(
        training.frame,
        training.feature_columns,
        outer_config=WalkForwardConfig(
            train_days=args.outer_train_days,
            test_days=args.outer_test_days,
            step_days=args.outer_step_days,
            gap_days=args.outer_gap_days,
        ),
        search_config=_search_config_from_args(args),
    )
    summary = result.to_summary()
    if args.output_dir:
        summary["artifacts"] = result.write_artifacts(args.output_dir)
        monitoring = build_monitoring_report(
            frame=training.frame,
            feature_columns=training.feature_columns,
            target_columns=training.target_columns,
            scored=result.scored,
            daily=result.dynamic_daily,
            selected=result.dynamic_selected,
            window_metrics=result.outer_windows,
            score_col="nested_model_score",
        )
        summary["artifacts"]["monitoring_report_json"] = write_monitoring_report(args.output_dir, monitoring)
        summary["artifacts"]["root_cause_report_json"] = write_root_cause_report(
            args.output_dir,
            build_root_cause_report(monitoring),
        )
    summary.update(
        {
            "rows_loaded": training.rows_loaded,
            "rows_after_universe": training.rows_after_universe,
            "rows_labeled": int(len(training.frame)),
            "feature_count": len(training.feature_columns),
        }
    )
    if args.output_dir:
        manifest = build_run_manifest(
            run_name="nested_walk_forward",
            config=vars(args),
            metrics={
                "fixed_metrics": result.fixed_metrics,
                "dynamic_metrics": result.dynamic_metrics,
                "outer_window_count": int(len(result.outer_windows)),
            },
            artifacts=summary["artifacts"],
            data_fingerprint=frame_fingerprint(training.frame, columns=training.feature_columns + training.target_columns),
        )
        summary["artifacts"]["run_manifest_json"] = write_run_manifest(args.output_dir, manifest)
    print(json.dumps(_json_ready(summary), ensure_ascii=False, indent=2, default=str))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zkquant_v2")
    sub = parser.add_subparsers(dest="command", required=True)

    specs = sub.add_parser("show-tushare-specs", help="Show local Tushare table schemas expected by v2.")
    specs.set_defaults(func=_cmd_show_tushare_specs)

    smoke = sub.add_parser("smoke-backtest", help="Run raw CSV -> labels -> baseline TopK backtest.")
    smoke.add_argument("--csv-dir", default=None)
    smoke.add_argument("--max-files", type=int, default=None)
    smoke.add_argument("--topk", type=int, default=3)
    smoke.add_argument("--min-money", type=float, default=20_000_000.0)
    _add_data_feature_label_args(smoke)
    smoke.set_defaults(func=_cmd_smoke_backtest)

    train = sub.add_parser("train-walk-forward", help="Train a clean-room meta-ranker with walk-forward validation.")
    train.add_argument("--csv-dir", default=None)
    train.add_argument("--max-files", type=int, default=None)
    train.add_argument("--topk", type=int, default=3)
    train.add_argument("--target", default="y_utility", choices=["y_utility", "y_net", "y_open_to_open"])
    train.add_argument(
        "--model-type",
        default="sklearn",
        choices=["sklearn", "lightgbm", "lgbm", "lambdamart", "multitask"],
    )
    train.add_argument("--min-money", type=float, default=20_000_000.0)
    _add_data_feature_label_args(train)
    train.add_argument("--train-days", type=int, default=120)
    train.add_argument("--test-days", type=int, default=20)
    train.add_argument("--step-days", type=int, default=None)
    train.add_argument("--gap-days", type=int, default=0)
    train.add_argument("--expanding", action="store_true")
    train.add_argument("--max-iter", type=int, default=120)
    train.add_argument("--learning-rate", type=float, default=0.05)
    train.add_argument("--max-leaf-nodes", type=int, default=15)
    train.add_argument("--min-samples-leaf", type=int, default=10)
    train.add_argument("--expected-return-weight", type=float, default=1.0)
    train.add_argument("--hit-weight", type=float, default=0.02)
    train.add_argument("--bad-weight", type=float, default=0.05)
    train.add_argument("--fill-weight", type=float, default=0.01)
    train.add_argument("--min-train-rows", type=int, default=50)
    train.add_argument("--random-state", type=int, default=42)
    train.add_argument("--gate-top3-threshold", type=float, default=0.80)
    train.add_argument("--gate-top2-threshold", type=float, default=0.65)
    train.add_argument("--gate-top1-threshold", type=float, default=0.55)
    train.add_argument("--gate-min-top1-score", default="0.0")
    train.add_argument("--output-dir", default=None)
    train.set_defaults(func=_cmd_train_walk_forward)

    search = sub.add_parser("search-params", help="Grid-search walk-forward parameters without touching test data.")
    search.add_argument("--csv-dir", default=None)
    search.add_argument("--max-files", type=int, default=None)
    search.add_argument("--min-money", type=float, default=20_000_000.0)
    _add_data_feature_label_args(search)
    search.add_argument("--targets", default="y_net,y_utility")
    search.add_argument("--topks", default="1,3")
    search.add_argument("--model-types", default="sklearn")
    search.add_argument("--train-days-grid", default="80,120")
    search.add_argument("--test-days-grid", default="20")
    search.add_argument("--max-iters", default="30,60")
    search.add_argument("--learning-rates", default="0.03,0.05")
    search.add_argument("--max-leaf-nodes-grid", default="7,15")
    search.add_argument("--min-samples-leaf-grid", default="10,30")
    search.add_argument("--expected-return-weights", default="1.0")
    search.add_argument("--hit-weights", default="0.02")
    search.add_argument("--bad-weights", default="0.05")
    search.add_argument("--fill-weights", default="0.01")
    search.add_argument("--dynamic-min-top1-scores", default="none,0.0")
    search.add_argument("--max-trials", type=int, default=None)
    search.add_argument("--show-top", type=int, default=10)
    search.add_argument("--output-dir", default=None)
    search.set_defaults(func=_cmd_search_params)

    nested = sub.add_parser("nested-walk-forward", help="Freeze outer test windows and tune only inside each train window.")
    nested.add_argument("--csv-dir", default=None)
    nested.add_argument("--max-files", type=int, default=None)
    nested.add_argument("--min-money", type=float, default=20_000_000.0)
    _add_data_feature_label_args(nested)
    nested.add_argument("--outer-train-days", type=int, default=160)
    nested.add_argument("--outer-test-days", type=int, default=20)
    nested.add_argument("--outer-step-days", type=int, default=None)
    nested.add_argument("--outer-gap-days", type=int, default=0)
    nested.add_argument("--targets", default="y_net,y_utility")
    nested.add_argument("--topks", default="1,3")
    nested.add_argument("--model-types", default="sklearn")
    nested.add_argument("--train-days-grid", default="80")
    nested.add_argument("--test-days-grid", default="20")
    nested.add_argument("--max-iters", default="20,40")
    nested.add_argument("--learning-rates", default="0.03")
    nested.add_argument("--max-leaf-nodes-grid", default="7")
    nested.add_argument("--min-samples-leaf-grid", default="10,30")
    nested.add_argument("--expected-return-weights", default="1.0")
    nested.add_argument("--hit-weights", default="0.02")
    nested.add_argument("--bad-weights", default="0.05")
    nested.add_argument("--fill-weights", default="0.01")
    nested.add_argument("--dynamic-min-top1-scores", default="none,0.0")
    nested.add_argument("--max-trials", type=int, default=4)
    nested.add_argument("--output-dir", default=None)
    nested.set_defaults(func=_cmd_nested_walk_forward)
    return parser


def _add_data_feature_label_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--expand-calendar", action="store_true")
    parser.add_argument("--suspend-csv", default=None)
    parser.add_argument("--limit-csv", default=None)
    parser.add_argument("--auction-open-csv", default=None)
    parser.add_argument("--auction-close-csv", default=None)
    parser.add_argument("--auction-nav", type=float, default=100_000.0)
    parser.add_argument("--auction-target-weight", type=float, default=1.0 / 3.0)
    parser.add_argument("--auction-participation-rate", type=float, default=0.05)
    parser.add_argument("--cost-bps", type=float, default=20.0)
    parser.add_argument("--slippage-bps", type=float, default=0.0)
    parser.add_argument("--bad-return-threshold", type=float, default=-0.02)
    parser.add_argument("--bad-loss-penalty", type=float, default=1.0)
    parser.add_argument("--fill-fail-penalty", type=float, default=1.0)
    parser.add_argument("--unfilled-penalty", type=float, default=0.2)
    parser.add_argument("--momentum-windows", default="3,5,10,20")
    parser.add_argument("--volatility-windows", default="5,10,20")
    parser.add_argument("--liquidity-windows", default="5,20")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
