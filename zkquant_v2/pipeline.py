from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from zkquant_v2.backtest import TopKBacktestResult, run_topk_backtest
from zkquant_v2.config import BacktestConfig, LabelConfig, SystemConfig
from zkquant_v2.datasets import build_training_frame
from zkquant_v2.features import FeatureConfig


@dataclass(frozen=True)
class MvpSmokeResult:
    rows_loaded: int
    rows_after_universe: int
    rows_labeled: int
    score_col: str
    backtest: TopKBacktestResult

    def to_summary(self) -> dict[str, object]:
        return {
            "rows_loaded": self.rows_loaded,
            "rows_after_universe": self.rows_after_universe,
            "rows_labeled": self.rows_labeled,
            "score_col": self.score_col,
            "metrics": self.backtest.metrics,
        }


def run_mvp_smoke_backtest(
    csv_dir: str | Path | None = None,
    max_files: int | None = None,
    topk: int = 3,
    min_money: float = 20_000_000.0,
    label_config: LabelConfig | None = None,
    feature_config: FeatureConfig | None = None,
    expand_calendar: bool = False,
) -> MvpSmokeResult:
    cfg = SystemConfig()
    source_dir = Path(csv_dir) if csv_dir is not None else cfg.raw_csv_dir

    training = build_training_frame(
        source_dir,
        max_files=max_files,
        min_money=min_money,
        label_config=label_config,
        feature_config=feature_config,
        expand_calendar=expand_calendar,
    )
    labeled = training.frame
    result = run_topk_backtest(
        labeled,
        score_col="baseline_score",
        config=BacktestConfig(topk=topk),
    )
    return MvpSmokeResult(
        rows_loaded=training.rows_loaded,
        rows_after_universe=training.rows_after_universe,
        rows_labeled=len(labeled),
        score_col="baseline_score",
        backtest=result,
    )


def smoke_summary_dict(**kwargs: object) -> dict[str, object]:
    return run_mvp_smoke_backtest(**kwargs).to_summary()
