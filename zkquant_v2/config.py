from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT = PROJECT_ROOT / "Gats-For-Stock-main" / "Gats-For-Stock-main"
DEFAULT_RAW_CSV_DIR = LEGACY_ROOT / "qlib_data" / "mainboard_csv_20260429_source"


@dataclass(frozen=True)
class CostConfig:
    """Round-trip short-horizon cost assumptions."""

    round_trip_bps: float = 20.0
    slippage_bps: float = 0.0

    @property
    def total_rate(self) -> float:
        return (self.round_trip_bps + self.slippage_bps) / 10_000.0


@dataclass(frozen=True)
class LabelConfig:
    """Label definitions for next-session open-to-open trading."""

    cost: CostConfig = CostConfig()
    min_hit_return: float = 0.0
    bad_return_threshold: float = -0.02
    bad_loss_penalty: float = 1.0
    fill_fail_penalty: float = 1.0
    unfilled_penalty: float = 0.2


@dataclass(frozen=True)
class BacktestConfig:
    topk: int = 3
    tail_loss_threshold: float = -0.02
    min_score_count: int = 1


@dataclass(frozen=True)
class SystemConfig:
    raw_csv_dir: Path = DEFAULT_RAW_CSV_DIR
    label: LabelConfig = LabelConfig()
    backtest: BacktestConfig = BacktestConfig()
