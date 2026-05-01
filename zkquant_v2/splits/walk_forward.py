from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class WalkForwardConfig:
    train_days: int = 120
    test_days: int = 20
    step_days: int | None = None
    gap_days: int = 0
    expanding: bool = False

    def __post_init__(self) -> None:
        if self.train_days < 2:
            raise ValueError("train_days must be >= 2")
        if self.test_days < 1:
            raise ValueError("test_days must be >= 1")
        if self.step_days is not None and self.step_days < 1:
            raise ValueError("step_days must be >= 1")
        if self.gap_days < 0:
            raise ValueError("gap_days must be >= 0")


@dataclass(frozen=True)
class WalkForwardWindow:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    window_id: int

    def as_dict(self) -> dict[str, object]:
        return {
            "window_id": self.window_id,
            "train_start": self.train_start,
            "train_end": self.train_end,
            "test_start": self.test_start,
            "test_end": self.test_end,
        }


def _unique_dates(dates: pd.Series | pd.Index | list[object]) -> pd.DatetimeIndex:
    idx = pd.to_datetime(pd.Series(dates)).dropna().dt.normalize().unique()
    return pd.DatetimeIndex(sorted(idx))


def make_walk_forward_windows(
    dates: pd.Series | pd.Index | list[object],
    config: WalkForwardConfig | None = None,
) -> list[WalkForwardWindow]:
    cfg = config or WalkForwardConfig()
    calendar = _unique_dates(dates)
    if len(calendar) < cfg.train_days + cfg.gap_days + cfg.test_days:
        return []

    windows: list[WalkForwardWindow] = []
    start = 0
    step = cfg.step_days or cfg.test_days
    window_id = 0
    while True:
        train_start_pos = 0 if cfg.expanding else start
        train_end_pos = start + cfg.train_days - 1
        test_start_pos = train_end_pos + cfg.gap_days + 1
        test_end_pos = test_start_pos + cfg.test_days - 1
        if test_end_pos >= len(calendar):
            break

        windows.append(
            WalkForwardWindow(
                train_start=pd.Timestamp(calendar[train_start_pos]),
                train_end=pd.Timestamp(calendar[train_end_pos]),
                test_start=pd.Timestamp(calendar[test_start_pos]),
                test_end=pd.Timestamp(calendar[test_end_pos]),
                window_id=window_id,
            )
        )
        window_id += 1
        start += step
    return windows


def split_frame(
    frame: pd.DataFrame,
    window: WalkForwardWindow,
    date_col: str = "signal_date",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.to_datetime(frame[date_col]).dt.normalize()
    train_mask = (dates >= window.train_start) & (dates <= window.train_end)
    test_mask = (dates >= window.test_start) & (dates <= window.test_end)
    return frame.loc[train_mask].copy(), frame.loc[test_mask].copy()
