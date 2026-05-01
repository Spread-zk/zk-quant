from __future__ import annotations

import pandas as pd


FORBIDDEN_FEATURE_PREFIXES = ("y_", "label_", "future_")
FORBIDDEN_FEATURE_NAMES = {
    "trade_date",
    "label_date",
    "exit_date",
    "target",
    "return_next",
    "next_open",
    "exit_open",
}


def assert_feature_columns_are_clean(feature_columns: list[str] | tuple[str, ...]) -> None:
    bad = []
    for col in feature_columns:
        lowered = col.lower()
        if lowered in FORBIDDEN_FEATURE_NAMES or lowered.startswith(FORBIDDEN_FEATURE_PREFIXES):
            bad.append(col)
    if bad:
        raise ValueError(f"feature columns contain label/future fields: {bad}")


def assert_no_future_availability(
    frame: pd.DataFrame,
    signal_date_col: str = "signal_date",
    available_time_col: str = "feature_ready_ts",
) -> None:
    if available_time_col not in frame.columns:
        raise ValueError(f"missing availability column: {available_time_col}")
    signal = pd.to_datetime(frame[signal_date_col])
    available = pd.to_datetime(frame[available_time_col])
    leaked = frame[available > signal]
    if not leaked.empty:
        raise ValueError(f"found {len(leaked)} rows with available_time after signal_date")


def add_asof_metadata(
    frame: pd.DataFrame,
    decision_time: str = "18:00:00",
    ready_lag_days: int = 0,
    date_col: str = "date",
    source_col: str = "source_provenance",
) -> pd.DataFrame:
    """Attach minimal as-of metadata for local daily CSV rows.

    For the current MVP, local daily files are treated as T-day post-close data
    that become usable at `decision_time` on the same date by default. More
    precise table-level ready times can be layered on top later.
    """

    if date_col not in frame.columns:
        raise ValueError(f"missing date column for as-of metadata: {date_col}")
    df = frame.copy()
    dates = pd.to_datetime(df[date_col]).dt.normalize()
    decision_delta = pd.to_timedelta(decision_time)
    df["observed_ts"] = dates
    df["feature_ready_ts"] = dates + pd.to_timedelta(ready_lag_days, unit="D") + decision_delta
    df["decision_ts"] = dates + decision_delta
    df["snapshot_version"] = df.get(source_col, "local_csv").astype(str) if source_col in df.columns else "local_csv"
    return df


def assert_asof_ready(
    frame: pd.DataFrame,
    feature_ready_col: str = "feature_ready_ts",
    decision_col: str = "decision_ts",
) -> None:
    missing = {feature_ready_col, decision_col} - set(frame.columns)
    if missing:
        raise ValueError(f"missing as-of columns: {sorted(missing)}")
    ready = pd.to_datetime(frame[feature_ready_col])
    decision = pd.to_datetime(frame[decision_col])
    leaked = frame[ready > decision]
    if not leaked.empty:
        raise ValueError(f"found {len(leaked)} rows with feature_ready_ts after decision_ts")


def validate_label_timeline(
    frame: pd.DataFrame,
    signal_date_col: str = "signal_date",
    trade_date_col: str = "trade_date",
    label_date_col: str = "label_date",
) -> None:
    required = {signal_date_col, trade_date_col, label_date_col}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing label timeline columns: {sorted(missing)}")
    signal = pd.to_datetime(frame[signal_date_col])
    trade = pd.to_datetime(frame[trade_date_col])
    label = pd.to_datetime(frame[label_date_col])
    bad = frame[~((signal < trade) & (trade < label))]
    if not bad.empty:
        raise ValueError(f"invalid signal/trade/label timeline rows: {len(bad)}")
