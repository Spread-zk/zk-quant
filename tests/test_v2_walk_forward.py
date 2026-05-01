import pandas as pd

from zkquant_v2.splits import WalkForwardConfig, make_walk_forward_windows, split_frame


def test_walk_forward_windows_are_time_ordered_without_overlap():
    dates = pd.date_range("2026-01-01", periods=10, freq="D")
    windows = make_walk_forward_windows(
        dates,
        WalkForwardConfig(train_days=4, test_days=2, step_days=2, gap_days=1),
    )

    assert len(windows) == 2
    first = windows[0]
    assert first.train_start == pd.Timestamp("2026-01-01")
    assert first.train_end == pd.Timestamp("2026-01-04")
    assert first.test_start == pd.Timestamp("2026-01-06")
    assert first.test_end == pd.Timestamp("2026-01-07")
    assert first.train_end < first.test_start


def test_split_frame_uses_signal_date_boundaries():
    frame = pd.DataFrame({"signal_date": pd.date_range("2026-01-01", periods=6, freq="D"), "x": range(6)})
    window = make_walk_forward_windows(
        frame["signal_date"],
        WalkForwardConfig(train_days=3, test_days=2),
    )[0]
    train, test = split_frame(frame, window)

    assert train["x"].tolist() == [0, 1, 2]
    assert test["x"].tolist() == [3, 4]
