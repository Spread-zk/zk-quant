import pandas as pd

from zkquant_v2.research import brier_score, calibration_table, expected_calibration_error


def test_calibration_metrics_are_stable():
    frame = pd.DataFrame(
        {
            "p_hit": [0.1, 0.2, 0.8, 0.9],
            "y_hit": [0, 0, 1, 1],
        }
    )

    table = calibration_table(frame, "p_hit", "y_hit", bins=2)

    assert brier_score(frame, "p_hit", "y_hit") < 0.05
    assert expected_calibration_error(frame, "p_hit", "y_hit", bins=2) < 0.2
    assert int(table["count"].sum()) == 4


def test_calibration_metrics_handle_empty_frames():
    frame = pd.DataFrame(columns=["p_hit", "y_hit"])

    assert brier_score(frame, "p_hit", "y_hit") == 0.0
    assert expected_calibration_error(frame, "p_hit", "y_hit") == 0.0
    assert calibration_table(frame, "p_hit", "y_hit").empty
