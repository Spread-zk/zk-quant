import json

import pandas as pd

from zkquant_v2.monitoring import build_monitoring_report, write_monitoring_report


def test_monitoring_report_identifies_pipeline_sections_and_alerts(tmp_path):
    frame = pd.DataFrame(
        {
            "signal_date": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02"]),
            "instrument": ["a", "a", "b"],
            "feature": [1.0, None, 3.0],
            "y_net": [0.01, -0.02, 0.03],
            "y_hit": [1, 0, 1],
            "y_bad": [0, 1, 0],
            "y_fillable": [1, 1, 1],
        }
    )
    scored = frame.copy()
    scored["model_score"] = [0.1, 0.1, 0.2]
    scored["p_hit"] = [0.7, 0.4, 0.8]
    daily = pd.DataFrame(
        {
            "signal_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "daily_return": [0.0, 0.01],
            "trade_count": [0, 1],
            "turnover": [0.0, 1.0],
            "trade_mode": ["NO_TRADE", "TOP1"],
            "confidence": [0.4, 0.8],
        }
    )
    windows = pd.DataFrame({"topk_utility": [-0.2, -0.1, 0.3]})

    report = build_monitoring_report(
        frame=frame,
        feature_columns=["feature"],
        target_columns=["y_net", "y_hit", "y_bad"],
        scored=scored,
        daily=daily,
        selected=scored.head(1),
        window_metrics=windows,
    )
    path = write_monitoring_report(tmp_path, report)
    payload = json.loads((tmp_path / "monitoring_report.json").read_text(encoding="utf-8"))

    assert path.endswith("monitoring_report.json")
    assert payload["data_quality"]["duplicate_key_count"] == 1
    assert "score_quality" in payload
    assert payload["selection_quality"]["no_trade_rate"] == 0.5
    assert any(alert["code"] == "duplicate_signal_keys" for alert in payload["alerts"])


def test_monitoring_report_handles_empty_optional_outputs():
    frame = pd.DataFrame({"signal_date": pd.to_datetime(["2026-01-01"]), "instrument": ["a"], "feature": [1.0]})

    report = build_monitoring_report(
        frame=frame,
        feature_columns=["feature"],
        target_columns=[],
    )

    assert report["data_quality"]["rows"] == 1
    assert report["score_quality"]["available"] is False
