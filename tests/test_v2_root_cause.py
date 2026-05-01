import json

from zkquant_v2.monitoring import build_root_cause_report, write_root_cause_report


def _codes(report):
    return {item["code"] for item in report["findings"]}


def test_root_cause_report_maps_alerts_to_pipeline_stages(tmp_path):
    monitoring = {
        "data_quality": {"rows": 100, "duplicate_key_count": 2},
        "feature_quality": {"max_missing_rate": 0.35, "worst_missing_features": [{"feature": "mom_5"}]},
        "label_quality": {"hit_rate_all": 0.48, "bad_rate_all": 0.21, "fillable_rate_all": 0.92},
        "score_quality": {
            "available": True,
            "score_target_corr": 0.0,
            "daily_score_spread": {"zero_spread_rate": 0.25, "avg_spread": 0.0},
            "p_hit_calibration": {"ece": 0.12, "brier": 0.3},
        },
        "selection_quality": {"no_trade_rate": 0.95, "avg_trade_count": 0.05, "selected_hit_rate": 0.35},
        "window_quality": {"negative_utility_window_rate": 0.75, "worst_windows": [{"window": 1}]},
    }

    report = build_root_cause_report(monitoring)
    path = write_root_cause_report(tmp_path, report)
    payload = json.loads((tmp_path / "root_cause_report.json").read_text(encoding="utf-8"))

    assert path.endswith("root_cause_report.json")
    assert payload["primary_blocker_count"] >= 1
    assert payload["stage_health"]["data_ingestion"]["status"] == "fail"
    assert payload["stage_health"]["selection_gate"]["status"] == "warn"
    assert "duplicate_signal_keys" in _codes(payload)
    assert "score_target_corr_weak" in _codes(payload)
    assert "p_hit_calibration_error_high" in _codes(payload)
    assert "gate_too_conservative" in _codes(payload)
    assert all(item["falsification_tests"] for item in payload["findings"])
    assert all(item["next_probes"] for item in payload["findings"])


def test_root_cause_report_handles_clean_monitoring_report():
    monitoring = {
        "data_quality": {"rows": 100, "duplicate_key_count": 0},
        "feature_quality": {"max_missing_rate": 0.01, "worst_missing_features": []},
        "label_quality": {"hit_rate_all": 0.52, "bad_rate_all": 0.2, "fillable_rate_all": 0.95},
        "score_quality": {
            "available": True,
            "score_target_corr": 0.08,
            "daily_score_spread": {"zero_spread_rate": 0.0, "avg_spread": 0.5},
            "p_hit_calibration": {"ece": 0.03, "brier": 0.2},
        },
        "selection_quality": {"no_trade_rate": 0.2, "avg_trade_count": 2.0, "selected_hit_rate": 0.6},
        "window_quality": {"negative_utility_window_rate": 0.1},
    }

    report = build_root_cause_report(monitoring)

    assert report["finding_count"] == 0
    assert report["primary_blocker_count"] == 0
    assert all(item["status"] == "ok" for item in report["stage_health"].values())
