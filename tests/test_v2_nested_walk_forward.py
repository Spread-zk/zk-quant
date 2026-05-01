import pandas as pd

from zkquant_v2.research import ParameterSearchConfig, run_nested_walk_forward
from zkquant_v2.splits import WalkForwardConfig


def test_nested_walk_forward_freezes_outer_test_windows(tmp_path):
    rows = []
    for day in pd.date_range("2026-01-01", periods=18, freq="D"):
        for instrument, value in [("a", 0.1), ("b", 0.8), ("c", 0.4)]:
            rows.append(
                {
                    "signal_date": day,
                    "instrument": instrument,
                    "feature": value,
                    "baseline_score": value,
                    "y_net": value - 0.2,
                    "y_utility": value - 0.2,
                }
            )
    frame = pd.DataFrame(rows)

    result = run_nested_walk_forward(
        frame,
        ["feature", "baseline_score"],
        outer_config=WalkForwardConfig(train_days=10, test_days=4, step_days=4),
        search_config=ParameterSearchConfig(
            targets=("y_net",),
            topks=(1,),
            model_types=("sklearn",),
            train_days=(5,),
            test_days=(2,),
            max_iters=(10,),
            learning_rates=(0.05,),
            max_leaf_nodes=(3,),
            min_samples_leaf=(2,),
            expected_return_weights=(1.0,),
            hit_weights=(0.02,),
            bad_weights=(0.05,),
            fill_weights=(0.01,),
            max_trials=1,
        ),
    )

    assert len(result.outer_windows) >= 1
    assert result.scored["signal_date"].min() > frame["signal_date"].min()
    assert result.outer_windows["selected_target"].eq("y_net").all()
    assert result.outer_windows["selected_model_type"].eq("sklearn").all()
    assert result.outer_windows["selected_hit_weight"].eq(0.02).all()
    assert "topk_utility" in result.dynamic_metrics

    artifacts = result.write_artifacts(tmp_path / "nested_run")
    assert set(artifacts) == {
        "summary_json",
        "outer_windows_csv",
        "scored_csv",
        "fixed_selected_csv",
        "fixed_daily_csv",
        "dynamic_selected_csv",
        "dynamic_daily_csv",
    }
    assert (tmp_path / "nested_run" / "summary.json").exists()
    assert (tmp_path / "nested_run" / "outer_windows.csv").exists()
    assert "NaN" not in (tmp_path / "nested_run" / "summary.json").read_text(encoding="utf-8")
