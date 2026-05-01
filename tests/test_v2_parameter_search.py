import pandas as pd

from zkquant_v2.research import ParameterSearchConfig, run_parameter_search


def test_parameter_search_returns_ranked_trials():
    rows = []
    for day in pd.date_range("2026-01-01", periods=14, freq="D"):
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

    result = run_parameter_search(
        frame,
        ["feature", "baseline_score"],
        ParameterSearchConfig(
            targets=("y_net",),
            topks=(1,),
            model_types=("sklearn",),
            train_days=(6,),
            test_days=(3,),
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

    assert len(result) == 1
    assert result.iloc[0]["target"] == "y_net"
    assert result.iloc[0]["model_type"] == "sklearn"
    assert result.iloc[0]["hit_weight"] == 0.02
    assert "dynamic_topk_utility" in result.columns
