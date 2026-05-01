import pandas as pd
import pytest

from zkquant_v2.models import LightGBMMetaRanker, MetaRankerConfig, MultiTaskMetaRanker, SklearnMetaRanker, build_meta_ranker


def test_meta_ranker_learns_direction_on_synthetic_data():
    frame = pd.DataFrame(
        {
            "x1": list(range(80)),
            "x2": [1.0] * 80,
        }
    )
    frame["y_utility"] = frame["x1"] / 100.0

    ranker = SklearnMetaRanker(
        ["x1", "x2"],
        MetaRankerConfig(max_iter=30, min_train_rows=20, min_samples_leaf=2, random_state=1),
    ).fit(frame, target_col="y_utility")
    pred = ranker.predict(pd.DataFrame({"x1": [5, 70], "x2": [1.0, 1.0]}))

    assert pred[1] > pred[0]


def test_build_meta_ranker_supports_sklearn_alias():
    ranker = build_meta_ranker(["x1"], MetaRankerConfig(model_type="gbdt"))
    assert isinstance(ranker, SklearnMetaRanker)


def test_build_meta_ranker_supports_multitask_alias():
    ranker = build_meta_ranker(["x1"], MetaRankerConfig(model_type="multitask"))
    assert isinstance(ranker, MultiTaskMetaRanker)


def test_multitask_ranker_scores_hit_return_bad_and_fill():
    frame = pd.DataFrame(
        {
            "x1": list(range(80)),
            "x2": [1.0] * 80,
        }
    )
    frame["y_net"] = frame["x1"] / 100.0 - 0.2
    frame["y_hit"] = (frame["x1"] >= 50).astype(int)
    frame["y_bad"] = (frame["x1"] < 10).astype(int)
    frame["y_fill_rate"] = 1.0

    ranker = MultiTaskMetaRanker(
        ["x1", "x2"],
        MetaRankerConfig(model_type="multitask", max_iter=20, min_train_rows=20, min_samples_leaf=2, random_state=1),
    ).fit(frame, target_col="y_net")
    scored = ranker.score_frame(pd.DataFrame({"x1": [5, 70], "x2": [1.0, 1.0]}), score_col="score")

    assert {"expected_return", "p_hit", "p_bad", "p_fill", "score"} <= set(scored.columns)
    assert scored.loc[1, "score"] > scored.loc[0, "score"]
    assert scored["p_fill"].between(0.0, 1.0).all()


def test_lightgbm_ranker_learns_cross_sectional_order():
    pytest.importorskip("lightgbm")
    rows = []
    for day in pd.date_range("2026-01-01", periods=20, freq="D"):
        for instrument, value in [("a", 0.1), ("b", 0.9), ("c", 0.5), ("d", 0.2)]:
            rows.append(
                {
                    "signal_date": day,
                    "instrument": instrument,
                    "x1": value,
                    "x2": value * 2,
                    "y_utility": value,
                }
            )
    frame = pd.DataFrame(rows)
    ranker = LightGBMMetaRanker(
        ["x1", "x2"],
        MetaRankerConfig(model_type="lightgbm", max_iter=20, min_train_rows=20, min_samples_leaf=2, random_state=1),
    ).fit(frame, target_col="y_utility")
    pred = ranker.predict(pd.DataFrame({"x1": [0.1, 0.9], "x2": [0.2, 1.8]}))

    assert pred[1] > pred[0]
