from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from zkquant_v2.data_registry import assert_feature_columns_are_clean


@dataclass(frozen=True)
class MetaRankerConfig:
    model_type: str = "sklearn"
    max_iter: int = 120
    learning_rate: float = 0.05
    max_leaf_nodes: int = 15
    min_samples_leaf: int = 10
    l2_regularization: float = 0.1
    random_state: int = 42
    min_train_rows: int = 50
    expected_return_weight: float = 1.0
    hit_weight: float = 0.02
    bad_weight: float = 0.05
    fill_weight: float = 0.01


class SklearnMetaRanker:
    """First clean-room ranker trained only on walk-forward training windows."""

    def __init__(self, feature_columns: list[str], config: MetaRankerConfig | None = None):
        assert_feature_columns_are_clean(feature_columns)
        self.feature_columns = list(feature_columns)
        self.config = config or MetaRankerConfig()
        self.model: Pipeline | None = None
        self.fallback_score: float = 0.0

    def fit(self, frame: pd.DataFrame, target_col: str = "y_utility") -> "SklearnMetaRanker":
        missing = set(self.feature_columns + [target_col]) - set(frame.columns)
        if missing:
            raise ValueError(f"missing model columns: {sorted(missing)}")

        train = frame.dropna(subset=[target_col]).copy()
        if len(train) < self.config.min_train_rows:
            self.model = None
            self.fallback_score = float(pd.to_numeric(train[target_col], errors="coerce").mean() or 0.0)
            return self

        x = train[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        y = pd.to_numeric(train[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        mask = y.notna()
        x = x.loc[mask]
        y = y.loc[mask]
        if len(y) < self.config.min_train_rows:
            self.model = None
            self.fallback_score = float(y.mean() if len(y) else 0.0)
            return self

        self.fallback_score = float(y.mean())
        self.model = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    GradientBoostingRegressor(
                        loss="huber",
                        n_estimators=self.config.max_iter,
                        learning_rate=self.config.learning_rate,
                        max_leaf_nodes=self.config.max_leaf_nodes,
                        min_samples_leaf=self.config.min_samples_leaf,
                        random_state=self.config.random_state,
                    ),
                ),
            ]
        )
        self.model.fit(x, y)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        missing = set(self.feature_columns) - set(frame.columns)
        if missing:
            raise ValueError(f"missing feature columns: {sorted(missing)}")
        if frame.empty:
            return np.array([], dtype=float)
        if self.model is None:
            return np.full(len(frame), self.fallback_score, dtype=float)
        x = frame[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        return np.asarray(self.model.predict(x), dtype=float)

    def score_frame(self, frame: pd.DataFrame, score_col: str = "model_score") -> pd.DataFrame:
        scored = frame.copy()
        scored[score_col] = self.predict(scored)
        return scored


class LightGBMMetaRanker:
    """Optional LambdaMART ranker grouped by signal_date.

    The target remains continuous, but it is converted into per-date ordinal
    relevance buckets so the model optimizes cross-sectional ordering.
    """

    def __init__(self, feature_columns: list[str], config: MetaRankerConfig | None = None, date_col: str = "signal_date"):
        assert_feature_columns_are_clean(feature_columns)
        self.feature_columns = list(feature_columns)
        self.config = config or MetaRankerConfig(model_type="lightgbm")
        self.date_col = date_col
        self.model = None
        self.imputer: SimpleImputer | None = None
        self.fallback_score: float = 0.0

    def fit(self, frame: pd.DataFrame, target_col: str = "y_utility") -> "LightGBMMetaRanker":
        missing = set(self.feature_columns + [target_col, self.date_col]) - set(frame.columns)
        if missing:
            raise ValueError(f"missing model columns: {sorted(missing)}")

        train = frame.dropna(subset=[target_col, self.date_col]).sort_values(self.date_col).copy()
        if len(train) < self.config.min_train_rows:
            self.fallback_score = float(pd.to_numeric(train[target_col], errors="coerce").mean() or 0.0)
            self.model = None
            return self

        y_raw = pd.to_numeric(train[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        mask = y_raw.notna()
        train = train.loc[mask].copy()
        y_raw = y_raw.loc[mask]
        if len(y_raw) < self.config.min_train_rows:
            self.fallback_score = float(y_raw.mean() if len(y_raw) else 0.0)
            self.model = None
            return self

        try:
            from lightgbm import LGBMRanker
        except Exception as exc:  # pragma: no cover - exercised only without optional dependency
            raise RuntimeError("LightGBM is not installed; use model_type='sklearn' or install lightgbm.") from exc

        x = train[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        self.imputer = SimpleImputer(strategy="median")
        x_arr = pd.DataFrame(self.imputer.fit_transform(x), columns=self.feature_columns, index=train.index)
        rank_pct = train.groupby(self.date_col)[target_col].rank(method="first", pct=True)
        relevance = np.floor(rank_pct.to_numpy(dtype=float) * 5.0).clip(0, 4).astype(int)
        group = train.groupby(self.date_col, sort=False).size().astype(int).tolist()

        self.fallback_score = float(y_raw.mean())
        self.model = LGBMRanker(
            objective="lambdarank",
            n_estimators=self.config.max_iter,
            learning_rate=self.config.learning_rate,
            num_leaves=max(2, self.config.max_leaf_nodes),
            min_child_samples=max(1, self.config.min_samples_leaf),
            reg_lambda=self.config.l2_regularization,
            random_state=self.config.random_state,
            n_jobs=1,
            verbose=-1,
        )
        self.model.fit(x_arr, relevance, group=group)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        missing = set(self.feature_columns) - set(frame.columns)
        if missing:
            raise ValueError(f"missing feature columns: {sorted(missing)}")
        if frame.empty:
            return np.array([], dtype=float)
        if self.model is None or self.imputer is None:
            return np.full(len(frame), self.fallback_score, dtype=float)
        x = frame[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        x_arr = pd.DataFrame(self.imputer.transform(x), columns=self.feature_columns, index=frame.index)
        return np.asarray(self.model.predict(x_arr), dtype=float)

    def score_frame(self, frame: pd.DataFrame, score_col: str = "model_score") -> pd.DataFrame:
        scored = frame.copy()
        scored[score_col] = self.predict(scored)
        return scored


class MultiTaskMetaRanker:
    """Multi-head utility ranker for short-horizon TopK selection."""

    def __init__(self, feature_columns: list[str], config: MetaRankerConfig | None = None):
        assert_feature_columns_are_clean(feature_columns)
        self.feature_columns = list(feature_columns)
        self.config = config or MetaRankerConfig(model_type="multitask")
        self.return_model: Pipeline | None = None
        self.hit_model: Pipeline | None = None
        self.bad_model: Pipeline | None = None
        self.fill_model: Pipeline | None = None
        self.fallback_expected_return: float = 0.0
        self.fallback_p_hit: float = 0.0
        self.fallback_p_bad: float = 0.0
        self.fallback_p_fill: float = 1.0

    def _regressor(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    GradientBoostingRegressor(
                        loss="huber",
                        n_estimators=self.config.max_iter,
                        learning_rate=self.config.learning_rate,
                        max_leaf_nodes=self.config.max_leaf_nodes,
                        min_samples_leaf=self.config.min_samples_leaf,
                        random_state=self.config.random_state,
                    ),
                ),
            ]
        )

    def _classifier(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=self.config.max_iter,
                        learning_rate=self.config.learning_rate,
                        max_leaf_nodes=self.config.max_leaf_nodes,
                        min_samples_leaf=self.config.min_samples_leaf,
                        random_state=self.config.random_state,
                    ),
                ),
            ]
        )

    def _fit_regressor(self, train: pd.DataFrame, target_col: str) -> Pipeline | None:
        y = pd.to_numeric(train[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        mask = y.notna()
        if int(mask.sum()) < self.config.min_train_rows:
            return None
        model = self._regressor()
        model.fit(train.loc[mask, self.feature_columns].replace([np.inf, -np.inf], np.nan), y.loc[mask])
        return model

    def _fit_classifier(self, train: pd.DataFrame, target_col: str) -> Pipeline | None:
        y = pd.to_numeric(train[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        mask = y.notna()
        if int(mask.sum()) < self.config.min_train_rows:
            return None
        y_int = y.loc[mask].astype(int)
        if y_int.nunique() < 2:
            return None
        model = self._classifier()
        model.fit(train.loc[mask, self.feature_columns].replace([np.inf, -np.inf], np.nan), y_int)
        return model

    def fit(self, frame: pd.DataFrame, target_col: str = "y_net") -> "MultiTaskMetaRanker":
        required = set(self.feature_columns + [target_col, "y_hit", "y_bad"])
        if "y_fill_rate" not in frame.columns and "y_fillable" not in frame.columns:
            required.add("y_fill_rate")
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"missing model columns: {sorted(missing)}")

        train = frame.copy()
        y_return = pd.to_numeric(train[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        y_hit = pd.to_numeric(train["y_hit"], errors="coerce").replace([np.inf, -np.inf], np.nan)
        y_bad = pd.to_numeric(train["y_bad"], errors="coerce").replace([np.inf, -np.inf], np.nan)
        fill_col = "y_fill_rate" if "y_fill_rate" in train.columns else "y_fillable"
        y_fill = pd.to_numeric(train[fill_col], errors="coerce").replace([np.inf, -np.inf], np.nan)

        self.fallback_expected_return = float(y_return.mean() if y_return.notna().any() else 0.0)
        self.fallback_p_hit = float(y_hit.mean() if y_hit.notna().any() else 0.0)
        self.fallback_p_bad = float(y_bad.mean() if y_bad.notna().any() else 0.0)
        self.fallback_p_fill = float(y_fill.mean() if y_fill.notna().any() else 1.0)

        self.return_model = self._fit_regressor(train, target_col)
        self.hit_model = self._fit_classifier(train, "y_hit")
        self.bad_model = self._fit_classifier(train, "y_bad")
        self.fill_model = self._fit_regressor(train, fill_col)
        return self

    def _predict_regressor(self, model: Pipeline | None, frame: pd.DataFrame, fallback: float) -> np.ndarray:
        if frame.empty:
            return np.array([], dtype=float)
        if model is None:
            return np.full(len(frame), fallback, dtype=float)
        x = frame[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        return np.asarray(model.predict(x), dtype=float)

    def _predict_positive_proba(self, model: Pipeline | None, frame: pd.DataFrame, fallback: float) -> np.ndarray:
        if frame.empty:
            return np.array([], dtype=float)
        if model is None:
            return np.full(len(frame), fallback, dtype=float)
        x = frame[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        classifier = model.named_steps["classifier"]
        proba = np.asarray(model.predict_proba(x), dtype=float)
        classes = list(classifier.classes_)
        if 1 not in classes:
            return np.zeros(len(frame), dtype=float)
        return proba[:, classes.index(1)]

    def predict_components(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns) - set(frame.columns)
        if missing:
            raise ValueError(f"missing feature columns: {sorted(missing)}")
        return pd.DataFrame(
            {
                "expected_return": self._predict_regressor(
                    self.return_model, frame, self.fallback_expected_return
                ),
                "p_hit": self._predict_positive_proba(self.hit_model, frame, self.fallback_p_hit),
                "p_bad": self._predict_positive_proba(self.bad_model, frame, self.fallback_p_bad),
                "p_fill": np.clip(
                    self._predict_regressor(self.fill_model, frame, self.fallback_p_fill),
                    0.0,
                    1.0,
                ),
            },
            index=frame.index,
        )

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        components = self.predict_components(frame)
        score = (
            self.config.expected_return_weight * components["expected_return"]
            + self.config.hit_weight * (components["p_hit"] - self.fallback_p_hit)
            - self.config.bad_weight * (components["p_bad"] - self.fallback_p_bad)
            + self.config.fill_weight * (components["p_fill"] - self.fallback_p_fill)
        )
        return score.to_numpy(dtype=float)

    def score_frame(self, frame: pd.DataFrame, score_col: str = "model_score") -> pd.DataFrame:
        scored = frame.copy()
        components = self.predict_components(scored)
        for col in components.columns:
            scored[col] = components[col]
        scored[score_col] = self.predict(scored)
        return scored


def build_meta_ranker(feature_columns: list[str], config: MetaRankerConfig | None = None):
    cfg = config or MetaRankerConfig()
    model_type = cfg.model_type.lower()
    if model_type in {"sklearn", "gbdt", "gradient_boosting"}:
        return SklearnMetaRanker(feature_columns, cfg)
    if model_type in {"lightgbm", "lgbm", "lambdamart"}:
        return LightGBMMetaRanker(feature_columns, cfg)
    if model_type in {"multitask", "multi_task", "multihead", "multi_head"}:
        return MultiTaskMetaRanker(feature_columns, cfg)
    raise ValueError(f"unsupported model_type: {cfg.model_type!r}")
