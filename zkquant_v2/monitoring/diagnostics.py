from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from zkquant_v2.research import brier_score, expected_calibration_error


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.integer, np.floating)):
        return _json_ready(value.item())
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _basic_numeric_stats(series: pd.Series) -> dict[str, float]:
    numeric = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return {
        "missing_rate": _finite(numeric.isna().mean()),
        "mean": _finite(numeric.mean()),
        "std": _finite(numeric.std()),
        "p10": _finite(numeric.quantile(0.10)),
        "p50": _finite(numeric.quantile(0.50)),
        "p90": _finite(numeric.quantile(0.90)),
    }


def _feature_quality(frame: pd.DataFrame, feature_columns: list[str]) -> dict[str, Any]:
    if not feature_columns:
        return {"feature_count": 0, "max_missing_rate": 0.0, "worst_missing_features": []}
    rows = []
    for col in feature_columns:
        if col not in frame.columns:
            rows.append({"feature": col, "missing_rate": 1.0, "inf_count": 0})
            continue
        values = pd.to_numeric(frame[col], errors="coerce")
        rows.append(
            {
                "feature": col,
                "missing_rate": _finite(values.isna().mean()),
                "inf_count": int(np.isinf(values.replace([np.inf, -np.inf], np.nan)).sum()),
            }
        )
    table = pd.DataFrame(rows).sort_values(["missing_rate", "inf_count"], ascending=[False, False])
    return {
        "feature_count": int(len(feature_columns)),
        "max_missing_rate": _finite(table["missing_rate"].max()),
        "worst_missing_features": table.head(10).to_dict(orient="records"),
    }


def _label_quality(frame: pd.DataFrame, target_columns: list[str]) -> dict[str, Any]:
    labels = {col: _basic_numeric_stats(frame[col]) for col in target_columns if col in frame.columns}
    out: dict[str, Any] = {"targets": labels}
    if "y_hit" in frame.columns:
        out["hit_rate_all"] = _finite(pd.to_numeric(frame["y_hit"], errors="coerce").mean())
    if "y_bad" in frame.columns:
        out["bad_rate_all"] = _finite(pd.to_numeric(frame["y_bad"], errors="coerce").mean())
    if "y_fillable" in frame.columns:
        out["fillable_rate_all"] = _finite(pd.to_numeric(frame["y_fillable"], errors="coerce").mean())
    if "y_net" in frame.columns:
        out["net_return_stats"] = _basic_numeric_stats(frame["y_net"])
    return out


def _score_quality(scored: pd.DataFrame, score_col: str, target_col: str, date_col: str) -> dict[str, Any]:
    if scored.empty or score_col not in scored.columns:
        return {"available": False}
    score = pd.to_numeric(scored[score_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    out: dict[str, Any] = {"available": True, "score": _basic_numeric_stats(score)}
    if target_col in scored.columns:
        target = pd.to_numeric(scored[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        mask = score.notna() & target.notna()
        out["score_target_corr"] = _finite(score.loc[mask].corr(target.loc[mask], method="spearman")) if mask.any() else 0.0
    if date_col in scored.columns:
        daily = scored.assign(_score=score).groupby(date_col)["_score"].agg(["count", "mean", "std", "max", "min"])
        daily["spread"] = daily["max"] - daily["min"]
        out["daily_score_spread"] = {
            "avg_count": _finite(daily["count"].mean()),
            "avg_std": _finite(daily["std"].mean()),
            "avg_spread": _finite(daily["spread"].mean()),
            "zero_spread_rate": _finite((daily["spread"].fillna(0.0) <= 1e-12).mean()),
        }
    for prob_col, label_col in [("p_hit", "y_hit"), ("p_bad", "y_bad"), ("p_fill", "y_fillable")]:
        if prob_col in scored.columns and label_col in scored.columns:
            out[f"{prob_col}_calibration"] = {
                "brier": brier_score(scored, prob_col, label_col),
                "ece": expected_calibration_error(scored, prob_col, label_col),
            }
    return out


def _selection_quality(selected: pd.DataFrame, daily: pd.DataFrame, return_col: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if daily.empty:
        out.update({"trading_days": 0, "avg_trade_count": 0.0, "no_trade_rate": 1.0})
    else:
        out.update(
            {
                "trading_days": int(len(daily)),
                "avg_trade_count": _finite(pd.to_numeric(daily.get("trade_count", 0.0), errors="coerce").mean()),
                "no_trade_rate": _finite((pd.to_numeric(daily.get("trade_count", 0.0), errors="coerce") == 0).mean()),
                "avg_turnover": _finite(pd.to_numeric(daily.get("turnover", 0.0), errors="coerce").mean()),
            }
        )
        if "trade_mode" in daily.columns:
            out["trade_mode_counts"] = daily["trade_mode"].astype(str).value_counts().to_dict()
    if not selected.empty and return_col in selected.columns:
        ret = pd.to_numeric(selected[return_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        out["selected_return"] = _basic_numeric_stats(ret)
        out["selected_hit_rate"] = _finite((ret > 0).mean())
        if "instrument" in selected.columns:
            out["top_selected_instruments"] = selected["instrument"].astype(str).value_counts().head(10).to_dict()
    return out


def _window_quality(window_metrics: pd.DataFrame) -> dict[str, Any]:
    if window_metrics.empty:
        return {"window_count": 0}
    out: dict[str, Any] = {"window_count": int(len(window_metrics))}
    utility_col = "topk_utility"
    if utility_col not in window_metrics.columns and "outer_dynamic_topk_utility" in window_metrics.columns:
        utility_col = "outer_dynamic_topk_utility"
    for col in [
        utility_col,
        "cum_return",
        "daily_win_rate",
        "stock_hit_rate",
        "max_drawdown",
        "outer_fixed_topk_utility",
        "outer_dynamic_topk_utility",
        "outer_dynamic_no_trade_rate",
    ]:
        if col in window_metrics.columns:
            out[col] = _basic_numeric_stats(window_metrics[col])
    if utility_col in window_metrics.columns:
        utility = pd.to_numeric(window_metrics[utility_col], errors="coerce")
        out["negative_utility_window_rate"] = _finite((utility < 0).mean())
        out["worst_windows"] = window_metrics.sort_values(utility_col).head(5).to_dict(orient="records")
    return out


def _build_alerts(report: dict[str, Any]) -> list[dict[str, str]]:
    alerts: list[dict[str, str]] = []
    data = report.get("data_quality", {})
    features = report.get("feature_quality", {})
    labels = report.get("label_quality", {})
    score = report.get("score_quality", {})
    selection = report.get("selection_quality", {})
    windows = report.get("window_quality", {})

    if data.get("duplicate_key_count", 0) > 0:
        alerts.append({"level": "P0", "code": "duplicate_signal_keys", "message": "存在重复 instrument/date 样本，可能污染训练或回测。"})
    if features.get("max_missing_rate", 0.0) > 0.2:
        alerts.append({"level": "P1", "code": "feature_missing_high", "message": "至少一个特征缺失率超过 20%。"})
    if labels.get("hit_rate_all", 0.5) in {0.0, 1.0}:
        alerts.append({"level": "P0", "code": "label_degenerate", "message": "命中标签退化为全 0 或全 1。"})
    if score.get("available") and abs(score.get("score_target_corr", 0.0)) < 0.02:
        alerts.append({"level": "P1", "code": "score_target_corr_weak", "message": "模型分数和目标的 Spearman 相关性接近 0。"})
    spread = score.get("daily_score_spread", {})
    if spread.get("zero_spread_rate", 0.0) > 0.2:
        alerts.append({"level": "P1", "code": "score_spread_collapsed", "message": "超过 20% 交易日分数无有效截面区分。"})
    if selection.get("no_trade_rate", 0.0) > 0.9:
        alerts.append({"level": "P2", "code": "gate_too_conservative", "message": "NO_TRADE 比例超过 90%，可能过于保守或分数尺度未校准。"})
    if selection.get("avg_turnover", 0.0) > 0.8:
        alerts.append({"level": "P2", "code": "turnover_high", "message": "平均换手过高，可能被成本吞噬。"})
    if windows.get("negative_utility_window_rate", 0.0) > 0.6:
        alerts.append({"level": "P1", "code": "window_instability", "message": "超过 60% 窗口 TopK utility 为负。"})
    return alerts


def build_monitoring_report(
    *,
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_columns: list[str],
    scored: pd.DataFrame | None = None,
    daily: pd.DataFrame | None = None,
    selected: pd.DataFrame | None = None,
    window_metrics: pd.DataFrame | None = None,
    score_col: str = "model_score",
    target_col: str = "y_net",
    date_col: str = "signal_date",
    instrument_col: str = "instrument",
    return_col: str = "y_net",
) -> dict[str, Any]:
    scored = scored if scored is not None else pd.DataFrame()
    daily = daily if daily is not None else pd.DataFrame()
    selected = selected if selected is not None else pd.DataFrame()
    window_metrics = window_metrics if window_metrics is not None else pd.DataFrame()
    duplicate_key_count = (
        int(frame.duplicated([instrument_col, date_col]).sum())
        if instrument_col in frame.columns and date_col in frame.columns
        else 0
    )
    report = {
        "data_quality": {
            "rows": int(len(frame)),
            "instrument_count": int(frame[instrument_col].nunique()) if instrument_col in frame.columns else 0,
            "date_count": int(pd.to_datetime(frame[date_col]).nunique()) if date_col in frame.columns else 0,
            "duplicate_key_count": duplicate_key_count,
            "date_min": pd.to_datetime(frame[date_col]).min() if date_col in frame.columns and not frame.empty else None,
            "date_max": pd.to_datetime(frame[date_col]).max() if date_col in frame.columns and not frame.empty else None,
        },
        "feature_quality": _feature_quality(frame, feature_columns),
        "label_quality": _label_quality(frame, target_columns),
        "score_quality": _score_quality(scored, score_col, target_col, date_col),
        "selection_quality": _selection_quality(selected, daily, return_col),
        "window_quality": _window_quality(window_metrics),
    }
    report["alerts"] = _build_alerts(report)
    return _json_ready(report)


def write_monitoring_report(output_dir: str | Path, report: dict[str, Any], filename: str = "monitoring_report.json") -> str:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    output = path / filename
    output.write_text(json.dumps(_json_ready(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return str(output)
