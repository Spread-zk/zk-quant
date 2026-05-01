from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TopKGateConfig:
    max_k: int = 3
    top3_threshold: float = 0.80
    top2_threshold: float = 0.65
    top1_threshold: float = 0.55
    min_top1_score: float | None = 0.0
    min_candidates: int = 3
    min_score_std: float = 1e-9


@dataclass(frozen=True)
class TopKGateDecision:
    trade_mode: str
    confidence: float
    selected: list[str]
    excluded: list[dict[str, str]]
    reason_codes: list[str]
    diagnostics: dict[str, float]

    def selected_k(self) -> int:
        return len(self.selected)

    def as_dict(self) -> dict[str, object]:
        return {
            "trade_mode": self.trade_mode,
            "confidence": self.confidence,
            "selected": self.selected,
            "excluded": self.excluded,
            "reason_codes": self.reason_codes,
            "diagnostics": self.diagnostics,
        }


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def apply_topk_confidence_gate(
    candidates: pd.DataFrame,
    score_col: str,
    instrument_col: str = "instrument",
    config: TopKGateConfig | None = None,
) -> TopKGateDecision:
    cfg = config or TopKGateConfig()
    if candidates.empty:
        return TopKGateDecision(
            trade_mode="NO_TRADE",
            confidence=0.0,
            selected=[],
            excluded=[],
            reason_codes=["empty_candidates", "no_trade_low_confidence"],
            diagnostics={},
        )
    missing = {score_col, instrument_col} - set(candidates.columns)
    if missing:
        raise ValueError(f"missing gate columns: {sorted(missing)}")

    day = candidates[[instrument_col, score_col]].copy()
    day[score_col] = pd.to_numeric(day[score_col], errors="coerce")
    day = day.dropna(subset=[score_col]).sort_values(score_col, ascending=False)
    if len(day) < cfg.min_candidates:
        return TopKGateDecision(
            trade_mode="NO_TRADE",
            confidence=0.0,
            selected=[],
            excluded=[{"instrument": str(x), "reason": "candidate_count_too_low"} for x in day[instrument_col].tolist()],
            reason_codes=["candidate_count_too_low", "no_trade_low_confidence"],
            diagnostics={"candidate_count": float(len(day))},
        )

    scores = day[score_col].astype(float).to_numpy()
    score_std = float(np.nanstd(scores))
    safe_std = max(score_std, cfg.min_score_std)
    top1 = float(scores[0])
    top3 = float(scores[min(2, len(scores) - 1)])
    top10 = float(scores[min(9, len(scores) - 1)])
    mean = float(np.nanmean(scores))

    z_top1 = (top1 - mean) / safe_std
    gap_top1_top3 = (top1 - top3) / safe_std
    gap_top3_top10 = (top3 - top10) / safe_std
    confidence = (
        0.35
        + 0.20 * _clip01(z_top1 / 2.0)
        + 0.25 * _clip01(gap_top1_top3)
        + 0.15 * _clip01(gap_top3_top10)
        + 0.05 * _clip01((len(day) - cfg.min_candidates) / 20.0)
    )
    confidence = _clip01(confidence)

    reason_codes: list[str] = []
    if gap_top1_top3 >= 0.75:
        reason_codes.append("rank_margin_strong")
    elif gap_top1_top3 >= 0.35:
        reason_codes.append("rank_margin_ok")
    else:
        reason_codes.append("rank_margin_weak")
    if gap_top3_top10 >= 0.35:
        reason_codes.append("topk_signal_separated")
    else:
        reason_codes.append("topk_signal_not_separated")

    if cfg.min_top1_score is not None and top1 < cfg.min_top1_score:
        mode = "NO_TRADE"
        k = 0
        reason_codes.extend(["top1_score_below_min", "no_trade_low_confidence"])
    elif confidence >= cfg.top3_threshold:
        mode = "TOP3"
        k = min(3, cfg.max_k)
    elif confidence >= cfg.top2_threshold:
        mode = "TOP2"
        k = min(2, cfg.max_k)
    elif confidence >= cfg.top1_threshold:
        mode = "TOP1"
        k = 1
    else:
        mode = "NO_TRADE"
        k = 0
        reason_codes.append("no_trade_low_confidence")

    selected = [str(x) for x in day.head(k)[instrument_col].tolist()]
    excluded = [
        {"instrument": str(x), "reason": "outside_dynamic_topk"}
        for x in day.iloc[k : cfg.max_k][instrument_col].tolist()
    ]
    return TopKGateDecision(
        trade_mode=mode,
        confidence=confidence,
        selected=selected,
        excluded=excluded,
        reason_codes=reason_codes,
        diagnostics={
            "candidate_count": float(len(day)),
            "score_std": score_std,
            "z_top1": float(z_top1),
            "gap_top1_top3_z": float(gap_top1_top3),
            "gap_top3_top10_z": float(gap_top3_top10),
        },
    )
