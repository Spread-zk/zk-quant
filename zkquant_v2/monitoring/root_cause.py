from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


STAGE_ORDER = [
    "data_ingestion",
    "label_generation",
    "feature_engineering",
    "score_generation",
    "probability_calibration",
    "selection_gate",
    "backtest_execution",
    "window_stability",
]

SEVERITY_RANK = {"P0": 0, "P1": 1, "P2": 2, "INFO": 3}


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
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.integer, np.floating)):
        return _json_ready(value.item())
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _severity_key(item: dict[str, Any]) -> tuple[int, int, str]:
    return (
        SEVERITY_RANK.get(str(item.get("severity", "INFO")), 3),
        STAGE_ORDER.index(item["stage"]) if item.get("stage") in STAGE_ORDER else 99,
        str(item.get("code", "")),
    )


def _stage_status(severity: str | None) -> str:
    if severity == "P0":
        return "fail"
    if severity in {"P1", "P2"}:
        return "warn"
    return "ok"


def build_root_cause_report(monitoring_report: dict[str, Any]) -> dict[str, Any]:
    """Convert monitoring metrics into falsifiable root-cause hypotheses.

    This layer deliberately avoids claiming certainty. A finding is a ranked
    hypothesis with evidence, anti-evidence to look for, and concrete probes.
    """

    findings: list[dict[str, Any]] = []

    def add(
        *,
        stage: str,
        code: str,
        severity: str,
        claim: str,
        evidence: dict[str, Any],
        falsification_tests: list[str],
        next_probes: list[str],
        upstream_dependencies: list[str] | None = None,
        downstream_impact: list[str] | None = None,
        confidence: float = 0.7,
    ) -> None:
        findings.append(
            {
                "stage": stage,
                "code": code,
                "severity": severity,
                "claim": claim,
                "evidence": evidence,
                "falsification_tests": falsification_tests,
                "next_probes": next_probes,
                "upstream_dependencies": upstream_dependencies or [],
                "downstream_impact": downstream_impact or [],
                "confidence": max(0.0, min(1.0, _finite(confidence))),
            }
        )

    data = monitoring_report.get("data_quality", {})
    features = monitoring_report.get("feature_quality", {})
    labels = monitoring_report.get("label_quality", {})
    score = monitoring_report.get("score_quality", {})
    selection = monitoring_report.get("selection_quality", {})
    windows = monitoring_report.get("window_quality", {})

    duplicate_count = int(data.get("duplicate_key_count", 0) or 0)
    if duplicate_count > 0:
        add(
            stage="data_ingestion",
            code="duplicate_signal_keys",
            severity="P0",
            claim="同一 instrument/signal_date 出现重复样本，训练、排序或回测可能被重复记录污染。",
            evidence={"duplicate_key_count": duplicate_count, "rows": data.get("rows")},
            falsification_tests=[
                "按 instrument/signal_date groupby 复算重复键，并追溯到原始输入文件。",
                "去重后重跑同一 walk-forward，比较 TopK utility 和交易名单是否显著变化。",
            ],
            next_probes=[
                "输出重复键明细和来源文件。",
                "检查数据拼接、复权表 join、日历扩面是否造成一对多连接。",
            ],
            downstream_impact=["feature_engineering", "score_generation", "backtest_execution"],
            confidence=0.95,
        )

    max_missing = _finite(features.get("max_missing_rate"))
    if max_missing > 0.2:
        add(
            stage="feature_engineering",
            code="feature_missing_high",
            severity="P1",
            claim="至少一个特征缺失率过高，模型可能学习到缺失模式而不是价格行为。",
            evidence={
                "max_missing_rate": max_missing,
                "worst_missing_features": features.get("worst_missing_features", [])[:5],
            },
            falsification_tests=[
                "删除高缺失特征后重跑，若 out-of-sample 指标改善，则该特征链路有问题。",
                "按日期画缺失率，若集中在测试期或某些股票池，说明存在数据覆盖偏差。",
            ],
            next_probes=[
                "按 feature/date/instrument 三维定位缺失来源。",
                "检查 rolling window 是否需要 warmup mask，而不是直接填充。",
            ],
            upstream_dependencies=["data_ingestion"],
            downstream_impact=["score_generation", "selection_gate"],
            confidence=0.8,
        )

    hit_rate = _finite(labels.get("hit_rate_all"), default=0.5)
    bad_rate = _finite(labels.get("bad_rate_all"), default=0.5)
    fillable_rate = _finite(labels.get("fillable_rate_all"), default=1.0)
    if hit_rate in {0.0, 1.0} or hit_rate < 0.05 or hit_rate > 0.95:
        severity = "P0" if hit_rate in {0.0, 1.0} else "P1"
        add(
            stage="label_generation",
            code="label_distribution_degenerate",
            severity=severity,
            claim="命中标签分布异常，可能是标签定义、交易日期对齐或成本阈值设置错误。",
            evidence={"hit_rate_all": hit_rate, "bad_rate_all": bad_rate, "fillable_rate_all": fillable_rate},
            falsification_tests=[
                "抽样检查 signal_date/trade_date/label_date 是否满足严格递增。",
                "用不扣成本和扣成本两套标签对比 hit_rate 是否合理。",
            ],
            next_probes=[
                "输出 y_net/y_hit/y_bad/y_fillable 的分日期分布。",
                "核验 open-to-open 标签是否使用 t+1 买入、t+2 卖出价格。",
            ],
            upstream_dependencies=["data_ingestion"],
            downstream_impact=["score_generation", "probability_calibration", "backtest_execution"],
            confidence=0.9,
        )

    if fillable_rate < 0.7:
        add(
            stage="label_generation",
            code="fillability_low",
            severity="P1",
            claim="可成交标签比例偏低，模型可能主要在学习无法真实成交的候选。",
            evidence={"fillable_rate_all": fillable_rate},
            falsification_tests=[
                "禁用 auction/limit/suspend 约束重跑标签，观察 fillable_rate 是否恢复。",
                "按日期和股票统计 fill_fail，确认是否来自涨停买不进、停牌或集合竞价容量不足。",
            ],
            next_probes=[
                "分解 y_fill_fail 的来源：停牌、涨跌停、集合竞价容量、缺报价。",
                "单独回测 fillable 子样本和 unfillable 子样本的收益差异。",
            ],
            upstream_dependencies=["data_ingestion"],
            downstream_impact=["selection_gate", "backtest_execution"],
            confidence=0.75,
        )

    if score.get("available"):
        corr = _finite(score.get("score_target_corr"))
        if abs(corr) < 0.02:
            add(
                stage="score_generation",
                code="score_target_corr_weak",
                severity="P1",
                claim="模型分数与目标收益的截面秩相关接近 0，排序器没有稳定捕捉训练目标。",
                evidence={"score_target_corr": corr},
                falsification_tests=[
                    "按 walk-forward 窗口分别计算相关性，若只有少数窗口失效则优先查 regime/window。",
                    "用简单基线特征分数对比，若基线更强则模型训练或目标设定有问题。",
                ],
                next_probes=[
                    "输出 daily Spearman IC 序列和分布。",
                    "检查模型输入是否包含常数列、高缺失列或目标泄露剔除过度。",
                ],
                upstream_dependencies=["feature_engineering", "label_generation"],
                downstream_impact=["selection_gate", "backtest_execution"],
                confidence=0.8,
            )
        elif abs(corr) < 0.05:
            add(
                stage="score_generation",
                code="score_target_corr_marginal",
                severity="P2",
                claim="模型分数与目标收益相关性偏弱，需要确认排序边际是否足以覆盖成本和噪声。",
                evidence={"score_target_corr": corr},
                falsification_tests=[
                    "比较 Top1/Top3/Top5 分层收益是否单调。",
                    "对 score 做日期内分位桶，检验高分桶是否显著优于低分桶。",
                ],
                next_probes=["记录每日 IC、ICIR 和分位桶收益。"],
                upstream_dependencies=["feature_engineering", "label_generation"],
                downstream_impact=["selection_gate"],
                confidence=0.65,
            )

        spread = score.get("daily_score_spread", {})
        zero_spread_rate = _finite(spread.get("zero_spread_rate"))
        avg_spread = _finite(spread.get("avg_spread"))
        if zero_spread_rate > 0.2 or avg_spread <= 1e-12:
            add(
                stage="score_generation",
                code="score_spread_collapsed",
                severity="P1",
                claim="部分交易日分数没有有效截面区分度，TopK 选择可能退化为随机或原始顺序。",
                evidence={"zero_spread_rate": zero_spread_rate, "avg_spread": avg_spread},
                falsification_tests=[
                    "检查这些日期的 feature matrix 方差是否也坍缩。",
                    "在相同日期用原始模型 predict 输出确认是否全常数。",
                ],
                next_probes=[
                    "保存 collapsed date 列表。",
                    "检查训练窗口是否太短、模型正则过强或目标全常数。",
                ],
                upstream_dependencies=["feature_engineering", "model_training"],
                downstream_impact=["selection_gate"],
                confidence=0.85,
            )

    for prob_name in ["p_hit", "p_bad", "p_fill"]:
        calibration = score.get(f"{prob_name}_calibration", {})
        ece = _finite(calibration.get("ece"))
        brier = _finite(calibration.get("brier"))
        if ece > 0.1:
            severity = "P1"
        elif ece > 0.05:
            severity = "P2"
        else:
            continue
        add(
            stage="probability_calibration",
            code=f"{prob_name}_calibration_error_high",
            severity=severity,
            claim=f"{prob_name} 校准误差偏高，不能直接按概率阈值解释交易置信度。",
            evidence={"ece": ece, "brier": brier},
            falsification_tests=[
                "按概率分箱检查 predicted probability 与 realized frequency 是否单调接近。",
                "在独立验证窗口做 isotonic/logistic calibration 后比较 gate 表现。",
            ],
            next_probes=[
                f"输出 {prob_name} calibration table。",
                "区分模型排序能力与概率校准能力，避免用未校准概率直接做 NO_TRADE。",
            ],
            upstream_dependencies=["score_generation", "label_generation"],
            downstream_impact=["selection_gate"],
            confidence=0.75,
        )

    no_trade_rate = _finite(selection.get("no_trade_rate"))
    avg_trade_count = _finite(selection.get("avg_trade_count"))
    selected_hit_rate = _finite(selection.get("selected_hit_rate"), default=float("nan"))
    if no_trade_rate > 0.9:
        add(
            stage="selection_gate",
            code="gate_too_conservative",
            severity="P2",
            claim="NO_TRADE 比例过高，可能是 gate 阈值过严、分数尺度未校准或样本期机会稀少。",
            evidence={"no_trade_rate": no_trade_rate, "avg_trade_count": avg_trade_count},
            falsification_tests=[
                "固定模型不变，仅扫描 gate 阈值，观察交易频率和 out-of-sample utility 曲线。",
                "比较 fixed TopK 与 dynamic gate，若 fixed 有收益而 dynamic 空仓过多，则优先查 gate。",
            ],
            next_probes=[
                "记录每个 NO_TRADE 日的 reason_codes、top1_score、top1/top3 gap。",
                "把 gate 阈值和模型分数分位数绑定，避免绝对分数尺度漂移。",
            ],
            upstream_dependencies=["score_generation", "probability_calibration"],
            downstream_impact=["backtest_execution", "production_recommendation"],
            confidence=0.8,
        )
    elif no_trade_rate < 0.02 and avg_trade_count > 0:
        add(
            stage="selection_gate",
            code="gate_too_aggressive",
            severity="P2",
            claim="几乎从不空仓，dynamic gate 可能没有真正过滤低置信度日期。",
            evidence={"no_trade_rate": no_trade_rate, "avg_trade_count": avg_trade_count},
            falsification_tests=[
                "检查低分日期是否仍输出 TOP3。",
                "比较启用/禁用 gate 后的尾部亏损率。",
            ],
            next_probes=["输出 trade_mode 分布和按 confidence 分组的收益。"],
            upstream_dependencies=["score_generation", "probability_calibration"],
            downstream_impact=["tail_risk", "backtest_execution"],
            confidence=0.65,
        )

    if math.isfinite(selected_hit_rate) and "hit_rate_all" in labels and selected_hit_rate <= hit_rate:
        add(
            stage="selection_gate",
            code="selection_not_better_than_universe",
            severity="P1",
            claim="被选股票命中率没有高于全样本命中率，排序或 gate 没有形成有效增益。",
            evidence={"selected_hit_rate": selected_hit_rate, "hit_rate_all": hit_rate},
            falsification_tests=[
                "比较 selected、Top score bucket、全市场三组收益和命中率。",
                "固定候选池改用随机选择多次 bootstrap，检验策略是否显著优于随机。",
            ],
            next_probes=[
                "输出每日选股与全市场同日基准的 paired difference。",
                "拆分原因：score 无效、gate 阈值错误、交易约束剔除后候选不足。",
            ],
            upstream_dependencies=["score_generation", "probability_calibration"],
            downstream_impact=["backtest_execution"],
            confidence=0.7,
        )

    avg_turnover = _finite(selection.get("avg_turnover"))
    if avg_turnover > 0.8:
        add(
            stage="backtest_execution",
            code="turnover_high",
            severity="P2",
            claim="换手率过高，收益可能被真实成本、滑点和冲击成本吞噬。",
            evidence={"avg_turnover": avg_turnover},
            falsification_tests=[
                "用 2x/3x 成本和滑点做敏感性分析。",
                "加最大换手约束后重跑，若收益更稳则当前信号过度换仓。",
            ],
            next_probes=[
                "输出按日期的 turnover 和 cost_adjusted_return。",
                "分解收益来源：持仓收益、换仓收益、成本损耗。",
            ],
            upstream_dependencies=["selection_gate"],
            downstream_impact=["production_execution"],
            confidence=0.7,
        )

    negative_window_rate = _finite(windows.get("negative_utility_window_rate"))
    if negative_window_rate > 0.6:
        add(
            stage="window_stability",
            code="window_instability",
            severity="P1",
            claim="多数验证窗口 TopK utility 为负，策略收益不具备稳定可迁移性。",
            evidence={
                "negative_utility_window_rate": negative_window_rate,
                "worst_windows": windows.get("worst_windows", [])[:3],
            },
            falsification_tests=[
                "做 anchored/rolling 两种 walk-forward 对比，确认不是切分偶然性。",
                "按市场 regime、波动率、成交额环境分层，确认失效是否集中于特定状态。",
            ],
            next_probes=[
                "输出每个窗口的参数、样本数、IC、TopK utility 和 market regime。",
                "禁止在失败窗口之后回看调参，改用嵌套 walk-forward 固化选择规则。",
            ],
            upstream_dependencies=["score_generation", "selection_gate", "market_regime"],
            downstream_impact=["production_readiness"],
            confidence=0.85,
        )

    findings.sort(key=_severity_key)

    stage_health: dict[str, dict[str, Any]] = {
        stage: {"status": "ok", "worst_severity": None, "finding_count": 0, "codes": []} for stage in STAGE_ORDER
    }
    for item in findings:
        stage = item["stage"]
        if stage not in stage_health:
            stage_health[stage] = {"status": "ok", "worst_severity": None, "finding_count": 0, "codes": []}
        current = stage_health[stage]
        current["finding_count"] += 1
        current["codes"].append(item["code"])
        old = current["worst_severity"]
        if old is None or SEVERITY_RANK.get(item["severity"], 3) < SEVERITY_RANK.get(old, 3):
            current["worst_severity"] = item["severity"]
            current["status"] = _stage_status(item["severity"])

    primary_blockers = [item for item in findings if item["severity"] in {"P0", "P1"}]
    report = {
        "methodology": {
            "principle": "每个结论必须是可证伪的根因假设，而不是不可追踪的泛化告警。",
            "diagnostic_order": STAGE_ORDER,
            "severity_definition": {
                "P0": "必须先处理，否则结果不可信。",
                "P1": "高优先级问题，会显著影响策略结论。",
                "P2": "需要监控或调参验证的问题。",
                "INFO": "记录性信息。",
            },
        },
        "stage_health": stage_health,
        "finding_count": len(findings),
        "primary_blocker_count": len(primary_blockers),
        "primary_blockers": primary_blockers,
        "findings": findings,
        "root_cause_chain": [
            {
                "order": idx + 1,
                "stage": item["stage"],
                "code": item["code"],
                "severity": item["severity"],
                "claim": item["claim"],
                "first_probe": item["next_probes"][0] if item["next_probes"] else None,
            }
            for idx, item in enumerate(findings[:10])
        ],
    }
    return _json_ready(report)


def write_root_cause_report(
    output_dir: str | Path,
    report: dict[str, Any],
    filename: str = "root_cause_report.json",
) -> str:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    output = path / filename
    output.write_text(json.dumps(_json_ready(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return str(output)
