# zkquant_v2

独立的 A 股日频短线 TopK 量化系统骨架。

本目录不复用旧系统模型权重，也不接真实交易。第一版只建立可审计的研究闭环：

```text
原始 CSV
 -> 标准化行情表
 -> 主板 / 可交易过滤
 -> signal_date / trade_date / label_date 标签
 -> TopK 回测指标
 -> 防泄露检查
```

核心约束：

- `signal_date < trade_date < label_date`
- `y_*`、`label_*`、`future_*` 字段不得进入训练特征
- 默认标签为 next-session open-to-open：信号日 t，次日开盘买入，下一交易日开盘卖出
- 默认不调用 Tushare、LLM、WorldMonitor、券商接口

当前 MVP 链路：

```text
原始 CSV
 -> as-of 元数据与动态复权来源检查
 -> daily + factor 自建调整价
 -> 主板过滤
 -> 可交易掩码
 -> baseline / 参数化量价特征
 -> open-to-open 标签 + fillable 标签
 -> walk-forward 时间切分
 -> sklearn meta-ranker 重新训练
 -> 固定 TopK 回测
 -> dynamic TopK / NO_TRADE 回测
```

常用命令：

```powershell
python -m zkquant_v2.cli smoke-backtest --max-files 20 --topk 3
python -m zkquant_v2.cli show-tushare-specs
python -m zkquant_v2.cli train-walk-forward --max-files 20 --topk 3 --train-days 80 --test-days 20 --max-iter 30 --target y_net
python -m zkquant_v2.cli search-params --max-files 20 --max-trials 4 --show-top 4 --targets y_net,y_utility --topks 1,3 --output-dir reports/search_smoke
python -m zkquant_v2.cli search-params --max-files 20 --max-trials 6 --targets y_net,y_utility --topks 1,3 --model-types sklearn,multitask,lightgbm --output-dir reports/model_family_search
python -m zkquant_v2.cli search-params --max-files 20 --expand-calendar --suspend-csv path/to/suspend_d.csv --limit-csv path/to/stk_limit.csv
python -m zkquant_v2.cli nested-walk-forward --max-files 20 --outer-train-days 160 --outer-test-days 20 --max-trials 4 --output-dir reports/nested_smoke
pytest -q tests
```

当前模型只是第一版 meta-ranker，不是最终策略。它的作用是验证重新训练、walk-forward 和动态交易强度控制的工程闭环。

已参数化内容：

- 标签成本：`--cost-bps`、`--slippage-bps`
- 风险标签：`--bad-return-threshold`、`--bad-loss-penalty`
- 成交失败惩罚：`--fill-fail-penalty`
- 特征窗口：`--momentum-windows`、`--volatility-windows`、`--liquidity-windows`
- 模型参数：`--max-iter`、`--learning-rate`、`--max-leaf-nodes`、`--min-samples-leaf`
- walk-forward：`--train-days`、`--test-days`、`--gap-days`
- dynamic gate：`--gate-top3-threshold`、`--gate-top2-threshold`、`--gate-top1-threshold`、`--gate-min-top1-score`
- 模型族：`--model-type sklearn/multitask/lightgbm`、`--model-types sklearn,multitask,lightgbm`
- 多目标效用权重：`--expected-return-weight`、`--hit-weight`、`--bad-weight`、`--fill-weight`；搜索版用对应的 `--*-weights`
- 排序模型分数无收益单位时，用 `--gate-min-top1-score none` 或 `--dynamic-min-top1-scores none,0.0` 避免绝对分数阈值误导

第二份白皮书 P0 已落地的部分：

- `feature_ready_ts <= decision_ts` 的 as-of 审计骨架
- 禁止 `pro_bar/qfq/hfq` 动态复权来源进入 v2 训练
- 使用本地 `daily + factor` 生成稳定调整价
- `tradable_open/tradable_close/is_suspended/limit_lock_*` 可交易标记
- `y_fillable/y_fill_fail` 标签
- 交易费率版本表骨架
- 交易日历扩面：`--expand-calendar`
- 外部制度表接入：`--suspend-csv`、`--limit-csv`
- 集合竞价表接入：`--auction-open-csv`、`--auction-close-csv`
- 集合竞价 fill-rate 估算模块，并生成 `auction_open_fill_rate` / `auction_close_fill_rate`
- `fill_rate / unfilled_rate` 已进入标签效用：`y_fill_rate`、`y_unfilled_rate`、`y_fill_fail`、`y_utility`
- 嵌套 walk-forward：外层测试窗口冻结，内层只在训练窗口内搜索参数
- 嵌套验证落盘：`summary.json`、`outer_windows.csv`、`scored.csv`、`fixed_selected.csv`、`dynamic_selected.csv`
- 参数搜索落盘：`parameter_search.csv`
- 实验 manifest：`run_manifest.json`，记录命令、配置、指标、artifact 和训练表指纹
- 监控报告：`monitoring_report.json`，覆盖数据/标签/特征/分数/选择/gate/窗口稳定性/校准/告警
- 根因报告：`root_cause_report.json`，把异常归属到数据、标签、特征、模型分数、概率校准、gate、执行或窗口稳定性，并给出证据、反证测试和下一步 probe
- Tushare 本地表 schema：`daily/adj_factor/stk_limit/suspend_d/stk_auction_o/stk_auction_c`
- 可选 LambdaMART / LightGBM Ranker：按 `signal_date` 分组，把连续收益目标转成截面 relevance bucket，默认不开启
- 可选多目标模型：同时估计 `expected_return / p_hit / p_bad / p_fill`，`p_*` 项相对训练窗口均值做增量，再合成可解释交易效用分数，默认不开启
- 概率校准评估：`brier_score`、`calibration_table`、`expected_calibration_error`，用于检查 `p_hit/p_bad/p_fill` 是否能解释为真实概率
- 纸面组合计划器：只做 dry-run，把候选股转成现金约束、100 股一手、等权目标的模拟订单，不接真实券商

尚未完成：

- TuShare 在线拉取 `stk_limit/suspend_d/stk_auction_o/c`
- 将 Tushare 在线同步结果写入上述 schema 对应的本地 CSV/Parquet 缓存
- 扩展更完整的实验注册表：数据版本、特征版本、成本版本、参数网格版本
- 将纸面组合计划接入 Web 预览，但真实交易仍必须单独确认和隔离
- 将 `monitoring_report.json` 和 `root_cause_report.json` 接入 Web 面板，按 P0/P1/P2 告警和根因链定位坏结果来自哪个环节
