# zk-quant

自建 A 股日频短线 TopK 量化研究系统。

本仓库当前只纳入干净的 `zkquant_v2` 系统骨架，不上传旧 GAT 工程、真实数据、报告产物、模型权重、白皮书、token、密钥或券商配置。

## 当前能力

- 原始 CSV 行情标准化
- 主板和可交易过滤
- next-session open-to-open 标签
- 成本、滑点、可成交性、涨跌停、停牌约束骨架
- walk-forward 训练
- 参数搜索
- nested walk-forward
- sklearn / multitask / optional LightGBM 排序模型
- fixed TopK 和 dynamic TopK / NO_TRADE 回测
- dry-run 纸面组合计划
- `monitoring_report.json` 监控报告
- `root_cause_report.json` 根因追溯报告

## 安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

可选 LightGBM：

```powershell
pip install -r requirements-optional.txt
```

## 验证

```powershell
python -m compileall zkquant_v2 tests
pytest -q tests
```

## 常用命令

```powershell
python -m zkquant_v2.cli show-tushare-specs
python -m zkquant_v2.cli smoke-backtest --max-files 20 --topk 3
python -m zkquant_v2.cli train-walk-forward --max-files 20 --topk 3 --train-days 80 --test-days 20 --max-iter 30 --target y_utility --output-dir reports/train_smoke
python -m zkquant_v2.cli search-params --max-files 20 --max-trials 6 --targets y_net,y_utility --topks 1,3 --model-types sklearn,multitask --output-dir reports/search_smoke
python -m zkquant_v2.cli nested-walk-forward --max-files 20 --outer-train-days 160 --outer-test-days 20 --max-trials 4 --output-dir reports/nested_smoke
```

## 安全边界

- 默认不调用 Tushare 在线 API。
- 默认不调用 LLM、WorldMonitor 或券商接口。
- 默认不执行真实交易。
- 真实数据、密钥、模型权重和本地报告都通过 `.gitignore` 排除。

## GitHub 同步

初次配置好 GitHub 登录后：

```powershell
.\scripts\sync_github.ps1 "your commit message"
```

脚本会先运行编译和测试，再提交并推送当前分支。
