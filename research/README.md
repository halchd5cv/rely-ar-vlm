# research/

论文实验代码。与线上服务共用 `product_vision.py`，但不改变线上行为。

## 评测流程

1. **冻结清单**：`data/manifests/*.csv`（`id,path,label,domain,source`）。`label=other` 表示应拒识的不支持商品。清单一旦用于出结果就不再修改，新数据另建新版本。
2. **原始预测落盘**：`eval/run_baseline.py <manifest>` 把每张图的决策、各品类余弦相似度、延迟写入 `results/<run>/predictions.jsonl`，并在 `run.json` 记录清单、模型权重的 SHA-256 和 Git 提交。已有结果目录不会被覆盖。
3. **独立复算指标**：`eval/report.py results/<run>` 只读 `predictions.jsonl`，生成 `metrics.json` 和 `report.md`，不需要模型。

指标定义和公式见 `eval/metrics.py` 的文档字符串，单元测试见 `tests/test_metrics.py`。

```powershell
.venv\Scripts\python.exe -m pytest tests/test_metrics.py
.venv\Scripts\python.exe research\eval\run_baseline.py research\data\manifests\online-smoke-v0.csv
.venv\Scripts\python.exe research\eval\report.py research\results\online-smoke-v0-clip-b32-zeroshot
```

## 当前结果

| run | n | 说明 |
|---|---|---|
| `online-smoke-v0-clip-b32-zeroshot` | 10 | 流程冒烟测试，样本过少，不能作为论文证据 |
