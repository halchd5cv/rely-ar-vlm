# 独立 Context 证据归档与复算

`runs/` 保存原始压缩包中五组模型的 `predictions.jsonl`、`run.json`、`metrics.json`，逐字节复制，未修改历史预测。`archive-provenance.json` 记录原包及每份文件 SHA-256；原始 run 中的云端路径是历史溯源信息，不是复算依赖。

```bash
python research/results/rely-ctx-indep-audit/recompute.py
```

只需 Python、NumPy 和现有评测模块依赖；不需要 GPU、原图、模型或 `.pytest_cache`。脚本逐项核对 191 个 ID、SHA-256、标签与域。输出路径可用 `--output` 指定；结果内部仅记录文件名和哈希，便于跨目录字节比较。

## 来源分组更正

`source-groups.csv` 固定覆盖 191 个 ID 与图像哈希。基于当前清单署名，合并两个明确别名：

- `Gage Skidmore from Peoria, AZ, United States of America` → `Gage Skidmore`。
- `Official White House Photo by Pete Souza` → `Pete Souza`。

其余保持归一化作者与 Commons 来源/馆藏号的连通分组，不推断未知作者，也不把机构名一律归于某位摄影师。每行保留原始署名、规范署名和分组依据；这不是对所有摄影师身份和拍摄系列的完整人工盲审。冻结组 ID 采用组内最小样本 ID，避免遍历顺序改变编号。

旧 174 组结果保留在 `normalized-174-recompute.json`；当前 172 组、10,000 次 Bootstrap 结果在 `corrected-recompute.json`：

| 比较 | ΔMacro-F1 | 来源组 95% CI |
|---|---:|---|
| patch-local − native | +0.1445 | [+0.0834, +0.2061] |
| patch-local − global | +0.1329 | [+0.0697, +0.1985] |
| joint − patch-local | −0.0420 | [−0.0868, +0.0017] |

主表点估计未变，前两项区间仍排除零，最后一项仍跨零。分组修正与稳定编号会改变有限次重采样序列；不能把区间端点变化全部归因于某一位摄影师。当前小样本、仅含已知类及未穷尽相关性等限制继续保留。

归档 JSON/JSONL、冻结来源映射及 Context 清单由 `.gitattributes` 禁用换行转换，以保存实际文件字节和哈希。最终清单的行内容未改动；版本控制保存当前已核验字节，避免 Windows/Linux 检出改变复算溯源哈希。
