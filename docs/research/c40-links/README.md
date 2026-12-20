# C40 人工复标与双片段人物关联筛查

延续 C39，基于 [c40_pairs.json](../../../research/visual_memory/c40_pairs.json) 中的成对人物关联题，先通过离线盲标工具 [c40_review.py](../../../scripts/c40_review.py) 完成人工双段必要性复标，再在云端 RTX 6000D 上执行严格控制筛查与压缩对比（提交 `55a286209038efee942d20be70158ee702277ed1`）。

## 协议与结果摘要

- **筛查逻辑**（[c40.py](../../../research/visual_memory/c40.py)）：仅保留人工复标确认与标准答案一致的组，要求 `both` 严格答对（`gap > 0`），且 `text`、`only_a`、`only_b`、`neither`、`without_a`、`without_b` 六项对照均严格答错（`gap < 0`）。
- **归档产物**：[c40_links_a7968c929ba3.tar.gz](../../../research/results/baselines_2026/c40_links_a7968c929ba3.tar.gz)（15 文件，状态 `pilot`）。
- **复核结果**：人工复标排除了 `p05`、`p06` 两组；经七项控制筛查后，最终仅剩 **1 题**（`p08_left`）通过准入，样本量不足以支撑方法比较，因此后续转向 C41 的大规模 LongVidSearch 2-Hop 自动筛查。

## 离线复算

解包归档后，在仓库根目录执行：

```bash
python -B -m research.visual_memory.c40 <解包目录> --audit
```
