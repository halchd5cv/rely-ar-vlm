# C45｜TDE 部分反事实去混杂（`α ∈ {0.50, 0.65}`）与跨片段关联保持

本实验直接承接 C44 正式人工盲审结论（[c44-deconf](../c44-deconf/README.md)）：在零额外 VLM 前向开销下，去掉打乱候选池的 `cap8`，将盲先验全量扣减（`α = 1.0`）改为 **TDE 风格部分反事实减法**，在保留 `both=0` 先验兜底的同时获取 `both=1` 去混杂提纯收益。

## 一、来自 C44 人工盲审的直接动机

- **因果提纯收益已证实**：C44 盲审中，`cap8 + deconf (α = 1.0)` 将双段窗口命中题（`both=1`）的条件人工准确率从 `query_single` 的 `30.77%`、`c43_ours` 的 `39.39%` 提升至 **`55.88%`**（`+16.5 pp` vs `c43_ours`）。
- **过度去混杂损伤兜底**：但在未命中双段窗口（`both=0`）的 ~90 题上，`α = 1.0 + cap8` 使准确率从 `c43_ours` 的 `33.33% (31/93)` 跌至 `25.27% (23/91)`（`-8.1 pp`），且 32 格与 `c43_ours` 的平均 Jaccard 仅 `0.3348`。
- **关键假设**：保留原 `c39_links.medoids`（去掉 `cap8`）并使用部分反事实减法，可同时保住 C43 的 `both=0` 兜底（高 Jaccard 重合）与去混杂的 `both=1` 提纯与 `ours > matched` 分离度。

## 二、核心方法与离线回放（零额外前向）

保持总预算 `3500`、核心 `2220` STC token、每格 `40` token、原 `c39_links.medoids` 及 `Qwen2.5-VL-7B` 协议不变，仅调整显著性打分：

$$\Delta s_\alpha(t) = s(t \mid q) - \alpha \cdot s(t \mid \text{blind}), \quad \alpha \in \{0.50, 0.65\}$$

### C44 保存计划离线回放（128 题，原 `c39_links.medoids`）

| `α` | `single` | `pair` | `ours`（丢失） | `matched` | 与 `c43_ours` 正确题平均 Jaccard |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.00` (C43) | 28 | 33 | 34 (0) | 30 | `1.000` |
| `0.30` | 32 | 33 | 37 (3) | 31 | `0.869` |
| **`0.50`** | **32** | **36** | **38 (3)** | **32** | **`0.789`** |
| **`0.65`** | **28** | **37** | **38 (1)** | **31** | **`0.708`** |
| `0.80` | 30 | 37 | 33 (4) | 29 | `0.607` |
| `1.00` | 31 | 40 | 34 (3) | 34 | `0.490` |

> 在 `α = 0.50` 和 `α = 0.65` 下，`ours` 均达到离线双段命中峰值 **`38/128`**，且相对同量级 `matched` 分别拉开 **`+6`** 与 **`+7`** 题差距，同时保持 `0.71–0.79` 的 C43 正确题重叠度。

## 三、实验臂（11 个）与多源盲审继承

- **参照臂（4 个）**：`full`、`stc`、`query_single`、`c43_ours`。
- **主候选 `α = 0.50`（4 个）**：`tde50_single`、`tde50_pair`、`tde50_ours`、`tde50_matched`。
- **备选 `α = 0.65`（3 个）**：`tde65_single`、`tde65_ours`、`tde65_matched`。
- **主门禁（`development_pass`）**：`tde50_ours` 相对 `tde50_single` 丢失 `< 6` 题，且相对所有非 `full` 基线（排除另一候选 `tde65_ours`）的最坏未决下界点估计与 95% CI 下界均严格 `> 0`；同时在 `secondary_comparisons` 中输出 `tde65_ours` 的完整 bootstrap 区间。
- **多源人工盲审继承**：`--prefill` 支持一次传入 C43 + C44 两份 `blind_review_done.json`，仅需新审新增回答。

## 四、运行与复核命令

```bash
# AutoDL 云端运行
bash scripts/run_c45_autodl.sh

# 本地离线校验
python -B -m research.visual_memory.c45 <解包目录> --audit

# 继承 C43 + C44 人工盲审标签（只审新增回答）
python -B -m research.visual_memory.c45 <解包目录> --prefill \
  .rely-data/c43-analysis/c43_blind_review_done.json \
  .rely-data/c44-analysis/c44_blind_review_done.json

# 生成最终人工盲审报告
python -B -m research.visual_memory.c45 <解包目录> --review <终审JSON路径>
```
