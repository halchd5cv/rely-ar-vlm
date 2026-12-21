# C45｜通用提示部分扣减与跨片段关联保持

在 C44 的同一开发集上选择 α，沿用原始 medoids。TDE 仅为实验代号。提示分数之差没有识别因果效应。C44 各自命中组的样本组成不同，详见[同题复核](../c44-deconf/README.md)。本轮复用 C43 已有的通用提示前向。

## 方法与离线回放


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

## 五、C45 复核结果与限制

128 题，37 视频。571 条回答中继承 446 条，新增 125 条有预填判定，22 条与预填不同，3 条未决。不能据此宣称所有条目都经过独立人工复核。历史判分仅在题目、参考答案和回答一致且已判标签无冲突时继承。

| 方法 | 正确 / 已判 | 双段增强题数 | 相对同 α matched 胜负 |
|---|---:|---:|---:|
| tde50_ours | 40/126 | 35 | 2/2 |
| tde65_ours | 41/126 | 38 | 3/3 |
| tde65_single | 45/126 | 29 | — |

development_pass 为 False。上表是 RTX 6000D 实跑结果，前文两个 38 为 C44 计划的离线回放。选择 tde65_single 作为开发基线，未验证泛化。C43 与 C45 同名参照 c43_ours 的掩码和回答完全相同，37/122 到 41/127 来自 5 条补判（4 对 1 错）。
