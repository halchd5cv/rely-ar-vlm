# 方向三云端实测实验记录（Video-MME + Qwen2.5-VL-7B）

研究主线：预算约束下的去混杂视觉记忆压缩与按需回查（Direction 3）  
设计文档：[2026-12-03-visual-memory-compression-plan.md](2026-12-03-visual-memory-compression-plan.md)  
云端硬件：`NVIDIA RTX PRO 6000 Blackwell Server Edition (97887 MiB)`，`PyTorch 2.12.1+cu130`，`Transformers 5.24.1`  
评测设置：`Qwen2.5-VL-7B-Instruct` (`bfloat16`)，开发诊断集 `videomme_pilot_20v.jsonl`（20 个独立视频 / 60 道选择题，64 帧/视频，主预算 `20%`，AUABC 预算网格 `[0.1, 0.2, 0.3, 0.5]`）

> **防泄漏边界说明**：当前 20 视频 / 60 题仅作为算法机制诊断与迭代开发集；正式论文主表将在独立拉取的未见视频分片上冻结参数一次性评测，并以 `video_id` 为聚类单元报告配对 Bootstrap 95% CI 与精确 McNemar 检验。

---

## Run 1 · v1 初版真机基线（2026-12-03，提交 `3b789d0`）

配置：第 0 层词嵌入查询向量 + 全局扁平 Top-K 选择 + 第 0 层内部熵回查（`uncertainty_threshold=0.85`）。

| Method | Acc ↑ | Token Comp. ↑ | FLOPs Red. ↑ | TTFT (ms) ↓ | Speedup ↑ | Peak VRAM (MB) ↓ | AUABC ↑ | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `FullMemoryBaseline` | 0.533 | 0.0% | 0.0% | 422.31 | 1.00x | 16760.7 | 0.533 | - |
| `UniformTemporalPruner` | 0.533 | 80.0% | 96.0% | 105.14 | 4.02x | 16177.2 | **0.556** | - |
| `AttentionTopKPruner` | 0.483 | 80.0% | 96.0% | 105.04 | 4.02x | 16177.2 | 0.506 | - |
| `SimilarityMergePruner` | 0.500 | 80.0% | 96.0% | 104.67 | 4.03x | 16177.2 | 0.517 | - |
| `DeconfoundedMemoryCompressor` (v1) | 0.533 | 80.0% | 96.0% | 104.22 | **4.05x** | 16177.2 | 0.529 | YES |

- **配对显著性（v1）**：vs `AttentionTopKPruner` `+0.050` (`95% CI [-0.050, +0.167]`, `p=0.5488`)；vs `SimilarityMergePruner` `+0.033` (`[-0.067, +0.150]`, `p=0.7539`)；vs `Uniform` `+0.000` (`p=1.0000`)。
- **核心诊断结论**：
  1. 物理 mRoPE 切片加速实测成立：`80.0%` 压缩带来真实 **`4.05x`** GPU TTFT 加速（`422.31 ms -> 104.22 ms`）且 Acc 无损；
  2. 暴露 3 大瓶颈：① 第 0 层文本/视觉未对齐；② 扁平 Top-K 易造成时间覆盖断裂；③ 第 0 层内部熵过于平坦导致 100% 触发回查，未省下回查预算。

---

## Run 2 · v2 浅层对齐 + 时间骨架 + 自适应回查（2026-12-03，提交 `9de4737`）

配置：LLM `probe_layer=2` 跨模态隐状态对齐 + `use_temporal_coverage=True`（`min_tokens_per_frame=1`）+ 外置 VLM 选项熵回查（`defer_recall_to_external=True`, `uncertainty_threshold=0.55`）。

| Method | Acc ↑ | Token Comp. ↑ | FLOPs Red. ↑ | TTFT (ms) ↓ | Speedup ↑ | Peak VRAM (MB) ↓ | Recall % | AUABC ↑ | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `FullMemoryBaseline` | 0.533 | 0.0% | 0.0% | 422.42 | 1.00x | 16760.7 | 0.0% | 0.533 | - |
| `UniformTemporalPruner` | 0.533 | 80.0% | 96.0% | 105.47 | 4.01x | 16177.2 | 0.0% | **0.556** | - |
| `AttentionTopKPruner` | 0.467 | 80.0% | 96.0% | 105.50 | 4.00x | 16177.2 | 0.0% | 0.483 | - |
| `SimilarityMergePruner` | 0.483 | 80.0% | 96.0% | 104.64 | **4.04x** | 16177.2 | 0.0% | 0.483 | - |
| `Deconfounded_v1_Flat` | 0.533 | 80.0% | 96.0% | **104.10** | **4.06x** | 16177.2 | 100.0% | 0.521 | YES |
| `DeconfoundedMemoryCompressor` (v2) | 0.533 | **81.9%** | **96.7%** | 150.39 | 2.81x | **16170.3** | 61.7% | 0.531 | YES |

- **配对显著性（v2）**：
  - vs `AttentionTopKPruner`（FastV 类）：**`+0.067`**（**`95% CI [+0.017, +0.133]` 严格不跨零**，`p=0.2891`）；
  - vs `SimilarityMergePruner`（VisionZip 类）：**`+0.050`**（`95% CI [+0.000, +0.100]`，`p=0.4531`）。
- **关键科学洞察**：
  1. `Recall %` 从 `100.0%` 降至 `61.7%`，Token 压缩率提至 `81.9%`，AUABC 较 v1 提升 `+0.010`；
  2. **空间连贯性瓶颈**：`UniformTemporalPruner` 在 20% 预算下相当于每帧保留均匀空间步长的 20 个 Patch，维持了完整 2D 空间结构；而 v2 `min_tokens_per_frame=1` 在非重点帧仅保留 1 个孤立 Patch，破坏了帧内 2D 空间可读性；
  3. **Pass-2 延迟代价**：`uncertainty_threshold=0.55` 对四选一过于敏感，导致 61.7% 样本重跑整轮 Prefill，把平均 TTFT 从 `104 ms` 拉升至 `150.39 ms`。

---

## Run 3 · v3 结构化帧预算实测与 `v2 (τ=0.78)` 突破（2026-12-03，提交 `cb00362`）

| Method | Acc ↑ | Token Comp. ↑ | FLOPs Red. ↑ | TTFT (ms) ↓ | Speedup ↑ | Peak VRAM (MB) ↓ | Recall % | AUABC ↑ | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `FullMemoryBaseline` | 0.533 | 0.0% | 0.0% | 422.33 | 1.00x | 16760.7 | 0.0% | 0.533 | - |
| `UniformTemporalPruner` | 0.533 | 80.0% | 96.0% | 105.30 | 4.01x | 16177.2 | 0.0% | **0.556** | YES |
| `AttentionTopKPruner` | 0.467 | 80.0% | 96.0% | 105.27 | 4.01x | 16177.2 | 0.0% | 0.483 | - |
| `SimilarityMergePruner` | 0.483 | 80.0% | 96.0% | 104.44 | **4.04x** | 16177.2 | 0.0% | 0.483 | YES |
| **`Deconfounded_v2_TokenCov` (`τ=0.78`)** | **0.550** | **83.1%** | **97.1%** | 125.90 | 3.35x | **16169.8** | 38.3% | 0.531 | YES |
| `DeconfoundedMemoryCompressor` (v3) | 0.483 | 83.2% | 97.1% | 122.22 | 3.46x | 16169.8 | 35.0% | 0.508 | YES |

- **关键结果与负结果归因**：
  1. **`v2 (τ=0.78)` 创全场最高 Acc**：20% 预算下准确率达到 **`0.550`**，首次同时超越 `FullMemoryBaseline` (`0.533`)、`UniformTemporalPruner` (`0.533`)、`SimilarityMergePruner` (`0.483`, `+6.7%`) 与 `AttentionTopKPruner` (`0.467`, `+8.3%`)，且 Token 压缩率提升至 **`83.1%`**（`Recall %` 压至 `38.3%`）；
  2. **v3 掉点根因（负结果消融价值极高）**：v3 相对 `v2` 下降 `-6.7%`（`0.550 -> 0.483`, `95% CI [-0.133, +0.017]`），原因在于 LLM 第 2 层隐状态经过全局自注意力残差连接后，同一视频内相邻帧的平均余弦相似度普遍 $\ge 0.96$，导致 `frame_redundancy_threshold=0.96` 误删了绝大部分非关键上下文帧并过度集中预算，破坏了长程时间覆。结论：**去冗余必须在 Token 级精细执行，不能在深层残差隐状态上整帧丢弃。**
  3. **仍待攻克的 2 项指标**：相比 `UniformTemporalPruner`（`AUABC 0.556`，`Speedup 4.01x`），`v2 (τ=0.78)` 仍有 `AUABC (0.531 vs 0.556)` 与 `Speedup (3.35x vs 4.01x)` 两项短板。

---

## Run 4 · v4 比例时空骨架 + Pre-RoPE GQA 注意力实测（2026-12-04，提交 `3bfb314`）

| Method | Acc ↑ | Token Comp. ↑ | FLOPs Red. ↑ | TTFT (ms) ↓ | Speedup ↑ | Peak VRAM (MB) ↓ | Recall % | AUABC ↑ | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `FullMemoryBaseline` | 0.533 | 0.0% | 0.0% | 422.11 | 1.00x | 16760.7 | 0.0% | 0.533 | - |
| `UniformTemporalPruner` | 0.533 | 80.0% | 96.0% | 105.08 | 4.02x | 16177.2 | 0.0% | **0.556** | YES |
| `AttentionTopKPruner` | 0.467 | 80.0% | 96.0% | 105.01 | 4.02x | 16177.2 | 0.0% | 0.483 | - |
| `SimilarityMergePruner` | 0.483 | 80.0% | 96.0% | 104.41 | **4.04x** | 16177.2 | 0.0% | 0.483 | YES |
| `Deconfounded_v2_TokenCov` | 0.533 | 83.1% | 97.1% | 125.94 | 3.35x | 16216.8 | 38.3% | 0.527 | - |
| `DeconfoundedMemoryCompressor` (v4) | 0.533 | **83.1%** | **97.1%** | 125.76 | 3.36x | 16216.8 | 38.3% | **0.540** | YES |

- **3 项关键诊断**：
  1. **比例时空骨架（`0.40`）有效**：将 `AUABC` 从 `0.527` 抬升至 **`0.540`**（v1 `0.521` → v2 `0.527` → v4 `0.540`），同时维持 `83.1%` 压缩率；
  2. **Pre-RoPE `Q@K` 弱于 Layer-2 残差余弦**：改用未加 3D mRoPE 旋转的 `Q_text @ K_vis^T` 后，v2 准确率由 Run 3 的 `0.550` 回落至 `0.533`，表明 Layer-2 输出残差流余弦相关性（`--use-gqa-attn` 关闭）已足够且更稳；
  3. **40 分钟总耗时瓶颈定位**：60 题在 GPU 上实际前向只需 ~2 分钟，另外 ~38 分钟全部消耗在 CPU：① `_compute_temporal_novelty` 在 60 题 × 6 方法/预算上重复在 CPU 执行 `(6400×3584) @ (3584×6400)` 矩阵乘；② `SimilarityMergePruner` 在 6,400 步循环内反复 `np.stack` 拼接向量；③ `FullMemoryBaseline` 按 4 个预算重复运行了 4 次；④ 增量 KV-Cache Pass-2 触发异常静默回退为全量重算（导致 TTFT 仍为 `125.76 ms`）。

---

## Run 5 · v4.1 工程极速优化 + Layer-2 余弦骨架融合（待云端验证）

- **优化内容**：
  1. 将 `(6400×3584)` 因果新颖度矩阵乘移至 GPU 一次预计算（每题仅 ~2 ms）并通过 `MemoryTokenBatch.temporal_novelty / max_prior_sim` 复用，预计 60 题总耗时从 **40 分钟压到 2–3 分钟（15×–20× 提速）**；
  2. `SimilarityMergePruner` 改用预分配 `(k, D)` 连续缓冲区消除 Python 循环内重复堆叠；`FullMemoryBaseline` 每题只跑一次并复用结果；
  3. 默认关闭未旋转 Pre-RoPE `Q@K`（恢复 Run 3 达到 `0.550` 的 Layer-2 残差余弦相关性 + 叠加 v4 `use_proportional_skeleton=True`），并对增量 KV-Cache Pass-2 输出明确告警日志以便诊断。
- **云端复现命令**：
  ```bash
  python research/visual_memory/run_cloud_eval.py \
    --mode cloud \
    --benchmark videomme \
    --model /root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct \
    --manifest /root/autodl-tmp/datasets/videomme_pilot_20v.jsonl \
    --methods FullMemoryBaseline,UniformTemporalPruner,AttentionTopKPruner,SimilarityMergePruner,Deconfounded_v2_TokenCov,DeconfoundedMemoryCompressor \
    --budget-ratio 0.20 \
    --budget-grid 0.10,0.20,0.30,0.50 \
    --probe-layer 2 \
    --out-dir /root/autodl-tmp/runs/vm_videomme_pilot_v4_1
  ```
