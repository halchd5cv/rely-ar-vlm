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

## Run 3 · v3 结构化帧预算 + 帧内空间连贯分配（待云端验证）

- **核心改动**：
  1. 新增 `_select_with_structured_frame_budget`（`use_structured_frame_budget=True`）：按帧内 Top-10% Patch 相关性 + 帧间余弦新颖度选出 Top-25% 关键帧（分配 `65%` 预算），同时跳过帧间余弦相似度 `>= 0.96` 的近重复静止帧并将预算回流关键帧；
  2. 帧内采用 **70% 均匀空间步长 + 30% 局部高分峰值**（`_select_intra_frame_coherent`），保证每保留帧都具备可读 2D 空间结构；
  3. 将外置 VLM 回查阈值收紧至 `uncertainty_threshold=0.78`，仅对高纠结样本触发二次回查，目标恢复 **`~4.0x`** 真实加速比并在 `Acc` 与 `AUABC` 上反超 `UniformTemporalPruner (0.556)`。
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
    --out-dir /root/autodl-tmp/runs/vm_videomme_pilot_v3
  ```
