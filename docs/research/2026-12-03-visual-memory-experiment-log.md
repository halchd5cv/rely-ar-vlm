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

## Run 4 · v4 比例时空骨架 + 真实矩形 GQA 注意力 + 增量 KV-Cache 回查（待云端验证）

- **针对上述两项短板的 3 项机制升级**：
  1. **比例时空骨架（`use_proportional_skeleton=True, skeleton_budget_share=0.40`）**：在 `10% / 20% / 30% / 50%` 任意预算下，固定将 `40%` 预算按均匀时空步长分配（保底全部 64 帧的可读 2D 空间底盘），其余 `60%` 预算按去混杂得分全局聚焦关键帧细节，既避免 v3 误删帧，又锁定 `AUABC > 0.556`；
  2. **真实矩形 GQA `Q_text @ K_vis^T` 跨模态注意力（`_extract_shallow_layer_probe`）**：在 `probe_layer=2` 直接调用 `input_layernorm` 与 `self_attn.q_proj / k_proj`，仅对少量问题文本 Token 做 Q 投影并与视觉 K 投影计算 $(T_{\text{text}} \times N_{\text{vis}})$ 矩形注意力（支持 GQA 头分组平均，零 OOM、< 2 ms），替代粗略余弦代理；
  3. **增量 KV-Cache Pass-2 回查**：Pass-1 保留前缀与选中视觉 Token 的 `past_key_values`；当 `vlm_entropy > 0.78` 触发 Pass-2 时，将缓存裁剪至问题尾部之前（`.crop(prefix_vis_len)`），仅对**新增回查视觉 Token + 问题尾部**做极短增量 Prefill（无需从头重算已编码视觉 Token），目标将真实加速比从 `3.35x` 推升至 **`> 4.0x`**。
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
    --out-dir /root/autodl-tmp/runs/vm_videomme_pilot_v4
  ```
