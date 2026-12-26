# 方向三云端实测实验记录（Video-MME + Qwen2.5-VL-7B）

[2026-12-14 · Cycle 2 修复版复验清单](#cycle2-fixed-rerun) · [纠错记录 115–122](../../纠错记录.md#cycle2-retrieval-audit)

研究主线：预算约束下的去混杂视觉记忆压缩与按需回查（Direction 3）  
设计文档：[2026-12-03-visual-memory-compression-plan.md](2026-12-03-visual-memory-compression-plan.md)  
云端硬件：`NVIDIA RTX PRO 6000 Blackwell Server Edition (97887 MiB)`，`PyTorch 2.12.1+cu130`，`Transformers 5.24.1`  
评测设置：`Qwen2.5-VL-7B-Instruct` (`bfloat16`)，开发诊断集 `videomme_pilot_20v.jsonl`（20 个独立视频 / 60 道选择题，64 帧/视频，主预算 `20%`，AUABC 预算网格 `[0.1, 0.2, 0.3, 0.5]`）

> **字段版本。** Run 1–6 历史 TTFT 列取解码前向分段，FLOPs Red. 取视觉 token 数的平方代理。Run 7 旧的内部补选标志会混入外部第二遍；请按逐题回查路径统计。Run 9 起两项触发分列。Run 9B 的总计由读图与处理、视觉编码相关操作及 Post-ViT 三段相加，同视频缓存命中和请求入口至答案返回的墙钟均待实测。历史题干专用运行的命令、权重 revision 和逐题文件对应关系仍待补证。

> **防泄漏边界说明**：当前 20 视频 / 60 题仅作为算法机制诊断与迭代开发集；正式论文主表将在独立拉取的未见视频分片上冻结参数一次性评测，并以 `video_id` 为聚类单元报告配对 Bootstrap 95% CI 与精确 McNemar 检验。

---

## Run 1 · v1 初版真机基线（2026-12-03，提交 `3b789d0`）

配置：第 0 层词嵌入查询向量 + 全局扁平 Top-K 选择 + 第 0 层内部熵回查（`uncertainty_threshold=0.85`）。

| Method | Acc ↑ | Token Comp. ↑ | FLOPs Red. ↑ | TTFT (ms) ↓ | Speedup ↑ | Peak allocated (MiB) ↓ | AUABC ↑ | Pareto |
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

| Method | Acc ↑ | Token Comp. ↑ | FLOPs Red. ↑ | TTFT (ms) ↓ | Speedup ↑ | Peak allocated (MiB) ↓ | Recall % | AUABC ↑ | Pareto |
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
  1. `Recall %` 从 `100.0%` 降至 `61.7%`，Token 压缩率提至 `81.9%`，AUABC 较同轮浅层 `Deconfounded_v1_Flat`（`0.521`）提升 `+0.010`（跨轮对比 Run 1 原版 `0.529` 为 `+0.002`）；
  2. **空间连贯性瓶颈**：`UniformTemporalPruner` 在 20% 预算下相当于每帧保留均匀空间步长的 20 个 Patch，维持了完整 2D 空间结构；而 v2 `min_tokens_per_frame=1` 在非重点帧仅保留 1 个孤立 Patch，破坏了帧内 2D 空间可读性；
  3. **Pass-2 延迟代价**：`uncertainty_threshold=0.55` 对四选一过于敏感，导致 61.7% 样本重跑整轮 Prefill，把平均 TTFT 从 `104 ms` 拉升至 `150.39 ms`。

---

## Run 3 · v3 结构化帧预算实测与 `v2 (τ=0.78)` 突破（2026-12-03，提交 `cb00362`）

| Method | Acc ↑ | Token Comp. ↑ | FLOPs Red. ↑ | TTFT (ms) ↓ | Speedup ↑ | Peak allocated (MiB) ↓ | Recall % | AUABC ↑ | Pareto |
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

| Method | Acc ↑ | Token Comp. ↑ | FLOPs Red. ↑ | TTFT (ms) ↓ | Speedup ↑ | Peak allocated (MiB) ↓ | Recall % | AUABC ↑ | Pareto |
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
  3. **40 分钟整批耗时的候选瓶颈**：60 题在 GPU 上实际前向只需 ~2 分钟，其余时间的 CPU/GPU 占比待 profiler 确认，可能因素包括：① `_compute_temporal_novelty` 在 60 题 × 6 方法/预算上重复在 CPU 执行 `(6400×3584) @ (3584×6400)` 矩阵乘；② `SimilarityMergePruner` 在 6,400 步循环内反复 `np.stack` 拼接向量；③ `FullMemoryBaseline` 按 4 个预算重复运行了 4 次；④ 增量 KV-Cache Pass-2 触发异常静默回退为全量重算（导致 TTFT 仍为 `125.76 ms`）。

---

## Run 5 · v4.1 GPU 预计算提速实测与 `DynamicCache.crop` 根因定位（2026-12-04，提交 `08b1c30`）

- **总耗时**：从 ~40 分钟骤降至 **`5m12.959s`**（提速约 8 倍，且每 60 题 GPU/CPU 链路顺畅跑完）。

| Method | Acc ↑ | Token Comp. ↑ | FLOPs Red. ↑ | TTFT (ms) ↓ | Speedup ↑ | Peak allocated (MiB) ↓ | Recall % | AUABC ↑ | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `FullMemoryBaseline` | 0.533 | 0.0% | 0.0% | 421.29 | 1.00x | 16760.7 | 0.0% | 0.533 | - |
| `UniformTemporalPruner` | 0.533 | 80.0% | 96.0% | 104.27 | 4.04x | 16177.2 | 0.0% | **0.556** | YES |
| `AttentionTopKPruner` | 0.467 | 80.0% | 96.0% | 104.25 | 4.04x | 16177.2 | 0.0% | 0.483 | - |
| `SimilarityMergePruner` | 0.483 | 80.0% | 96.0% | 103.64 | **4.07x** | 16177.2 | 0.0% | 0.483 | YES |
| **`Deconfounded_v2_TokenCov` (`τ=0.78`)** | **0.550** | **83.1%** | **97.1%** | 126.46 | 3.33x | 16216.1 | 38.3% | 0.531 | YES |
| `DeconfoundedMemoryCompressor` (v4.1) | 0.500 | **83.4%** | **97.2%** | 118.22 | 3.56x | 16216.1 | 31.7% | 0.527 | YES |

- **两项决定性结论**：
  1. **方法选型拍板**：在 Layer-2 余弦空间下，`Deconfounded_v2_TokenCov`（每帧保底 1 个高分 Token + 剩余全局聚焦）再次稳定取得全场最高 **`0.550`**（`33/60`）点估计准确率与 **`83.1%`** 压缩率，点估计高于 40% 均匀骨架（v4.1 `0.500`）与全部压缩基线（McNemar 精确检验 `p >= 0.25`），正式晋升为默认主方法 `DeconfoundedMemoryCompressor`；
  2. **捕获增量 KV-Cache 精确报错**：日志明确打印 `ValueError: Calling crop with a positive value (429) is not supported. Please use a negative integer...`，证实 Transformers 5.24.1 `DynamicCache.crop()` 需传入负整数 `-tail_len` 裁剪尾部，此前均因正数参数回退为全量重算。

---

## Run 6 · 真正增量 KV-Cache 回查（`crop(-tail_len)`）开发集点估计领先

| Method | Acc ↑ | Token Comp. ↑ | FLOPs Red. ↑ | TTFT (ms) ↓ | Speedup ↑ | Peak allocated (MiB) ↓ | Recall % | AUABC ↑ | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `FullMemoryBaseline` | 0.533 | 0.0% | 0.0% | 421.84 | 1.00x | 16760.7 | 0.0% | 0.533 | - |
| `UniformTemporalPruner` | 0.533 | 80.0% | 96.0% | 104.36 | 4.04x | 16177.2 | 0.0% | **0.556** | - |
| `AttentionTopKPruner` | 0.467 | 80.0% | 96.0% | 104.16 | 4.05x | 16177.2 | 0.0% | 0.483 | - |
| `SimilarityMergePruner` | 0.483 | 80.0% | 96.0% | 104.00 | 4.06x | 16177.2 | 0.0% | 0.483 | - |
| **`DeconfoundedMemoryCompressor`** | **0.567** | **83.1%** | **97.1%** | **99.86** | **4.22x** | **16135.8** | 38.3% | 0.529 | **YES** |

- **配对显著性（Run 6，20 视频聚类 Bootstrap）**：
  - vs `AttentionTopKPruner`（FastV 类）：**`+0.100`**（`95% CI [+0.033, +0.167]`，逐题 McNemar `7 胜 1 负`, `p=0.0703`）；
  - vs `SimilarityMergePruner`（VisionZip 类）：**`+0.083`**（`95% CI [+0.017, +0.150]`，逐题 McNemar `6 胜 1 负`, `p=0.1250`）；
  - vs `FullMemoryBaseline` / `UniformTemporalPruner`：**`+0.033`**（`95% CI [-0.033, +0.100]` / `[-0.033, +0.117]`）。
- **关键里程碑**：增量 `past_kv.crop(-tail_len)` 零告警生效后，`DeconfoundedMemoryCompressor` 在开发集 20% 预算点取得最高点估计准确率（`0.567`, `34/60`）与最短已计时解码器前向耗时（`99.86 ms`, `4.22x`），同时保持 `83.1%` 视觉 Token 删减率（注：端到端总耗时须计入浅层探测与选择开销，且 AUABC `0.529` 低于 `UniformTemporalPruner` 的 `0.556`）。

---

## Run 1–6 云端原始产物本地复核记录（2026-12-04）

已从云端取回 `videomme_pilot_20v.jsonl` 与 Run 1–6 全部逐题 `predictions*.jsonl` 归档至 `research/results/visual_memory_pilot_archive/`，本地逐条复核结论如下：
1. **开发集构成**：`60` 题分布于 `20` 个独立视频（严格每视频 `3` 题，无重复 `question_id`）；时长分布 `medium=27 / short=21 / long=12`；领域分布 `Knowledge=24 / Artistic Performance=12 / Sports Competition=9 / Life Record=9 / Film & Television=3 / Multilingual=3`。
2. **Run 5 vs Run 6 差异定位**：在 `budget_ratio=0.2` 下，两轮仅 `3` 道触发回查的题答案发生变化，其中唯一影响正确率的题为 `251-1`（视频 `1sTQOxXFO44`, `short`, 标答 `B`）：Run 5（回退原序重算）预测 `C`（错），Run 6（末尾追加增量缓存）预测 `B`（对），直接解释了 `33/60 -> 34/60` 的净增 1 题；另两题 `389-3`（`B->C`）与 `434-1`（`D->B`）均仍为错误。
3. **代码修正方向**：已按 [纠错记录.md](../../纠错记录.md) 将主方法默认回查改为**严格因果公共前缀复用**（`exact_prefix_reuse`，并保留 `Deconfounded_AppendRecall` 作独立近似变体对照），升级浅层探测为 **Layer-2 层内直接剪枝**（`--in-flight-prune`，含 `--no-in-flight-prune` 回退），并补齐端到端总延迟、含文本总 KV 节省率及 `Ablation_Fixed15` / `Ablation_RandomRecall` 对照。

---

## Run 7 · 正式冻结未见测试集协议（主表 + 四项消融）

1. **零重叠防泄漏隔离**：通过 `prepare_videomme.py --exclude-manifest /root/autodl-tmp/datasets/videomme_pilot_20v.jsonl` 严格排除开发集这 20 个视频，从 `videos_chunked_02~05.zip` 构建全新未见测试集（`--duration all` 与 `--duration long` 分别输出全量基准表与 `short/medium/long` 分层表）。
2. **完全冻结超参**：不作任何二次调参，直接跑全量 5 个主对比方法 + 4 项组件消融（`Ablation_wo_QueryRel`、`Ablation_wo_Redundancy`、`Ablation_wo_ActionPrior`、`Ablation_wo_UncRecall`）。

---

## Run 7 · 96 独立未见视频 / 288 题正式冻结测试（主对比与名义预算消融，2026-12-04）

- **数据集与审计**：`videomme_unseen_all.jsonl`（`manifest_sha256=4e7af268a988`），`96` 个独立未见视频 / `288` 题（`long=96 / medium=93 / short=99`，对账 `96 入集 + 20 个 pilot + 784 个其余视频 = 900` 官方总视频；分片候选逐视频纳排原因待补，最终清单题键无重复）；
- **评测配置**：`Qwen2.5-VL-7B-Instruct` (`bfloat16`)，`probe_layer=2`，`in_flight_prune=True`，启用零拷贝 GPU 分数预计算，主预算 `20%`，AUABC 预算网格 `[0.1, 0.2, 0.3, 0.5]`。

### 7A. 主对比表（6 方法 × 4 档预算，视觉编码后分段计时）

| Method | Acc ↑ | Vis. Del. ↑ | Seq. length reduction ↑ | Dec. (ms) ↓ | Post-ViT (ms) ↓ | Post-ViT Spd ↑ | Peak allocated (MiB) ↓ | Recall % | AUABC ↑ | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `FullMemoryBaseline` | 0.611 | 0.0% | 0.0% | 425.33 | 425.53 | 1.00x | 17069.0 | 0.0% | - | YES |
| `UniformTemporalPruner` | 0.538 | 80.0% | 75.5% | 104.58 | 104.87 | 4.06x | 16283.3 | 0.0% | 0.552 | YES |
| `AttentionTopKPruner` | 0.458 | 80.0% | 75.5% | 93.19 | 149.04 | 2.86x | 16737.0 | 0.0% | 0.485 | - |
| `SimilarityMergePruner` | 0.472 | 80.0% | 75.5% | 104.12 | 277.27 | 1.53x | 16737.0 | 0.0% | 0.493 | - |
| `DeconfoundedMemoryCompressor` | 0.531 | 83.3% | 78.6% | 108.09 | 165.07 | 2.58x | 16737.0 | 33.3% | 0.540 | - |
| `Deconfounded_AppendRecall` | 0.535 | 83.3% | 78.6% | 87.98 | 144.91 | 2.94x | 16737.0 | 33.3% | 0.544 | YES |

- **96 独立视频簇配对检验（vs `DeconfoundedMemoryCompressor`）**：
  - vs `FullMemoryBaseline`：`-0.080`（`95% CI [-0.125, -0.038]`, `Perm p=0.0008`, `McNemar p=0.0006`）
  - vs `UniformTemporalPruner`：`-0.007`（`95% CI [-0.052, +0.042]`, `Perm p=0.8888`, `McNemar p=0.8854`）
  - vs `AttentionTopKPruner`：**`+0.073`**（**`95% CI [+0.035, +0.115]`, `Perm p=0.0009`, `McNemar p=0.0011`**）
  - vs `SimilarityMergePruner`：**`+0.059`**（**`95% CI [+0.017, +0.104]`, `Perm p=0.0158`, `McNemar p=0.0076`**）
  - vs `Deconfounded_AppendRecall`：`-0.003`（`95% CI [-0.017, +0.010]`, `Perm p=1.0000`, `McNemar p=1.0000`）
- **主对比分时长准确率**：
  - `FullMemoryBaseline`: `long 0.542 / medium 0.591 / short 0.697`
  - `UniformTemporalPruner`: `long 0.490 / medium 0.538 / short 0.586`
  - `AttentionTopKPruner`: `long 0.448 / medium 0.419 / short 0.505`
  - `SimilarityMergePruner`: `long 0.438 / medium 0.473 / short 0.505`
  - `DeconfoundedMemoryCompressor`: `long 0.479 / medium 0.505 / short 0.606`
  - `Deconfounded_AppendRecall`: `long 0.479 / medium 0.505 / short 0.616`

### 7B. 组件与名义预算消融（20% 主预算，288 题）

| Method | Acc ↑ | Vis. Del. ↑ | Seq. length reduction ↑ | Dec. (ms) ↓ | Post-ViT (ms) ↓ | Post-ViT Spd ↑ | Recall % | long | medium | short |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullMemoryBaseline` | 0.611 | 0.0% | 0.0% | 425.32 | 425.51 | 1.00x | 0.0% | 0.542 | 0.591 | 0.697 |
| `DeconfoundedMemoryCompressor` | 0.531 | 83.3% | 78.6% | 108.26 | 166.23 | 2.56x | 33.3% | **0.479** | 0.505 | 0.606 |
| `Deconfounded_AppendRecall` | 0.535 | 83.3% | 78.6% | 88.26 | 146.12 | 2.91x | 33.3% | **0.479** | 0.505 | 0.616 |
| `Ablation_wo_QueryRel` | **0.542** | 83.4% | 78.7% | 107.54 | 165.35 | 2.57x | 32.6% | 0.458 | **0.570** | 0.596 |
| `Ablation_wo_Redundancy` | 0.493 | 83.1% | 78.4% | 112.46 | 170.33 | 2.50x | 37.5% | 0.417 | 0.505 | 0.556 |
| `Ablation_wo_ActionPrior` | 0.528 | 83.3% | 78.6% | 108.97 | 166.81 | 2.55x | 34.0% | 0.458 | 0.495 | 0.626 |
| `Ablation_wo_UncRecall` | 0.531 | 80.0% | 75.5% | 93.30 | 150.77 | 2.82x | 0.0% | 0.448 | 0.505 | **0.636** |
| `Ablation_Fixed15` | 0.524 | 85.0% | 80.2% | 77.46 | 134.89 | 3.15x | 0.0% | 0.448 | 0.516 | 0.606 |
| `Ablation_RandomRecall` | 0.531 | 82.9% | 78.3% | 116.29 | 174.20 | 2.44x | 41.3% | 0.458 | 0.505 | 0.626 |

### 7C. Run 7 核心发现与反直觉机制诊断

1. **与项目内两种剪枝实现的配对比较**：`DeconfoundedMemoryCompressor` 相对 `AttentionTopKPruner`（`+7.3` 个百分点, `Perm p=0.0009`）和 `SimilarityMergePruner`（`+5.9` 个百分点, `Perm p=0.0158`，Post-ViT 分段耗时快 `1.68x`：`277.27 / 165.07`，`AppendRecall` 为 `1.91x`）的配对准确率差为正。数值对应此次实现和预算。
2. **移除去冗余组件后的变化**：移除 `RedundancySuppression`（`Ablation_wo_Redundancy`）导致全集下降 `3.8` 个百分点（`0.531 -> 0.493`），长视频更是下降 **`6.2` 个百分点**（`0.479 -> 0.417`），静态背景是否挤占证据预算仍需控制实验。
3. **`AppendRecall` 近似有效且加速**：与严格因果前缀复用仅差 1/288 题（`0.535 vs 0.531`，预测字母共 `8` 题不同，McNemar `p=1.0000`），Post-ViT 耗时降至 `144.91 ms`（`2.94x`）。
4. **探索性发现——疑似选项污染（待控变量验证）**：`Ablation_wo_QueryRel` 在 Run 7B 达到 **`0.542`**（在 `medium` 视频上为 `0.570 vs 0.505`）。一种可能原因在于 `text_tail` 池化把固定指令模板与 **4 个候选选项（含 3 个错误干扰项）** 混在一起求均值，可能污染了视觉查询相关性；该归因仍需在固定裁剪层和显著性锚点后单变量验证。
5. **回查门控的长短时分化（探索性）**：在长视频（`n=96`）上，不确定性门控（`0.479`）高于无回查 `wo_UncRecall`（`0.448`）、`Fixed15`（`0.448`）与未配平触发率的 `RandomRecall`（`0.458`, 实际触发 `41.3%`）；但在短视频（`n=99`）上首轮预留 25% 预算得分更低（`0.606 vs 0.636`）。
6. **后续路线 1 迭代方向**：基于发现 4，在 ViT 端新增**零浅层探测（Zero-Probe）问题无关去冗余压缩**（省去 ~57 ms LLM 探测），并新增 `--question-only-query`（仅池化纯题干、剔除选项与模板）用于探索选项污染假设。

---

## Run 8 · 同批 96 视频上的零探测 ViT 去冗余探索（288 题，2026-12-04）

> **方法范围与确认边界**：本轮利用了 Run 7 消融反馈（`Ablation_wo_QueryRel`），属于**在既有 96 视频测试集上的后续探索**，仍需在完全未参与 Run 7/8 决策的新视频上冻结复测确认。下文计时为**视觉编码后分段计时（Post-ViT：`probe_ms + select_ms + decoder_ms`，不含读帧、图文处理与 ViT 视觉编码）**。

- **开发集验证与选型**（`videomme_pilot_20v.jsonl`，60 题）：`Deconfounded_ZeroProbe_SinglePass` 在无任何 LLM 浅层探测与问题文本的条件下取得 `0.550`（`33/60`），高于 `FullMemoryBaseline`（`0.533`）与 `UniformTemporalPruner`（`0.533`），Post-ViT 耗时 `117.67 ms`（`3.59x`）；而 `--question-only-query` 在开发集上与原版持平（`0.533 / 0.567`）。
- **同清单对照评测**（同一份 `videomme_unseen_all.jsonl`，`manifest_sha256=4e7af268a988`，`96` 视频 / `288` 题，`[0.1, 0.2, 0.3, 0.5]` 四档预算；原始预测归档 `research/results/visual_memory_pilot_archive/predictions-vm_run7_unseen_main.jsonl` & `predictions-vm_run8_unseen_zeroprobe.jsonl`）：

### 8A. Run 7 + Run 8 同清单全景主表（`20%` 主预算 + 四档预算准确率）

| Method | 10% | 20% (主) | 30% | 50% | AUABC ↑ | Vis. Del. | Seq. length reduction | Post-ViT (ms) ↓ | Post-ViT Spd ↑ | Peak allocated (MiB) | `long` (96) | `medium` (93) | `short` (99) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullMemoryBaseline` | 0.611 | 0.611 | 0.611 | 0.611 | - | 0.0% | 0.0% | 425.43 | 1.00x | 17032.8 | 0.542 | 0.591 | 0.697 |
| `AttentionTopKPruner` | 0.413 | 0.458 | 0.486 | 0.545 | 0.485 | 80.0% | 75.5% | 149.04 | 2.86x | 16737.0 | 0.448 | 0.419 | 0.505 |
| `SimilarityMergePruner` | 0.420 | 0.472 | 0.493 | 0.549 | 0.493 | 80.0% | 75.5% | 277.27 | 1.53x | 16737.0 | 0.438 | 0.473 | 0.505 |
| `UniformTemporalPruner` | 0.507 | 0.538 | 0.549 | 0.594 | 0.552 | 80.0% | 75.5% | **104.70** | **4.06x** | **16246.6** | **0.490** | 0.538 | 0.586 |
| `DeconfoundedMemoryCompressor` (L2) | **0.517** | 0.531 | 0.538 | 0.562 | 0.540 | **83.3%** | **78.6%** | 165.07 | 2.58x | 16737.0 | 0.479 | 0.505 | 0.606 |
| `Deconfounded_AppendRecall` (L2) | 0.510 | 0.535 | 0.552 | 0.559 | 0.544 | **83.3%** | **78.6%** | 144.91 | 2.94x | 16737.0 | 0.479 | 0.505 | 0.616 |
| **`Deconfounded_ZeroProbe_SinglePass`** | 0.510 | **0.552** | **0.580** | **0.608** | **0.571** | 80.0% | 75.5% | 115.15 | 3.69x | 16470.0 | 0.438 | **0.581** | **0.636** |

*(注：Run 8 中 `FullMemoryBaseline` `Post-ViT=425.43 ms` / `UniformTemporalPruner` `Post-ViT=104.70 ms` 与 Run 7 误差 `< 0.2 ms`，准确率逐题完全一致。)*

### 8B. `Deconfounded_ZeroProbe_SinglePass` 96 独立视频簇配对检验（`20%` 主预算，10,000 次置换抽样 + 精确双侧 McNemar）

| Comparison | Mean ΔAcc | 95% Bootstrap CI | Perm. p-value | McNemar (`n10/n01`, p) |
|---|---:|---|---:|---:|
| vs `FullMemoryBaseline` | `-0.059` | `[-0.101, -0.017]` | `0.0096` | `9 / 26`, `p=0.0060` |
| vs `UniformTemporalPruner` | `+0.014` | `[-0.031, +0.062]` | `0.6579` | `23 / 19`, `p=0.6440` |
| vs `AttentionTopKPruner` | **`+0.094`** | **`[+0.045, +0.142]`** | **`0.0004`** | **`39 / 12`, `p=0.0002`** |
| vs `SimilarityMergePruner` | **`+0.080`** | **`[+0.031, +0.128]`** | **`0.0040`** | **`36 / 13`, `p=0.0014`** |
| vs `DeconfoundedMemoryCompressor` | `+0.021` | `[-0.021, +0.062]` | `0.4409` | `22 / 16`, `p=0.4177` |
| vs `Deconfounded_AppendRecall` | `+0.017` | `[-0.028, +0.059]` | `0.5402` | `22 / 17`, `p=0.5224` |

- **可复现重算命令**（已使用含观测 `+1` 校正的 10,000 次簇级置换检验重建上表）：
  ```bash
  python research/visual_memory/compare_runs.py \
    --primary "research/results/visual_memory_pilot_archive/predictions-vm_run8_unseen_zeroprobe.jsonl:Deconfounded_ZeroProbe_SinglePass" \
    --baselines "research/results/visual_memory_pilot_archive/predictions-vm_run8_unseen_zeroprobe.jsonl:FullMemoryBaseline,research/results/visual_memory_pilot_archive/predictions-vm_run8_unseen_zeroprobe.jsonl:UniformTemporalPruner,research/results/visual_memory_pilot_archive/predictions-vm_run7_unseen_main.jsonl:AttentionTopKPruner,research/results/visual_memory_pilot_archive/predictions-vm_run7_unseen_main.jsonl:SimilarityMergePruner,research/results/visual_memory_pilot_archive/predictions-vm_run7_unseen_main.jsonl:DeconfoundedMemoryCompressor,research/results/visual_memory_pilot_archive/predictions-vm_run7_unseen_main.jsonl:Deconfounded_AppendRecall" \
    --budget-ratio 0.2
  ```

### 8C. 阶段总结与待验证假设

1. **相对 `UniformTemporalPruner` 的点估计观察与置信边界**：`Deconfounded_ZeroProbe_SinglePass` 在 `10% / 20% / 30% / 50%` 四个预算点的点估计（`147 / 159 / 167 / 175`）均高于 `UniformTemporalPruner`（`146 / 155 / 158 / 171`），`AUABC` 为 `0.571` vs `0.552`（差 `+0.0191`, `95% CI [-0.0048, +0.0425]`, 尚跨零）；在 `50%` 预算答对 `175/288`（全量为 `176/288`，两者分别独对 `8` 题与 `9` 题，仅作答对数对照）。
2. **可在完整视频编码后、问题到达前预计算**：无需等待问题文本或执行 LLM 浅层前向，Post-ViT 分段耗时为 **`115.15 ms`（`3.69x`）**，低于 `AttentionTopK`（`149.04 ms`）与 `SimilarityMerge`（`277.27 ms`），且在 `20%` 预算相对两者分别领先 **`+9.4` 个百分点（`p=0.0004`）** 与 **`+8.0` 个百分点（`p=0.0040`）**。注：当前显著性分数仍使用全片视觉均值与全片排名，真正逐帧有界在线更新留待后续验证。
3. **按时长分组的探索性结果。** ZeroProbe 在 short、medium 的准确率分别为 0.636、0.581。long 组有 32 个视频、96 道题。下表用相同题键配对，按视频抽样（seed=42，2,000 次 Bootstrap，10,000 次符号翻转，加一校正）。时长路由仍待新视频验证。

| long 组对照 | ZeroProbe / 对照答对数（每组 96 题） | 差值与 95% 区间（百分点） | 置换 p |
| --- | --- | --- | --- |
| 严格 L2 | 42 / 46 | −4.17 [−11.46, +3.13] | 0.4225 |
| 追加回查 | 42 / 46 | −4.17 [−11.46, +3.13] | 0.4231 |
| Uniform | 42 / 47 | −5.21 [−12.50, +2.08] | 0.2770 |

---

## Run 9 · 四选项分数一致性、分段耗时与 KV 张量大小（2026-12-04）

在 Qwen2.5-VL-7B-Instruct（bfloat16，torch 2.12.1+cu130，transformers 5.24.1，SDPA）上比较末位置 A–D 分数，并在开发集记录分段计时和缓存。

### 9A. 末位置 A–D 分数对照（`verify_gpu_parity.py`，5 个短视频的前 15 题，强制触发多 Token 后缀回查）

| Comparison | Samples | Max \|ΔLogit\| ↓ | Mean \|ΔLogit\| ↓ | Answer Match ↑ | Within `atol=0.05` | 验收结论 |
|---|---:|---:|---:|---:|---:|---|
| `native_vs_custom_full` | 15 | **`0.000000`** | **`0.000000`** | **`100.0%`** | **`100.0%`** | 15/15 题的末位置四项分数逐项相同 |
| `l0_prefix_vs_recompute` | 15 | `0.250000` | `0.104167` | **`100.0%`** | `6.7%` | 15/15 同答案；仅 1/15 满足容差，误差来源待定位 |
| `l2_inflight_prefix_vs_recompute` | 15 | `0.250000` | **`0.077083`** | **`100.0%`** | `20.0%` | 15/15 同答案；仅 3/15 满足容差 |
| `l2_append_vs_recompute` | 15 | `0.625000` | `0.168750` | `93.3%` | `0.0%` | 末尾追加近似存在可量化 logits 漂移（1/15 翻转），按独立近似变体报告 |

### 9B. 分段耗时、KV 张量字节与触发计数（`vm_pilot_v9_fullcost`，20 视频 / 60 题，`budget=0.2`）

- **前置固定开销**（均值）：读取已抽取的图像 + Processor `io_prep_ms = 75.1 ms`，ViT 视觉编码 `vision_encode_ms = 391.3 ms`（分段合计 `466.4 ms`，同视频多问缓存命中耗时待测）。
- **单题分段计时表**（归档 `research/results/visual_memory_pilot_archive/RESULTS-vm_pilot_v9_fullcost.md` / `summary-vm_pilot_v9_fullcost.json` / `predictions-vm_pilot_v9_fullcost.jsonl`）：

| Method | Acc | 实测 KV (MiB) | 有缓存层数 | Post-ViT (ms / P50 / P95) | Post-ViT Spd | 各段合计 (ms / P50 / P95) | 合计加速比 | 分段 allocated 峰值 (MiB) | `int / ext` 触发 |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|
| `FullMemoryBaseline` | 0.533 | `220.75` | 28 | `428.15` (`429.17` / `445.75`) | `1.00x` | `894.55` (`882.79` / `1014.90`) | `1.00x` | `16788.6` | `0 / 0` |
| `UniformTemporalPruner` | 0.533 | `54.15` | 28 | `103.44` (`102.80` / `110.85`) | `4.14x` | `569.84` (`556.24` / `687.58`) | `1.57x` | `16725.0` | `0 / 0` |
| `Deconfounded_ZeroProbe_SinglePass` | **0.550** | `54.15` | 28 | `112.02` (`111.65` / `119.17`) | `3.82x` | `578.43` (`565.26` / `696.53`) | `1.55x` | `16725.0` | `0 / 0` |
| `DeconfoundedMemoryCompressor` (L2) | 0.533 | **`42.28`** | **25** | `165.85` (`130.80` / `230.18`) | `2.58x` | `632.26` (`588.17` / `816.82`) | `1.41x` | `16725.0` | **`0 / 21`** |
| `Deconfounded_AppendRecall` (L2) | **0.567** | **`42.28`** | **25** | `143.75` (`131.66` / `166.21`) | `2.98x` | `610.16` (`586.43` / `747.89`) | `1.47x` | `16725.0` | **`0 / 21`** |

*(注：`L2` 方法仅在深层 `3..27` 共 25 层建立 KV 缓存；`#03` 触发计数修复后，60 题严格输出 `internal_recall_triggered = 0`、`external_pass2_triggered = 21`，无重复计数。)*

### 9C. 本地完整归档索引（`research/results/visual_memory_pilot_archive/`）

| 归档文件 | 对应实验 / 清单 | 条数 & 核验结论 |
|---|---|---|
| `videomme_pilot_20v.jsonl` | 20 视频开发集清单 | 60 题 / 20 视频（每视频 3 题） |
| `videomme_unseen_all.jsonl` | 96 未见视频独立测试集清单（`sha256=4e7af268a988`） | 288 题 / 96 视频（与 pilot 交集为 0） |
| `predictions-vm_pilot_run1_v1.jsonl` ~ `run6_inc_kv.jsonl` | Run 1–6 开发集逐题记录 | 1,200~1,440 行/轮，正误与汇总表全对齐 |
| `predictions-vm_pilot_v7_inflight.jsonl` / `v7_zerocopy.jsonl` | Layer-2 剪枝与零拷贝提速验证 | 各 1,440 行，最终答案差异 0/1,440，首轮四项分数有差异 1/1,440（SimilarityMerge，30%，496-1，四项均增加 0.125） |
| `predictions-vm_pilot_v8_zeroprobe.jsonl` | 零探测开发集 4 档预算验证 | 1,200 行，`ZeroProbe_SinglePass` 20% 达 33/60 |
| `predictions-vm_run7_unseen_main.jsonl` | Run 7A 独立未见集 6 方法 × 4 预算主对比 | 6,912 行，表 7A/8A 全对齐 |
| `predictions-vm_run7_unseen_ablation.jsonl` | Run 7B 9 方法 20% 名义预算消融，主方法和随机组回查 96/119 次 | 2,592 行，表 7B 全对齐 |
| `predictions-vm_run8_unseen_zeroprobe.jsonl` | Run 8 同清单零探测 3 方法 × 4 预算对照 | 3,456 行，表 8A/8B 全对齐 |
| `PARITY-vm_pilot_v9.md` / `parity_summary-vm_pilot_v9.json` / `parity_details-vm_pilot_v9.jsonl` | Run 9A 实机 GPU Logits 数值等价验证 | 5 个短视频，15 题 × 4 对照，原生与自建 Full 的末位置四项分数最大差 `0.000000` |
| `RESULTS-vm_pilot_v9_fullcost.md` / `summary-vm_pilot_v9_fullcost.json` / `predictions-vm_pilot_v9_fullcost.jsonl` | Run 9B 分段耗时与 KV 张量大小 | 300 行（5 方法 × 60 题），全字段闭合 |
| `path0_gate_audit/GATE_AUDIT.md` / `gate_audit.json` | 路径 0 Run 7A/7B 门控熵分箱与等触发数随机对照审计 | 288 题，严格 L2 净收益 `+2` 与 `Ablation_wo_UncRecall` / `RandomRecall` 同为 `153/288` |
| `PARITY-vm_pilot_path0_bf16_stratified.md` / `fp32.md` / `eager.md` (+ JSON) | 路径 0 `#04` 分层抽样、FP32 与 Eager 数值等价定位 | FP32+SDPA 6/6 全通过（`1.5e-5` / `1.9e-5`）；Eager 暴露 `l2_inflight` 缺显式因果掩码 |
| `WALLCLOCK-vm_pilot_path0.md` / `wallclock_summary-vm_pilot_path0.json` | 路径 0 `#05/#06` 连续冷请求与同视频缓存命中墙钟 | 60 题，`ZeroProbe` 缓存命中 `122.07 ms`（`3.52x`），冷请求 `570.82 ms`（`1.54x`） |
| `VISUAL_DEP-vm_pilot_path0.md` / `visual_dep_summary-vm_pilot_path0.json` | 路径 0 `#27` 视觉与时序依赖对照 | 60 题，`normal 32/60` vs `text_only 25/60` vs `mismatched 25/60` vs `shuffled 34/60` |
| `PROBE1-vm_unseen_long32_128f.md` / `probe1_summary-vm_unseen_long32_128f.json` / `probe1_predictions-vm_unseen_long32_128f.jsonl` | 探针 1 v1（128 帧长视频，CPU 流式含首帧霸占） | 576 行，96 题，25% 档 `StreamingZeroProbe 45/96`（`1092 ms`），落后 `FastV 50/96` |
| `PROBE1-vm_unseen_long32_128f_gpu_v2.md` / `probe1_summary-vm_unseen_long32_128f_gpu_v2.json` / `probe1_predictions-vm_unseen_long32_128f_gpu_v2.jsonl` | 探针 1 v2（GPU 流式 + 反首帧霸占 + 衰减 + 锚点保底） | 576 行，96 题，25% 档 **`StreamingZeroProbe 51/96`（`358.5 ms`）**，同期 Uniform、FastV 分别答对 46、50 题，配对差区间均跨零 |
| `PROBE2-vm_unseen_long32_128f.md` / `probe2_summary-vm_unseen_long32_128f.json` / `probe2_predictions-vm_unseen_long32_128f.jsonl` | 探针 2 帧数阶梯（16/32/48/64/128f）自适应重抽 | 480 行，96 题，32f–128f 全饱和在 `49/96`；自适应重抽全面不敌单遍 32f（`450.2 ms`） |
| `PROBE2_RES-vm_unseen_long32_32f_280_560.md` / `probe2_res_summary-vm_unseen_long32_32f_280_560.json` / `probe2_res_predictions-vm_unseen_long32_32f_280_560.jsonl` | 探针 2 分辨率阶梯（32f，`280/392/560px`）升采样 | 288 行，96 题，`280px`（`51/96`）≥ `392px`（`51/96`）> `560px`（`49/96`），本轮升采样未提高总体准确率 |
| `PROBE1-vm_unseen_long32_128f_v3.md` / `probe1_summary-vm_unseen_long32_128f_v3.json` / `probe1_predictions-vm_unseen_long32_128f_v3.jsonl` | Run 12 探针 1 v3（纯 GPU 淘汰 + 同入口 Full + 3 项单变量消融及 1 项旧配置对照） | 1,440 行，96 题，`25%` 档 `StreamingZeroProbe 50/96 (325.87 ms)`，同入口 `Full 49/96 (867.90 ms)`，全对齐无误 |
| `PROBE1_ONLINE-vm_unseen_long32_128f_v3.md` / `probe1_online_summary-vm_unseen_long32_128f_v3.json` / `probe1_online_predictions-vm_unseen_long32_128f_v3.jsonl` | Run 12 在线分块流式（`chunk_frames=8`, `cap950/1900`） | 192 行，96 题，`cap950=44/96`、`cap1900=48/96`，峰值显存 `16503/16683 MiB` |
| `videomme_unseen_long32_128f.jsonl` / `videomme_unseen_long32_32f_560px.jsonl` | Run 11/12 长视频 32 视频输入清单（`#45`/`#42` 补档） | 各 96 行，核清两组 `32f 280px` 的采样网格与缩放路径差异 |
| `SCALING_ONLINE-3v_{64,128,256,512}f.md` / `scaling_online_summary-3v_*.json` / `scaling_online_predictions-3v_*.jsonl` / `scaling_full_summary.json` | Run 13 帧数标度曲线（3 长视频 / 9 题，`64f->512f`） | `512f` 时 `Full` 解码 `4529.6 ms` / 峰值 `23208 MiB`，`Online cap1900` 解码 `317.8 ms` / 峰值 `17751 MiB` |
| `SCALING_ONLINE-32v_{64,128,256,512}f.md` / `scaling_online_summary-32v_*.json` / `scaling_online_predictions-32v_*.jsonl` | Run 14 全量 32 长视频真·逐块在线标度曲线（`64f->512f`） | 96 题全量：`64f->512f` `Online cap1900` 峰值显存仅 `+172.9 MiB`（`16339->16512 MiB`）vs `Full +6414.6 MiB`，热请求 `238–384 ms`，`256f` 达 `52/96` |

---

## Run 10 · 路径 0 前置诊断实测（2026-12-04，零新视频消耗）

为彻底排查 [纠错记录.md](../../纠错记录.md) 中的 `#04 / #05 / #06 / #20 / #22 / #27`，在**不消耗任何新留出视频**的前提下完成了 CPU 审计与 5 组 GPU 实测。

### 10A. Run 7 门控校准与等触发数随机审计（`run_path0_diagnostics.py --tasks gate_audit`，96 视频 / 288 题）

- **熵分箱统计**：

| Pass-1 选项熵区间 | 题数 | 触发数 | Pass-1 准确率 | Pass-1 错误率 | Pass-2 准确率 | `W->R` / `R->W` | 净变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[0.00, 0.50)` | 118 | 0 | 0.805 | **19.5%** | 0.805 | 0 / 0 | +0 |
| `[0.50, 0.78)` | 74 | 0 | 0.432 | **56.8%** | 0.432 | 0 / 0 | +0 |
| `[0.78, 0.90)` | 50 | 50 | 0.340 | **66.0%** | 0.340 | 2 / 2 | +0 |
| `[0.90, 1.00]` | 46 | 46 | 0.152 | **84.8%** | 0.196 | 3 / 1 | +2 |

- **关键结论**：Pass-1 熵单调区分错误率（`19.5% -> 84.8%`），但同批 64 帧下 `15% -> 20%` 回查仅从 `151/288` 增至 `153/288`（净救回 `+2` 题），与单遍 20% `Ablation_wo_UncRecall`（`153/288`）及 `Ablation_RandomRecall`（119 次触发，`153/288`）持平；匹配触发次数 `K=96`（20 种子）的代理模拟（未触发题用 20% 单遍代替强制回查），均值为 `0.5250 ± 0.0039`（门控仅高 `+0.62` 个百分点）。

### 10B. `#04` 严格 KV 复用误差定位（`verify_gpu_parity.py --stratified`）

| 组别 | 精度与注意力后端 | 样本数 | `native_vs_custom` | `l0_prefix` | `l2_inflight_prefix` | `l2_append` (近似) | 结论 |
|---|---|---:|---:|---:|---:|---:|---|
| 分层 `bf16` | `bfloat16` + `sdpa` | 15 (`5/5/5`) | `0.000000` (100%) | `0.250000` (100% 同答) | `0.125000` (100% 同答) | `0.500000` (100% 同答) | 15 题均同答；L0、L2 分别仅 2、6 题通过 0.05 |
| 分层 `fp32` | `float32` + `sdpa` | 6 (`2/2/2`) | `0.000044` (100%) | **`0.000015`** (**6/6 通过** `atol=1e-3`) | **`0.000019`** (**6/6 通过** `atol=1e-3`) | `0.712997` (83.3% 同答) | 本组达到容差；误差是否只由舍入引起仍待同题对照 |
| 分层 `eager` | `bfloat16` + `eager` | 6 (`2/2/2`) | `0.000000` (100%) | `0.750000` (100% 同答) | **`3.625000`** (50.0% 同答) | `3.500000` (66.7% 同答) | 暴露层内逐层循环在非 SDPA 下缺显式 4D 因果掩码 |

### 10C. `#05 / #06` 真实连续请求墙钟与同视频缓存命中（`wallclock`，20 视频 / 60 题，`budget=0.20`）

| Method | Acc | 冷请求 Q1 (均值 / P50 / P95 ms) | 冷请求加速比 | 缓存命中 Q2/Q3 (均值 / P50 / P95 ms) | 缓存命中加速比 | 整次请求峰值显存 (MiB) |
|---|---:|---|---:|---|---:|---:|
| `FullMemoryBaseline` | 0.533 | 879.86 / 877.44 / 927.18 | 1.00x | 430.22 / 431.29 / 449.29 | 1.00x | 17094.9 |
| `UniformTemporalPruner` | 0.533 | 553.34 / 556.22 / 566.31 | 1.59x | 112.71 / 111.90 / 121.09 | 3.82x | 17097.6 |
| `Deconfounded_ZeroProbe_SinglePass` | **0.550** | 570.82 / 558.64 / 694.83 | 1.54x | **122.07** / 121.51 / 130.19 | **3.52x** | 17097.6 |
| `DeconfoundedMemoryCompressor` (L2) | 0.533 | 619.34 / 584.92 / 679.87 | 1.42x | 167.74 / 140.44 / 234.93 | 2.56x | 17094.4 |

### 10D. `#27` 视觉与时序依赖对照（`visual_dep`，20 视频 / 60 题）

| Condition | Correct / Total | Acc | Flip vs normal | Mean ΔAcc vs normal | 95% CI | Perm p |
|---|---:|---:|---:|---:|---|---:|
| `normal` | 32 / 60 | 0.533 | 0.0% | - | - | - |
| `text_only` | 25 / 60 | 0.417 | 38.3% | -0.117 | [-0.250, +0.017] | 0.1462 |
| `mismatched_video` | 25 / 60 | 0.417 | 50.0% | -0.117 | [-0.217, -0.017] | 0.0929 |
| `shuffled_frames` | 34 / 60 | 0.567 | 13.3% | +0.033 | [-0.033, +0.100] | 0.6295 |

> 说明：纯文本、错配各少答对 7/60 题，视频级置换 p 分别为 0.1462、0.0929。乱序后多答对 2 题，同时有 13.3% 改选；顺序不敏感仍需独立检验。

---

## Run 11 · 探针 1（128 帧流式 `A+`）与探针 2（升采样 `C+`）决策实验（2026-12-04）

均在 `videomme_unseen_all.jsonl` 中已有的 **32 个长视频 / 96 道题**上完成（通过 `prepare_videomme.py --include-manifest` 严格白名单复抽，零新视频占用）。

### 11A. 探针 1：128 帧严格因果流式有界缓冲 `StreamingZeroProbe` vs `Uniform` vs `FastV`

- **v1 → v2 核心修复**（提交 `2856dfd`）：移除第 0 帧 `motion=0.5` 虚假高分、首个 token `novelty` 改为 `0.5` 中性先验、加入帧内下三角重复抑制、旧分衰减 `decay=0.98`、每帧 Top-1 锚点保底，并将逐帧选择器迁至 GPU 原生张量计算（`_select_streaming_zero_probe_torch`）。

| Budget | Method | v1 (CPU 含首帧霸占) Acc / ms | v2 (GPU 修复后) Acc / ms | v2 Kept Vis. Tokens | v2 KV (MiB) |
|---:|---|---:|---:|---:|---:|
| `12.5%` | `UniformTemporalPruner` | 40 / 96 (`0.417`) / `138.48` | 40 / 96 (`0.417`) / `138.25` | 950.0 | 71.98 |
| `12.5%` | `StreamingZeroProbe` | 43 / 96 (`0.448`) / `709.93` | 43 / 96 (`0.448`) / `242.01` | 950.0 | 71.98 |
| `12.5%` | `FastV` (Layer-2 GQA) | 45 / 96 (`0.469`) / `220.74` | 45 / 96 (`0.469`) / `221.31` | 950.0 | 64.26 |
| `25.0%` | `UniformTemporalPruner` | 46 / 96 (`0.479`) / `238.05` | 46 / 96 (`0.479`) / `237.34` | 1900.0 | 123.93 |
| `25.0%` | `FastV` (Layer-2 GQA) | 50 / 96 (`0.521`) / `309.54` | 50 / 96 (`0.521`) / `308.35` | 1900.0 | 110.65 |
| `25.0%` | **`StreamingZeroProbe`** | 45 / 96 (`0.469`) / `1092.06` | **`51 / 96` (`0.531`)** / **`358.50`** | 1900.0 | 123.93 |

- **v2 25.0% 档配对差（32 视频簇）**：`StreamingZeroProbe` 相对 `Uniform` **`+5.2` 个百分点**（11 胜 6 负，`95% CI [-3.1, +13.5]`, `p=0.3336`），相对 query-aware `FastV` **`+1.0` 个百分点**（6 胜 5 负，`p=1.0000`），另一入口的 128 帧全量单遍答对 49/96；尚缺同入口的逐题配对。

### 11B. 探针 2：帧数阶梯与分辨率升采样（开发集策略回放）

1. **帧数阶梯单遍基准（280px）**：`16f = 43/96 (0.448, 230.8 ms)`；`32f = 49/96 (0.510, 450.2 ms)`；`48f = 49/96 (0.510, 668.7 ms)`；`64f = 49/96 (0.510, 910.4 ms)`；`128f = 49/96 (0.510, 1922.4 ms)`。32–128 帧答对总数相同。已测 `16->128` / `32->128` / `16->64` 自适应重抽路线（`0.438–0.500`）准确率均低于单遍 32f；16→64 阈值 0.90 的回放耗时约 354.1 ms，低于 32f 单遍。
2. **分辨率阶梯单遍基准（32 帧）**：`280px = 51/96 (0.531, 452.2 ms, 1900 tok)`；`392px = 51/96 (0.531, 846.2 ms, 3556 tok)`；`560px = 49/96 (0.510, 1577.5 ms, 7020 tok)`。在这批题上，已测 `280px -> 560px` 自适应升采样路线（`0.521–0.531`，按逐题低档与触发高档耗时组合估计 `679.9–1045.1 ms`）均无法超越单遍 `280px`。

### 11C. 阶段科研路线决策

- **主线选择为 A+。** 在已预编码的视觉特征上逐帧选择，25% 预算下 v2 比 Uniform 多答对 5/96 题，视觉编码后平均慢 121.16 ms。接下来验证固定容量、整段视频未读完时的实际内存，以及新视频上的收益。
- **下一步计划**：① 将此开发集结果与待验证假设整理汇报导师汤凯华教授立项；② 优化 `_select_streaming_zero_probe_torch` 中残余的逐帧 CPU `lexsort` 同步，补齐 `VisionZip` 公开基线；③ 在更大规模的**全新未见长视频测试集**（及第二个长视频基准）上执行冻结确认评测。

---

## Run 12 · A+ 纯 GPU 淘汰、同入口 Full、单变量消融与在线分块流式实测（2026-12-05，提交 `fa2794d`/`c815775`）

在既有 32 个长视频 / 96 题（`videomme_unseen_long32_128f.jsonl`，128 帧）上完成：验证纯 GPU 淘汰（`StreamingVisualMemoryBuffer` 默认 `decay=1.0` + 帧内排名轮转平局打破）、同入口 `FullMemoryBaseline` 配对、3 项单变量消融及 1 项旧配置对照，以及 `chunk_frames=8` 在线固定容量流式编码。

### 12A. 离线全量对照与单变量消融（`PROBE1-vm_unseen_long32_128f_v3.md`，1,440 行）

| Budget | Method | Correct / Total | Acc | Mean Post-ViT (ms) | `select_ms` | `decode_ms` | Kept Vis. Tokens | KV (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `12.5%` | `UniformTemporalPruner` | 40 / 96 | 0.417 | 138.78 | - | - | 950.0 | 71.98 |
| `12.5%` | `StreamingZeroProbe` (`decay=1.0`) | 44 / 96 | 0.458 | 232.85 | 94.94 | 137.91 | 950.0 | 71.98 |
| `12.5%` | `FastV` (`fallback=0`) | 45 / 96 | 0.469 | 220.82 | - | - | 950.0 | 64.26 |
| `12.5%` | `Streaming_Decay098` (旧 v2) | 43 / 96 | 0.448 | 232.66 | 94.72 | 137.94 | 950.0 | 71.98 |
| `12.5%` | `Streaming_wo_Anchor` | 45 / 96 | 0.469 | 219.45 | 81.54 | 137.91 | 950.0 | 71.98 |
| `12.5%` | `Streaming_wo_IntraDedup` | 44 / 96 | 0.458 | 209.77 | 71.70 | 138.07 | 950.0 | 71.98 |
| `12.5%` | `Streaming_wo_NeutralF0` | 43 / 96 | 0.448 | 231.27 | 93.32 | 137.95 | 950.0 | 71.98 |
| `25.0%` | `UniformTemporalPruner` | 46 / 96 | 0.479 | 237.79 | - | - | 1900.0 | 123.93 |
| `25.0%` | **`StreamingZeroProbe`** (`decay=1.0`) | **50 / 96** | **0.521** | **325.87** | **89.11** | **236.77** | 1900.0 | **123.93** |
| `25.0%` | `FastV` (`fallback=0`) | 50 / 96 | 0.521 | 309.16 | - | - | 1900.0 | 110.65 |
| `25.0%` | `Streaming_Decay098` (旧 v2) | 51 / 96 | 0.531 | 327.06 | 90.43 | 236.63 | 1900.0 | 123.93 |
| `25.0%` | `Streaming_wo_Anchor` | 49 / 96 | 0.510 | 315.62 | 78.88 | 236.74 | 1900.0 | 123.93 |
| `25.0%` | `Streaming_wo_IntraDedup` | 45 / 96 | **0.469** | 304.55 | 67.75 | 236.79 | 1900.0 | 123.93 |
| `25.0%` | `Streaming_wo_NeutralF0` | 48 / 96 | 0.500 | 325.62 | 89.08 | 236.53 | 1900.0 | 123.93 |
| `Full` | `FullMemoryBaseline` (同入口) | 49 / 96 | 0.510 | 867.90 | - | - | 7600.0 | 435.65 |

- **关键结论（32 视频簇配对）**：
  1. 25% 档 Streaming 的 Post-ViT 从 358.50 降至 325.87 ms，其中选择段 89.11 ms、后续解码段 236.77 ms。Uniform 的 237.79 ms 包含选择与解码。选择段含帧内评分、同步和排序，各自耗时待 profiler 分解。
  2. **同入口 `Full` 参照与组件消融**：25% 档 `StreamingZeroProbe` 以 **3.5× KV 缩减（`123.93 vs 435.65 MiB`）**与 **2.66× Post-ViT 加速**取得 `50/96`（vs 同入口 `Full` `49/96`，`+1.0 pp`, `95% CI [-7.3, +9.4]`, 视频级置换与逐题精确 McNemar 均 `p=1.0000`；vs `Uniform` `46/96`，`+4.2 pp`, `[-2.1, +10.4]`, 视频级置换 `p=0.3429`，逐题精确 McNemar `8/4, p=0.3877`；vs `FastV` `50/96`，置换与 McNemar 均 `p=1.0000`）。25% 档移除帧内去重后从 `50/96` 跌至 `45/96`（`-5` 题；完整方法减去重消融的视频级置换 `p=0.1792`，逐题精确 McNemar `7/2, p=0.1797`；配对区间跨零）；移除 `NeutralF0` 跌 `2` 题；移除 `Anchor` 在 25% 跌 `1` 题而在 12.5% 反增 `1` 题（极低预算下固定每帧 1 锚点占去 128 个名额）；旧版 Decay098 同时改变衰减和同分排序，答对数接近（12.5% `44 vs 43`，25% `50 vs 51`）。

### 12B. 在线分块流式（`chunk_frames=8`, `cap950 / cap1900`）

| Setting | Correct / Total | Acc | Cold Req (ms, n=32) | Cold Stream-Encode (ms) | Warm Req (ms, n=64) | Decode (ms) | Peak GPU (MiB) | Cache Hit | vs 离线预测一致率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cap950` | 44 / 96 | 0.458 | 1677.4 | 965.2 | 716.4 | 138.7 | 16503 | 0.67 | `93 / 96` (vs `0.125`) |
| `cap1900` | 48 / 96 | 0.500 | 1916.3 | 965.2 | 954.7 | 238.1 | 16683 | 0.67 | `94 / 96` (vs `0.25`) |

两档共享计时起点和缓冲。第二档计入第一档解码，上表为联跑累计请求耗时，峰值 16.12–16.29 GiB。与离线比较，cap1900 的两道改选为 776-3 和 856-3，实际保留数分别从 1,600 和 1,920 变为 1,900。容量和分块同时变化，舍入影响待同容量对照。

### 12C. 两组 32 帧 280px 输入路径核对

核对同视频 `4IenX7OHumk`（`875-2 / 875-3`）在 [videomme_unseen_long32_128f.jsonl](../../research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl) 与 [videomme_unseen_long32_32f_560px.jsonl](../../research/results/visual_memory_pilot_archive/videomme_unseen_long32_32f_560px.jsonl) 中的帧路径。两套清单分别指向 128 帧 280px 和 32 帧 560px 目录。前者在帧数阶梯按 linspace 子采样，后者在分辨率入口按当前代码使用 PIL BICUBIC 缩小。历史抽帧后端和源时间戳未归档。观察到 15 题改选、净差两题，具体原因待同帧对照。

---

## Run 13 · 帧数扩展显存与延迟标度曲线实测（`64f → 512f`，2026-12-05）

在已有 3 个长视频 / 9 道题（`5y5_VyEwZhc`、`4iC9Qi3y9q8`、`3HEYqZgC4ko`，零新视频消耗）上对比 `FullMemoryBaseline` 与 `StreamingZeroProbe_Online`（`chunk_frames=8`，固定容量 `cap=1900`）随输入帧数从 `64f` 翻倍至 `512f` 的资源标度规律（注：9 题仅用于资源标度验证，不作准确率统计推断）：

| Frames | Orig. Vis. Tokens | `Full` Decode (ms) | `Online` Decode (ms) | Decode Speedup | `Full` KV (MiB) | `Full` Peak GPU (MiB) | `Online` Peak GPU (MiB) | `Online` Cold Enc (ms) | `Online` Mean Req (ms) | `Online` Acc |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `64` | 3,840 | 428.20 | 227.2 | 1.88x | 223.26 | 16,791.6 | 16,478 | 655.5 | 548.6 | 2 / 9 |
| `128` | 7,680 | 876.80 | 238.2 | 3.68x | 440.26 | 17,710.3 | 16,659 | 1,084.1 | 780.6 | 2 / 9 |
| `256` | 15,360 | 1,913.22 | 263.6 | 7.26x | 874.26 | 19,540.9 | 17,024 | 1,942.8 | 1,243.9 | 4 / 9 |
| `512` | 30,720 | 4,529.62 | **317.8** | **14.25x** | 1,742.26 | 23,208.3 | **17,751** | 3,687.8 | 2,214.3 | 3 / 9 |

- **核心发现与诚实边界**：
  1. **解码耗时与峰值显存大幅拉平**：输入增至 `512` 帧（`30,720` 个视觉 token）时，`Full` 解码耗时呈超线性飙升至 **`4,529.62 ms`**、KV 涨至 `1,742.26 MiB`、峰值显存达 `23,208.3 MiB`（相对 `64f` 暴涨 **`+6,416.7 MiB`**）；而固定容量 `cap=1900` 的 `StreamingZeroProbe_Online` 解码保持在 **`317.8 ms`（提速 `14.25×`）**、峰值显存仅 `17,751 MiB`（比 `Full` 省 **`5,457.3 MiB / 5.33 GiB`**，相对 `64f` 仅增 `+1,273 MiB`）。
  2. **仍可进一步压平的工程余量**：`Online` 峰值显存从 `64f -> 512f` 仍有 `+1.24 GiB` 残余增长（且 `decode_ms` 从 `227 -> 318 ms` 微增），原因在于当前 [run_probes.py](../../research/visual_memory/run_probes.py) 的 `run_probe1_streaming_online` 入口仍在分块前一次性构造整段 `pixel_values` 与 `base_embeds` 并计算全长 `position_ids`（见 `纠错记录.md` `#46`）；后续改为真正的“逐块读图+逐块 processor 编码”并去掉 Q2/Q3 重复读图后，峰值增长与热请求延迟还可进一步收紧。

---

## Run 14 · 全量 32 长视频 / 96 题真·逐块在线标度实测（`64f → 512f`，2026-12-05）

将在线流式改为**真·逐块读图与分块编码 + 纯文本前缀复用（Q2/Q3 零读图、零重复 ViT）**后，在既有全部 **32 个长视频 / 96 道题**上完成 `64f → 128f → 256f → 512f`（8× 帧数跨度）全量对照实测（`chunk_frames=8`，`StreamingZeroProbe_Online cap=1900` vs 同入口 `FullMemoryBaseline`，全程 `OOM = 0`）：

| Frames | Method | Correct / Total | Acc | Cold Req (ms) | Warm Req (ms) | Decode (ms) | Cold Enc (ms) | KV (MiB) | Peak GPU (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `64` | `Online cap1900` | 46 / 96 | 0.479 | 759.2 | **238.1** | 227.1 | 523.2 | 116.9 | **16,339.2** |
| `64` | `Full` | 52 / 96 | 0.542 | 879.9 | - | 422.3 | 373.7 | 220.8 | 16,865.9 |
| `128` | `Online cap1900` | 48 / 96 | 0.500 | 1,284.7 | **256.6** | 238.5 | 1,026.8 | 123.9 | **16,359.6** |
| `128` | `Full` | 49 / 96 | 0.510 | 1,852.0 | - | 867.6 | 820.2 | 435.6 | 17,780.0 |
| `256` | `Online cap1900` | **52 / 96** | **0.542** | 2,324.2 | **299.0** | 263.9 | 2,024.6 | **137.9** | **16,411.7** |
| `256` | `Full` | 54 / 96 | 0.562 | 3,913.1 | - | 1,893.0 | 1,697.8 | 865.3 | 19,615.6 |
| `512` | `Online cap1900` | 47 / 96 | 0.490 | 4,373.9 | **384.3** | **317.3** | 3,988.1 | **165.9** | **16,512.1** |
| `512` | `Full` | 55 / 96 | 0.573 | 8,535.0 | - | 4,470.3 | 3,425.8 | 1,724.5 | 23,280.5 |

- **三项决定性实证结论**：
  1. 在 64–512 帧范围内，Online 的最大 allocated 峰值增加 172.9 MiB，Full 增加 6,414.6 MiB。512 帧两者相差 6.61 GiB。历史计量在同一进程顺序执行，Full 启动时仍引用部分 Online 张量。固定容量限制保留的视觉特征数；全长位置元数据、每帧边界 token 和解码 KV 仍随帧数增长。
  2. 512 帧的 32 道首问，Full 和 Online 分别为 8,535.8 和 4,373.9 ms（1.95×）。64 道后续题分别为 8,534.5 和 384.3 ms（22.2×），Full 每题重新编码，Online 复用视频。每视频三问的整体平均比为 4.98×。
  3. Online 在 256 和 512 帧分别答对 52 和 47 题，配对差（512 减 256）为 −5.21 个百分点，95% 区间 [−11.46, +1.04]。512 帧 Online 对 Full 为 47 对 55，差 −8.33 个百分点，区间 [−14.58, −2.08]。512 帧原始视觉 token 在 90 题为 30,720，另 6 题为 25,600。固定容量是否导致差距，仍需固定输入扫描容量。

---

## Run 15 · 2026 CCF-A 顶会基线对比（1）：`FluxMem`（CVPR 2026）实测（2026-12-06）

在既有 32 个长视频 / 96 题（`videomme_unseen_long32_128f.jsonl`，128 帧）上，使用独立进程与原生 Transformers 5.x `Qwen2.5-VL-7B-Instruct` 复现 CVPR 2026 **`FluxMem`**（**实现口径：作者仓库 `ShareLab-SII/FluxMem` commit `6fdbf65` 纯 PyTorch 核心类直调**，`short_frames=8, medium_frames=32`，Otsu 自适应阈值）及同视频编码路径对照 **`FullVideoNative`**（`use_fluxmem=False`，注：原生 `videos` 接口经 `temporal_patch_size=2` 合并后视觉 token 均值为 `3,800.0`，与多图路径 `images` 的 `7,600.0` 不同；原件已拉回本地归档至 `research/results/baselines_2026/` 并完成 96 题逐行核销）：

| Method | Correct / Total | Acc | Mean Vis. Tokens (Kept / Orig) | Retention | Mean Wall (ms) | Mean Forward (ms) | KV (MiB) | Max Peak GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullVideoNative` (`use_fluxmem=False`, `videos` 入口) | 47 / 96 | 0.490 | `3,800.0` / `3,800.0` | 100.0% | 937.24 | 804.65 | 213.95 | 22,692.8 |
| `FluxMem` (`short=8, medium=32`, 作者核心直调) | **49 / 96** | **0.510** | `3,259.5` / `3,800.0` | **85.8%** | 907.52 | 765.73 | 184.38 | 21,850.2 |
| *跨入口对照（Run 12 离线 `images`）* `StreamingZeroProbe @ 25%` | **50 / 96** | **0.521** | `1,900.0` / `7,600.0` | **25.0%** | — | 325.87 *(仅 Post-ViT)* | **123.93** | — |

*(注：Run 15 初版 `eval_fluxmem.py` 对 `FullVideoNative` 的 `kept_vis_tokens` 因 `lm_head` 仅取末位 token 而误记为 `0`，已在提交前修正并补充单测验证，上表 `FullVideoNative` 保留量对应未压缩全量 `3,800.0`。上表 `StreamingZeroProbe` 来自 `images` 多图入口且仅计时 Post-ViT，同 `videos` 入口直接配对需以 `eval_native_videos.py` 补测为准。)*

- **32 视频簇配对统计与探索性发现**：
  1. `FluxMem` 相对同入口 `FullVideoNative` 多答对 `+2` 题（`+2.1 pp`, 95% CI `[-2.1, +6.2]`, 置换 `p=0.6248`, 逐题 McNemar `3/1, p=0.6250`）；与跨入口归档 `StreamingZeroProbe @ 25%`（`images` 入口）相比 `-1` 题（`-1.0 pp`, 95% CI `[-9.4, +7.3]`, 置换 `p=1.0000`, McNemar `7/8, p=1.0000`）；与跨入口 `Uniform @ 25%`（46/96）差 `+3` 题（`+3.1 pp`, `[-5.2, +13.5]`, `p=0.6781`, McNemar `8/5, p=0.5811`）。
  2. **观察到的 `FluxMem` 现象（待同 `videos` 入口验证）**：在 128 帧长视频抽样下，帧间场景变化较大，`FluxMem` 的自适应 Otsu 阈值仅删减了 **`14.2%`** 的视觉 token（仍保留 `3,259.5` 个 token，峰值显存仍高达 `21.34 GiB`，前向仅快 `1.05×`）。

---

## Run 16 · 2026 CCF-A 顶会基线对比（2）：`Video-MemComp`（ACM MM 2026）三档实测（2026-12-07）

在既有 32 个长视频 / 96 题（`videomme_unseen_long32_128f.jsonl`，`manifest_sha256=7b32d713eeb2`，128 帧）上，使用独立进程与原生 Transformers 5.x `Qwen2.5-VL-7B-Instruct`（`bfloat16`，`SDPA`）运行 ACM MM 2026 **`Video-MemComp`**（**实现口径：按 `hhnk666/VideoMemComp` commit `754fcc4` 算法本地移植至原生 Transformers 5.x**；`eval_videomemcomp.py`，其中 **`kv=6000` 档跑于 `30af950`（3D mRoPE 修复前）**、`kv=1950` 与 `kv=1000` 跑于修复 `212ed36`；配置：`drop_threshold=0.5, in_frame_threshold=0.75, budget_strategy=tri_hybrid, use_logit_bias=true, non_finite_count=0`；原件已归档至 `research/results/baselines_2026/` 并完成 96 题逐行核销）：

| Method / Setting | Correct / Total | Acc | Stage-1 / Final Vis. Tokens (Orig `3,800.0`) | Retention | Stage-2 Calls (Evict/q) | Mean Wall (ms) | Mean Forward (ms) | KV (MiB) | Max Peak GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullVideoNative` (Run 15 同入口参考，待补本脚本对照) | 47 / 96 | 0.490 | `3,800.0` / `3,800.0` | 100.0% | `0` (`0.0`) | 937.24 | **804.65** | 213.95 | 22,692.8 |
| `FluxMem` (CVPR 2026, Run 15 作者核心直调) | **49 / 96** | **0.510** | — / `3,259.5` | 85.8% | `—` | 907.52 | 765.73 | 184.38 | 21,850.2 |
| `VideoMemComp` (`kv=6000` 触发预算，mRoPE 修复前) | 46 / 96 | 0.479 | `2,191.7` / `2,191.7` | 57.8% | `0` (`0.0`) | 1,000.24 | 859.94 | 125.99 | 20,408.3 |
| `VideoMemComp` (`kv=1950` 触发预算，本地移植) | 47 / 96 | 0.490 | `2,191.7` / `1,948.2` | 51.4% | `129` (`243.5`) | 1,043.28 | 897.93 | 112.67 | 19,398.2 |
| `VideoMemComp` (`kv=1000` 触发预算，本地移植) | 46 / 96 | 0.479 | `2,191.7` / `1,130.3` | **29.8%** | **`522`** (`1,061.4`) | 1,171.87 | **1,025.09** | **67.95** | **18,290.2** |
| *跨入口对照（Run 12 离线 `images`）* `StreamingZeroProbe @ 25%` | **50 / 96** | **0.521** | — / `1,900.0` (`7,600.0`) | 25.0% | `0` | — | **325.87** *(仅 Post-ViT)* | 123.93 | — |
| *跨入口对照（Run 14 在线 `images`）* `StreamingZeroProbe cap1900` | 48 / 96 | 0.500 | — / `1,900.0` (`7,600.0`) | 25.0% | `0` | 1,284.7 *(冷 Q1)* | — | 123.9 | **16,359.6** |
| *跨入口对照（Run 12 离线 `images`）* `StreamingZeroProbe @ 12.5%` | 44 / 96 | 0.458 | — / `950.0` (`7,600.0`) | 12.5% | `0` | — | **232.85** *(仅 Post-ViT)* | 71.98 | — |

*(注：Stage 1 固定产生均值 `587.8` inter-frame 丢弃与 `1,020.6` intra-frame 合并丢弃，将视觉 token 由 `3,800.0` 压至 `2,191.7`；`kv=6000 / 1950 / 1000` 为**每层触发预算**（在每个视频块进入前按跨层总量检查并压缩，末块或后续文本仍会追加 KV，故 `kv=1000` 最终均值保留 `1,130.3` 视觉 token 略高于 `1,000`）。`kv=6000` 需在修复版本与同脚本 `FullVideoNative` 下补跑核验。)*

- **32 视频簇配对统计（`compare_runs.py`，未作多重比较校正的探索值）**：
  1. **`kv=1950` 档（`@ 0.25`）**：`47/96` vs Run 15 `FullVideoNative` **`+0.0 pp`**（95% CI `[-4.2, +4.2]`, 置换 `p=1.0000`, McNemar `2/2, p=1.0000`）；vs `FluxMem` `-2.1 pp`（`[-7.3, +3.1]`, `p=0.6865`, `2/4, p=0.6875`）；vs 跨入口 `StreamingZeroProbe @ 25%` `-3.1 pp`（`[-10.4, +4.2]`, `p=0.5804`, `7/10, p=0.6291`）；vs 跨入口 `Uniform @ 25%` `+1.0 pp`（`[-7.3, +10.4]`, `p=1.0000`, `9/8, p=1.0000`）；vs 跨入口 `FastV @ 25%` `-3.1 pp`（`[-10.4, +4.2]`, `p=0.6016`, `6/9, p=0.6072`）。
  2. **`kv=1000` 档（`@ 0.125`）**：`46/96` vs Run 15 `FullVideoNative` `-1.0 pp`（`[-7.3, +5.2]`, `p=1.0000`, `3/4, p=1.0000`）；vs 跨入口 `StreamingZeroProbe @ 12.5%` `+2.1 pp`（`[-5.2, +10.4]`, `p=0.8036`, `8/6, p=0.7905`）；vs 跨入口 `Uniform @ 12.5%` `+6.2 pp`（`[-1.0, +14.6]`, `p=0.2202`, `10/4, p=0.1796`）；vs 跨入口 `FastV @ 12.5%` `+1.0 pp`（`[-6.2, +9.4]`, `p=1.0000`, `9/8, p=1.0000`）。

- **观察到的现象与待检验假设**：
  1. **延迟随触发强度上升**：在当前本地移植实现下，因 LLM 内部逐帧 28 层循环与高频 Stage 2 代理查询重算（`kv=1000` 触发 `522` 次完整 28 层 proxy prefill，均每题 `5.4` 次），三档前向耗时 `859.94 → 897.93 → 1,025.09 ms` 均高于 Run 15 `FullVideoNative`（`804.65 ms`），强压档慢 `+27.4%`（待补 `eval_videomemcomp.py` 同脚本 `FullVideoNative` 严格对照）。
  2. **高压缩比下的 KV 体积与成绩稳定性**：`kv=1000` 触发档将 KV 压至 **`67.95 MiB`**（较 Run 15 `Full` 少 **68.2%**，峰值显存降 `4.40 GiB`），且从 `kv=1950 → kv=1000` 仅掉 1 题（`47 → 46`，注其平均保留 `1,130.3` 视觉 token 略高于 `950.0`）。
  3. **待检验假设**：把 Pre-RoPE 质量守恒合并与 $\log w_k$ 偏置前移至入 LLM 前单遍流式选择（省去 Stage 2 代理重算），是否能同时保留低预算精度并避免延迟反转，需通过关闭合并与偏置的等预算消融检验。

---

## Run 17 · 2026 CCF-A 顶会基线对比（3）：`STC`（CVPR 2026）三档实测（2026-12-07）

在既有 32 个长视频 / 96 题（`videomme_unseen_long32_128f.jsonl`，`manifest_sha256=7b32d713eeb2`，128 帧）上，使用独立进程与原生 Transformers 5.x `Qwen2.5-VL-7B-Instruct`（`bfloat16`）运行 CVPR 2026 **`STC`**（**实现口径：`STC-Pruner` 按 `lern-to-write/STC` commit `cf53f78` 原版实现；`STC-Cacher` 因上游面向 CLIP/SigLIP，此处为面向 `Qwen2.5-VL` 3D 卷积 ViT 的时序网格级本地适配**，`cache_interval=2, update_token_ratio=0.25, selector_metric=cosine`；`eval_stc.py` `bf8c3f1`，`non_finite_count=0`，原件已归档至 `research/results/baselines_2026/` 并完成 96 题逐行核销），测试 `STC @ 0.25`（`gaussian + selective`）、`STC_PrunerOnly @ 0.25`（`gaussian + none` 消融）与等 token 量（`1,900`）`STC @ 0.50`（`dual_anchor + selective`）：

| Method / Setting | Correct / Total | Acc | Kept Vis. Tokens (Orig `3,800.0`) | Retention | ViT Cached (`64` grids) | Mean Wall (ms) | Mean Forward (ms) | KV (MiB) | Max Peak GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FullVideoNative` (Run 15 同入口参考，待补本脚本对照) | 47 / 96 | 0.490 | `3,800.0` | 100.0% | `0.0%` (`64/64`) | 937.24 | 804.65 | 213.95 | 22,692.8 |
| `FluxMem` (CVPR 2026, Run 15 作者核心直调) | **49 / 96** | **0.510** | `3,259.5` | 85.8% | `0.0%` | 907.52 | 765.73 | 184.38 | 21,850.2 |
| `VideoMemComp` (`kv=1950`, Run 16 本地移植) | 47 / 96 | 0.490 | `1,948.2` | 51.4% | `0.0%` | 1,043.28 | 897.93 | 112.67 | 19,398.2 |
| `VideoMemComp` (`kv=1000`, Run 16 本地移植) | 46 / 96 | 0.479 | `1,130.3` | 29.8% | `0.0%` | 1,171.87 | 1,025.09 | 67.95 | 18,290.2 |
| `STC` (`0.25, gaussian, selective`, 本地适配) | 42 / 96 | 0.438 | `948.0` | **24.9%** | **37.5%** (`40/64`) | **606.23** | **462.31** | **57.98** | 19,403.3 |
| `STC_PrunerOnly` (`0.25, gaussian, none`, Pruner 原版) | 43 / 96 | 0.448 | `948.0` | **24.9%** | `0.0%` (`64/64`) | 676.30 | 533.61 | **57.98** | **17,947.4** |
| `STC` (`0.50, dual_anchor, selective`, 本地适配) | **48 / 96** | **0.500** | `1,900.0` | 50.0% | **37.5%** (`40/64`) | 691.48 | 547.55 | 110.04 | 21,963.6 |
| *跨入口对照（Run 12 离线 `images`）* `StreamingZeroProbe @ 25%` | **50 / 96** | **0.521** | `1,900.0` (`7,600.0`) | 25.0% | `0.0%` | — | **325.87** *(仅 Post-ViT)* | 123.93 | — |
| *跨入口对照（Run 14 在线 `images`）* `StreamingZeroProbe cap1900` | 48 / 96 | 0.500 | `1,900.0` (`7,600.0`) | 25.0% | `0.0%` | 1,284.7 *(冷 Q1)* | — | 123.9 | **16,359.6** |

*(注：`bf8c3f1` 版 `eval_stc.py` 内的 `vit_ms / prune_ms / prefill_ms` 子分段计时未单独插桩 `torch.cuda.synchronize()`，GPU 异步流下 `prefill_ms` 仅反映内核发射时间 `16.3–17.1 ms`，真实端到端 GPU 执行时间以已同步的 `Mean Forward (ms)` 与 `Mean Wall (ms)` 为准；且该版 `STC-Cacher` 含 patch 张量 `.cpu().numpy()` 主机拷贝。后续提交已改为纯 GPU 选择与同步分段计时，并待补跑 `gaussian @ 0.50` 与 `dual_anchor @ 0.25` 以分离容量与策略效应。)*

- **32 视频簇配对统计（`compare_runs.py`，未作多重比较校正的探索值）**：
  1. **`STC @ 0.25`（`948.0` tok，`gaussian`）**：`42/96` vs Run 15 `FullVideoNative` `-5.2 pp`（95% CI `[-12.5, +2.1]`, 置换 `p=0.2691`, McNemar `6/11, p=0.3323`）；vs `FluxMem` `-7.3 pp`（`[-15.6, +1.0]`, `p=0.1487`, `4/11, p=0.1185`）；vs `VideoMemComp` (`kv1950`) `-5.2 pp`（`[-12.5, +1.0]`, `p=0.2757`, `6/11, p=0.3323`）；vs 跨入口 `StreamingZeroProbe @ 25%`（`1,900` tok）`-8.3 pp`（95% CI `[-16.7, -1.0]`, `p=0.0940`, `7/15, p=0.1338`）；vs 跨入口 `Uniform @ 25%` `-4.2 pp`（`[-13.5, +5.2]`, `p=0.5274`, `7/11, p=0.4807`）；vs 跨入口 `FastV @ 25%` `-8.3 pp`（`[-16.7, +0.0]`, `p=0.1155`, `5/13, p=0.0963`）。
  2. **`STC_PrunerOnly @ 0.25`（`948.0` tok，`gaussian`）**：`43/96` vs `FullVideoNative` `-4.2 pp`（`[-10.4, +2.1]`, `p=0.3386`, `4/8, p=0.3877`）；vs `FluxMem` `-6.2 pp`（`[-12.5, +0.0]`, `p=0.1125`, `2/8, p=0.1094`）；vs `VideoMemComp` (`kv1950`) `-4.2 pp`（`[-9.4, +1.0]`, `p=0.2853`, `4/8, p=0.3877`）；vs 跨入口 `StreamingZeroProbe @ 25%` `-7.3 pp`（`[-14.6, +0.0]`, `p=0.1200`, `7/14, p=0.1892`）；vs 跨入口 `Uniform @ 25%` `-3.1 pp`（`[-11.5, +5.2]`, `p=0.6345`, `6/9, p=0.6072`）；vs 跨入口 `FastV @ 25%` `-7.3 pp`（`[-14.6, +0.0]`, `p=0.0937`, `3/10, p=0.0923`）。
  3. **`STC @ 0.50`（`1,900.0` tok，`dual_anchor`）**：`48/96` vs `FullVideoNative` `+1.0 pp`（`[-5.2, +7.3]`, `p=1.0000`, `7/6, p=1.0000`）；vs `FluxMem` `-1.0 pp`（`[-7.3, +5.2]`, `p=1.0000`, `4/5, p=1.0000`）；vs `VideoMemComp` (`kv1950`) `+1.0 pp`（`[-3.1, +5.2]`, `p=1.0000`, `6/5, p=1.0000`）；vs 跨入口 `StreamingZeroProbe @ 25%` `-2.1 pp`（`[-8.4, +4.2]`, `p=0.7540`, `7/9, p=0.8036`）；vs 跨入口 `Uniform @ 25%` `+2.1 pp`（`[-5.2, +10.4]`, `p=0.8029`, `9/7, p=0.8036`）；vs 跨入口 `FastV @ 25%` `-2.1 pp`（`[-9.4, +5.2]`, `p=0.7879`, `6/8, p=0.7905`）。

- **轨道 A 初步观察与后续待验证假设**：
  1. **ViT 复用对 `STC @ 0.25` 的单轮速度与精度观察**：在该次测量中跳过 `37.5%` ViT 网格（`64 → 40`）将同步 `forward_ms` 从 `533.61 ms` 降至 `462.31 ms`（`-71.3 ms`），同时 `STC` 与 `STC_PrunerOnly` 差 `1` 题（`42 vs 43`）；在等 `1,900` tok 档下 `STC @ 0.50 dual_anchor` 达到 `48/96`（`547.55 ms`）。因 `0.25` 与 `0.50` 同时改变了策略与容量，两因子贡献待 2×2 对照拆解。
  2. **极低预算与显存表现**：`STC @ 0.25` 将 KV 降至 `57.98 MiB`（`forward_ms 462.31 ms`），但准确率为 `42/96`；`STC @ 0.50` 峰值显存仍为 `21,963.6 MiB`。
  3. **待验证的超越路线假设**：上述观察提出一个候选方向——将“浅层差分跳过 ViT 重算”“入 LLM 前 Pre-RoPE 质量守恒合并与 $\log w_k$ 偏置”“校准不确定性驱动外存回查”接入同一 `videos` 入口的流式框架；在统一同 `videos` 入口对照（`eval_native_videos.py`）与单变量消融、独立确认集与 Holm 校正未完成前，不宣称超越或因果必然性。

---

## Run 18 · 同 `videos` 入口公平配对、`STC` 2×2 拆解、`Video-MemComp` 修复复核与全量归档核销（2026-12-07）

针对 [纠错记录.md](../../纠错记录.md) 第十五节（`#68 / #71 / #72 / #73 / #74 / #75 / #76`），在 `dcc156c` 上完成同 `videos` 入口补跑并把 Run 15–18 全部 **19 份逐题 `predictions.jsonl`** 拉回 `research/results/baselines_2026/` 完成本地独立核销：

### 18A. `#68 / #73` 归档核销与跨入口 `FullVideoNative` 数值等价确认
- **19 份逐题文件全量通过**：逐行对照 `videomme_unseen_long32_128f.jsonl`（32 视频 / 96 题），所有文件均为精确 96 行、32 唯一 `video_id`、标答与重算正误 100% 一致、`non_finite_count = 0`，且与各自 `summary.json` 完全吻合。注：Run 15 初版 `fluxmem_long32_128f/full_video_native` 的 `summary.json` 曾误记 `mean_kept_vis_tokens = 0.0`（实际未压缩 `3,800.0`），后续绘图与统计须以更正值 `3,800.0` 或同口 `eval_native_videos` 产物为准。
- **5 份 `FullVideoNative` 跨脚本完全一致**：分别来自 `eval_fluxmem.py`、`eval_native_videos.py`、`eval_videomemcomp.py`（3 轮）的 5 份全保留对照，在 96 题上预测差异 **`0 / 96`**、末位置四项 logits 最大绝对差 **`0.000000`**。
- **`VideoMemComp kv=6000` 新旧版逐题对照（#73/#74）**：`30af950`（mRoPE 修复前）与 `dcc156c`（修复后 `kv6000_v2`）均为 `46 / 96`，预测选项差异 **`0 / 96`**，但有 `7 / 96` 题保留视觉 token 数微调（旧最少 `1,292`、新最少 `1,293`，均值 `2,191.7 → 2,191.8`），四项 logits 最大绝对差 `0.2500`；`kv=1000`、`kv=1950` 仍来自 `212ed36`，待在统一版本补记真实逐层上限。

### 18B. `#71 / #72 / #76 / #77` 同 `videos` 入口（`3,800` token）全基线与比例模式口径

> 口径说明（#71 / #72 / #76 / #77）：`eval_native_videos.py` 先完整执行 ViT 编码再做选择，属于该选择器的**同 `videos` 离线特征对照**，不能直接等同于分块在线有界显存服务成本；`StreamingZeroProbe @ 0.50 / 0.25` 与 `UniformTemporalPruner @ 0.50 / 0.25` 均使用**比例模式**（`token_cap=null`，逐题保留分别为 `1,600–1,920` 均值 `1,900.0`、以及 `800–960` 均值 `950.0`），`STC @ 0.25` 逐题保留 `768–960` 均值 `948.0`，固定容量结论须使用显式 `--token-cap`。`STC gaussian@0.25`、`dual_anchor@0.50` 与 `PrunerOnly@0.25` 原件来自 `bf8c3f1`（未同步分段计时），已列入 `scripts/run_controls_and_512f_autodl.sh` 同版本补齐。

| 预算档位 / 模式 | Method / Setting | 版本 / 口径 | Correct / Total | Acc | Kept Vis. Tokens (均值 / 范围) | ViT Cached | `vit / sel / prefill` (ms, 同步) | Mean Forward (ms) | Mean Wall (ms) | KV (MiB) | Max Peak GPU (MiB) |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`100%`** | `FullVideoNative` | `eval_native_videos` (`dcc156c`) | 47 / 96 | 0.490 | `3,800.0` (`3,200–3,840`) | `0.0%` | `404.3 / 0.04 / 428.7` | 834.55 | 999.75 | 213.95 | 21,422.0 |
| **`85.8%`** | `FluxMem` (CVPR 2026) | Run 15 作者核心直调 (`4dd0986`) | **49 / 96** | **0.510** | `3,259.5` | `0.0%` | — | 765.73 | 907.52 | 184.38 | 21,850.2 |
| **`57.8%`** | `VideoMemComp` (`kv=6000` 触发) | `dcc156c` 修复版 (`max_kv_len=2798`) | 46 / 96 | 0.479 | `2,191.8` (`1,293–2,756`) | `0.0%` | — | 880.84 | 1,061.21 | 125.99 | 19,761.2 |
| **`50%` 比例** | **`STC`** (`0.50, gaussian, selective`) | **`dcc156c` GPU Cacher + 同步** | **49 / 96** | **0.510** | `1,900.0` (`1,600–1,920`) | **37.5%** | **`217.8 / 21.6 / 209.7`** | **450.54** | **610.65** | 110.04 | 21,968.3 |
| **`50%` 比例** | `STC` (`0.50, dual_anchor, selective`) | Run 17 (`bf8c3f1`, 待同版复跑) | 48 / 96 | 0.500 | `1,900.0` (`1,600–1,920`) | **37.5%** | — *(旧版未同步)* | 547.55 | 691.48 | 110.04 | 21,963.6 |
| **`50%` 比例** | `StreamingZeroProbe @ 0.50` | **`eval_native_videos` (`dcc156c`, 离线选择)** | 47 / 96 | 0.490 | `1,900.0` (`1,600–1,920`) | `0.0%` | `385.7 / 36.2 / 209.4` | 633.27 | 806.77 | 110.04 | **19,119.3** |
| **`kv=1950` 触发** | `VideoMemComp` (`kv=1950` 触发) | Run 16 本地移植 (`212ed36`) | 47 / 96 | 0.490 | `1,948.2` (`1,292–2,112`) | `0.0%` | — | 897.93 | 1,043.28 | 112.67 | 19,398.2 |
| **`50%` 比例** | `UniformTemporalPruner @ 0.50` | `eval_native_videos` (`dcc156c`, 离线选择) | 46 / 96 | 0.479 | `1,900.0` (`1,600–1,920`) | `0.0%` | `405.6 / 0.8 / 211.0` | 618.89 | 798.16 | 110.04 | **19,119.3** |
| **`kv=1000` 触发** | `VideoMemComp` (`kv=1000` 触发) | Run 16 (`212ed36`, 块内超额至 `1,130.3`) | **46 / 96** | **0.479** | `1,130.3` (`1,060–1,184`) | `0.0%` | — | 1,025.09 | 1,171.87 | 67.95 | 18,290.2 |
| **`25%` 比例** | **`StreamingZeroProbe @ 0.25`** | **`eval_native_videos` (`dcc156c`, 离线选择)** | **44 / 96** | **0.458** | `950.0` (`800–960`) | `0.0%` | `394.6 / 40.2 / 112.7` | 548.91 | 716.46 | 58.09 | 17,972.5 |
| **`25%` 比例** | `STC_PrunerOnly @ 0.25` (`gaussian`) | Run 17 (`bf8c3f1`, 待同版复跑) | 43 / 96 | 0.448 | `948.0` (`768–960`) | `0.0%` | — *(旧版未同步)* | 533.61 | 676.30 | **57.98** | **17,947.4** |
| **`25%` 比例** | `UniformTemporalPruner @ 0.25` | `eval_native_videos` (`dcc156c`, 离线选择) | 42 / 96 | 0.438 | `950.0` (`800–960`) | `0.0%` | `403.7 / 0.6 / 114.4` | 520.18 | 700.83 | 58.09 | 17,976.7 |
| **`25%` 比例** | `STC` (`0.25, gaussian, selective`) | Run 17 (`bf8c3f1`, 待同版复跑) | 42 / 96 | 0.438 | `948.0` (`768–960`) | **37.5%** | — *(旧版未同步)* | 462.31 | 606.23 | **57.98** | 19,403.3 |
| **`25%` 比例** | `STC` (`0.25, dual_anchor, selective`) | **`dcc156c` GPU Cacher + 同步** | 41 / 96 | 0.427 | `948.0` (`768–960`) | **37.5%** | **`222.3 / 18.1 / 112.8`** | **354.63** | **519.65** | **57.98** | 19,723.1 |

### 18C. `#75` 表内 Holm 校正配对检验与关键发现
1. **消除 `#71` 入口错位后的真实位置**：此前将 `images` 入口（`7,600` tok）`StreamingZeroProbe @ 25%`（`50/96`）直接对比 `videos` 入口基线导致高估我方相对位置；在同一 `videos` 入口（`3,800` tok）下：
   - **`0.50` 比例档（表内 5 组校正，均约 `1,900` tok）**：`StreamingZeroProbe` 得 `47/96`（与 `Full` `47/96`、`VideoMemComp kv1950` `47/96` 持平；vs `Uniform 46/96` `+1.0 pp [-3.1, +6.2]`, `p=1.0, Holm p=1.0`；vs `STC gaussian 49/96` `-2.1 pp`；vs `FluxMem 49/96` `-2.1 pp, [-7.3, +3.1], p=0.6865, Holm p=1.0`）。
   - **`0.25` 比例档（表内 4 组校正，均约 `950` tok）**：`StreamingZeroProbe` 得 `44/96`（高于 `Uniform 42/96` `+2.1 pp [-2.1, +7.3], p=0.6862, Holm p=1.0` 和 `STC dual_anchor 41/96` `+3.1 pp`，低于 `VideoMemComp kv1000`（`46/96, 1,130.3 tok`）`-2.1 pp [-7.3, +3.1], p=0.6905, Holm p=1.0`）。
   - 以上 Holm 校正分别在 `0.50` 表内（5 项）和 `0.25` 表内（4 项）进行，32 开发视频样本下均 `Holm p >= 0.3756`（置信区间大多跨零），属于既有开发集上的探索性比较；最终结论须在冻结方法后于独立大集确认。
2. **`#72` STC 2×2 策略与容量拆解（待同版验证）**：在两档比例下 `gaussian` 均高出 `dual_anchor` `+1` 题（`0.25`: `42 vs 41`；`0.50`: `49 vs 48`），容量 `0.25 → 0.50` 对应 `+7` 题。修复 `.cpu().numpy()` 拷贝后的 GPU 原生 `STC-Cacher` 将 `vit_ms` 从 `404 ms` 压至 `218–222 ms`（`STC gaussian @ 0.50` 端到端 `forward_ms = 450.54 ms` 取得 `49/96`）。但四格分属 `bf8c3f1` 与 `dcc156c`，将在同版本补跑并多次重复计时后确认。
3. **`#63 / #26` 待检验机制假设与阶段 2 诊断启动**：
   - 在 `~1,900` tok 档，`STC gaussian @ 0.50` 在本组 128 帧测得 `49/96 @ 450.54 ms`（峰值 `21,968 MiB`），而在 `~950` tok 档跌至 `42/96`；其长序列流式显存是否随长度增长仍待固定预算的长度扫描与实现状态分析验证。
   - `VideoMemComp kv1000` 在低预算维持 `46/96`（均值 `1,130.3` tok），前向耗时 `1,025 ms`；其保真度是否来自 Pre-RoPE 合并与 $\log w_k$ 偏置，仍待关闭合并与偏置的等预算消融检验。
   - **当前优先动作**：已在 128 帧同 `videos` 9 组运行上提取出 **`33 / 96` 预测分歧题**（[128f 分歧清单](../../research/results/baselines_2026/failure_diagnosis_128f/DISAGREEMENT_CASES.md)），优先标出答案证据时间段，并用 `scripts/run_controls_and_512f_autodl.sh` 补齐同版本 128f 对照、逐时间网格留存轨迹（`kept_per_tgrid`）与 512f 同 `videos` 对照，根据最主要失败模式（证据丢弃 / ViT 缓存复用误差 / 保留后仍答错）决定第一个单变量算法改动与消融。

---

## Run 19 · 128f 统一版本对照、512f 同 `videos` 对照与 128f 失败归因探索（2026-12-07）

在提交 `945dfe6`（含 `kept_per_tgrid` / `vit_encoded_tgrids` 埋点与同步计时）上执行 `scripts/run_controls_and_512f_autodl.sh`，拉回 128 帧 `*_v2` 对照与 `native_videos_long32_512f` 7 组 512 帧同 `videos` 对照，并基于 24 张 P1/P2 帧缩略图网格完成 128 帧探索性失败归因：

> 口径说明（#73 / #78–#80）：本轮 GPU 耗时均为云端单次 96 题观测，重复测量待补；`VideoMemComp kv=6000_v2` 归档绑定 `dcc156c`、`kv=1950_v2 / kv=1000_v2` 绑定 `945dfe6`（已核实 `git diff dcc156c 945dfe6 -- research/visual_memory/eval_videomemcomp.py` 为空）；下述 13 题 P1/P2 为非盲标探索案例（其中 4 题为 `global_summary`、`603-2` 偏重音频）。

### 19A. 128f 统一版本控制复核（#72 / #73 / #74 / #76）
- **`native_videos` 与 `STC` 9 组 `945dfe6` 同版本复跑（预测差异 `0 / 96`）**：`Stream50`（47/96）、`Stream25`（44/96）、`Unif50`（46/96）、`Unif25`（42/96）、`STC gaussian@0.50`（49/96）、`STC dual_anchor@0.50`（48/96）、`STC gaussian@0.25`（42/96）、`STC dual_anchor@0.25`（41/96）与 `STC_PrunerOnly@0.25`（43/96）在 `945dfe6` 下与 Run 17/18 **逐题预测差异均为 `0 / 96`**，开发集上 `gaussian` 比 `dual_anchor` 多对 `1` 题、比例 `0.25 → 0.50` 多对 `7` 题的观察可复现，且全部补齐了同步分段计时与 `kept_per_tgrid` / `vit_encoded_tgrids` 轨迹。
  - 单次 96 题同步分段均值（`vit / sel / prefill` ms）：`STC gaussian@0.50` `222.5 / 21.9 / 209.2`（`fwd=455.2 ms`）、`STC dual_anchor@0.50` `222.6 / 18.1 / 209.2`（`fwd=451.5 ms`）、`STC gaussian@0.25` `225.2 / 22.5 / 112.7`（`fwd=362.1 ms`）、`STC dual_anchor@0.25` `222.1 / 17.9 / 115.7`（`fwd=357.4 ms`）、`STC_PrunerOnly@0.25` `409.8 / 23.0 / 112.4`（`fwd=546.9 ms`）。
- **`VideoMemComp` 三档 `_v2` 复核**：`kv=6000_v2`（`dcc156c`）`46/96`（`kept=2,191.8`, `fwd=880.8 ms`, `kv=125.99 MiB`, `peak=19,761.2 MiB`，`0` diff）；`kv=1950_v2`（`945dfe6`）**`46/96`**（`kept=1,948.2`, `fwd=887.7 ms`, `kv=112.67 MiB`, `peak=19,938.5 MiB`，较 `212ed36` 版 `47/96` 有 `2` 题预测变化：`822-1`、`856-1`）；`kv=1000_v2`（`945dfe6`）`46/96`（`kept=1,130.3`, `fwd=996.6 ms`, `kv=67.95 MiB`, `peak=18,287.5 MiB`，`0` diff）。

### 19B. 512f 同 `videos` 入口对照（`15,200` 视觉 token，32 长视频 / 96 题）

| 预算档位 / 模式 | Method / Setting | Correct / Total | Acc | Kept Vis. Tokens (均值) | `vit / sel / prefill` (ms, 同步) | Mean Forward (ms) | Mean Wall (ms) | KV (MiB) | Max Peak GPU (MiB) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| **`100%`** | `FullVideoNative` | 45 / 96 | 0.469 | `15,200.0` (`12,800–15,360`) | `1,663.0 / 0.0 / 1,822.5` | 3,490.0 | 4,232.0 | 837.38 | 22,350.4 |
| **`50%` 比例** | `StreamingZeroProbe @ 0.50` | 52 / 96 | 0.542 | `7,600.0` (`6,400–7,680`) | `1,630.2 / 189.0 / 840.4` | 2,664.4 | 3,411.6 | 421.76 | 20,671.2 |
| **`50%` 比例** | `UniformTemporalPruner @ 0.50` | 51 / 96 | 0.531 | `7,600.0` (`6,400–7,680`) | `1,653.0 / 1.5 / 840.5` | 2,499.8 | 3,253.4 | 421.76 | 20,671.2 |
| **`25%` 比例** | **`StreamingZeroProbe @ 0.25`** | **54 / 96** | **0.562** | `3,800.0` (`3,200–3,840`) | `1,621.2 / 164.7 / 426.7` | **2,216.9** | **2,948.4** | **213.95** | **19,831.7** |
| **`25%` 比例** | `UniformTemporalPruner @ 0.25` | 50 / 96 | 0.521 | `3,800.0` (`3,200–3,840`) | `1,621.1 / 1.1 / 427.1` | 2,053.5 | 2,791.5 | 213.95 | 19,834.3 |
| **`cap1900` 固定** | `StreamingZeroProbe --token-cap 1900` | 48 / 96 | 0.500 | `1,900.0` (全部精确 `1,900`) | `1,618.7 / 159.7 / 209.7` | 1,992.7 | 2,711.2 | 110.04 | 19,410.2 |
| **`cap1900` 固定** | `UniformTemporalPruner --token-cap 1900` | 48 / 96 | 0.500 | `1,900.0` (全部精确 `1,900`) | `1,651.8 / 0.9 / 210.6` | 1,867.6 | 2,590.6 | 110.04 | 19,412.0 |

- **512f 探索性发现（32 视频簇，非确认性结论）**：
  1. **长上下文压缩的探索观察**：512 帧下 `FullVideoNative`（`15,200` tok）为 `45/96`，`StreamingZeroProbe @ 0.25`（`3,800` tok）达到 `54/96`（`+9.4 pp`, 95% CI `[+0.0, +18.8]`, `McNemar 16/7 p=0.0931`, 置换 `p=0.1152`, **Holm `p=0.2304`**），较同 token 数 `Uniform @ 0.25`（`50/96`）高 `+4.2 pp`（`[-2.1, +11.5]`, `7/3`, `p=0.4019`）。该现象值得继续研究，但 `Holm p=0.2304` 仍属探索观察；且本组仅含 `Full`、我方与 `Uniform`，与顶会基线同 512f 预算的对比尚待补齐。
  2. **极端 `cap1900`（`12.5%`）下的现象**：固定 `1,900` token 时 `Streaming` 与 `Uniform` 均为 `48/96`（`+3.1 pp [-7.3, +13.5]` vs `Full`），已提取 `40 / 96` 预测分歧题（[512f 分歧清单](../../research/results/baselines_2026/failure_diagnosis_512f/DISAGREEMENT_CASES.md)）待进一步诊断。

### 19C. 128f 探索性失败归因（13 题 `P1+P2`）与下一步证据恢复实验

对 128 帧 `P1`（`6` 题）+ `P2`（`7` 题）共 13 道 `Full=OK` 而压缩方法答错的探索样本查看缩略图并标注 `evidence_frame_spans`（9 题局部、4 题 `global_summary`），用 `diagnose_failures.py score` 对 `_v2` 预测统计（[失败归因报告](../../research/results/baselines_2026/failure_diagnosis_128f/FAILURE_ATTRIBUTION.md)）：

| Method (`Full=OK` 错题数) | `Evidence Dropped` | `Evidence ViT-Cached` | `Retained Still Wrong` | `Global / Unannotated` | 规则口径说明（#78 / #79） |
|---|---:|---:|---:|---:|---|
| `Stream50` (2) | 0 | 0 | 2 | 0 | 证据 t-grid 留存 `54.4%–54.6%` token（仅证网格非空） |
| `Stream25` (6) | 0 | 0 | 5 | 1 | 证据 t-grid 留存 `19.2%–35.0%` token（未检查空间 patch） |
| `Unif25` (5) | 0 | 0 | 3 | 2 | 均匀保留 `25%` 仍错 |
| `STC_g50` (4) | 0 | 4 | 0 | 0 | 局部错题均触及未重编码 t-grid（`any` 缓存重叠规则，非因果证明） |
| `STC_g25` (11) | 0 | 7 | 0 | 4 | 同上，7/7 局部错题均触及至少 1 个缓存 t-grid |
| `STC_PrunerOnly@0.25` (8) | 0 | 0 | 6 | 2 | 关缓存后 `717-3 / 776-1 / 792-3 / 857-1` 改对，余 6 题局部网格非空仍错 |

- **候选假设与下一步验证顺序（修正原“决定性结论”，按 #78–#81 执行）**：
  1. **`kept_per_tgrid >= 1` 只能说明标注时间网格非空，不能证明关键文字/物体空间 patch 被保留**（例如 `850-1` 门牌、`845-3` 项链、`856-1` 哭闹画面）；同样，`STC` 的 `evidence_vit_cached` 仅是时间重叠覆盖规则，尚不能单独归因缓存致错。
  2. **下一步先做证据恢复干预实验（`run_evidence_restoration.py`）**：选取 7 道视觉定位清晰的局部错题（`850-1`、`845-3`、`856-1`、`850-3`、`646-2`、`621-2`、`857-1`），先导出保留/丢弃的空间 `(t, y, x)` 索引并在原帧上叠加核对关键区域是否被删；随后恢复被删证据 token（对比增量恢复、等预算替换、随机恢复对照）并固定剪枝索引单独开关 `STC-Cacher`，观察答案与正确答案 logit margin 是否改善。
  3. **消融准入条件（#81）**：仅当证据恢复实验证实“补回被删空间证据能稳定改善答案/选项分数”时，再进入严格三组单变量消融：① 硬丢弃（基线）→ ② 仅质心合并（无 `log w`）→ ③ 质心合并 + `log w`（列为近似方法，固定选择索引与逐题预算并记录注入位置与成本）。

---

## Run 20 · 128f 空间证据可视化与证据恢复干预实验（2026-12-07）

在提交 `1f0b6bb` 上运行 `scripts/run_evidence_restoration_autodl.sh`（7 道可明确视觉定位的 128f 局部错题：`850-1`、`845-3`、`856-1`、`850-3`、`646-2`、`621-2`、`857-1`；`FullVideoNative` 在 7 题全对），测试 4 个方法（`StreamingZeroProbe@0.25 / 0.50`、`STC@0.25`、`STC_PrunerOnly@0.25`），归档至 [evidence_restoration_128f](../../research/results/baselines_2026/evidence_restoration_128f/EVIDENCE_RESTORATION.md)：

### 20A. 空间叠加图核对（`[64, 6, 10]` post-merge 网格，每网格 `60` token）
- **`850-1`（`Streaming@0.25`，`f025 / f026`）**：红白 `GAYOSO` 门牌正文位于 `(y=1, x=2)` 与 `(y=1, x=5)`，两帧中该关键文字区域均被**标红丢弃**，绿框主要保留在周边绿色木门板与墙砖上。
- **`856-1`（`Streaming@0.25`，`f034`）**：车座中婴儿哭闹面部区域（`y=2..3, x=2..3`）**几乎整块被删**，仅右下角边缘 `(4, 4)` 沾到面部侧缘，车窗与顶棚保留较多。
- **`845-3`（`Streaming@0.25`，`f051`）**：颈部项链链身所在 `(y=3, x=3..5)` 有 3 个绿框保留，但下方吊坠与肩部交界被删。
- **`621-2`（`STC@0.25`，`f056`）**：幻灯片标题行（`Insulin Resistance and Alzheimer's Disease...`，`y=0, x=0..8`）仅零散保留 3 格，其余主体文字被删。

### 20B. 证据恢复与 `#79` 固定索引缓存开关汇总（相对各自 `baseline`）

| Method Spec | Intervention | Correct / 7 | Flips (`+ / -`) | GT Margin 改善 / 恶化 | Mean Δ GT Margin |
|---|---|---:|---:|---:|---:|
| `StreamingZeroProbe@0.25` | `baseline` | 3 / 7 | 0 / 0 | — | 0.000 |
| `StreamingZeroProbe@0.25` | `restore_additive` | 4 / 7 | **+1 / -0** | 5 / 2 | **+0.732** |
| `StreamingZeroProbe@0.25` | `restore_equal_budget` | 3 / 7 | +0 / -0 | 4 / 1 | **+0.839** |
| `StreamingZeroProbe@0.25` | `restore_random_control` | 3 / 7 | +0 / -0 | 3 / 3 | +0.036 |
| `StreamingZeroProbe@0.50` | `baseline` | 5 / 7 | 0 / 0 | — | 0.000 |
| `StreamingZeroProbe@0.50` | `restore_additive` | 5 / 7 | +1 / -1 | 5 / 1 | +0.321 |
| `StreamingZeroProbe@0.50` | `restore_equal_budget` | 5 / 7 | +0 / -0 | 5 / 0 | **+0.339** |
| `StreamingZeroProbe@0.50` | `restore_random_control` | 5 / 7 | +0 / -0 | 3 / 0 | +0.107 |
| `STC@0.25` | `baseline` | 1 / 7 | 0 / 0 | — | 0.000 |
| `STC@0.25` | `restore_additive` | 3 / 7 | **+2 / -0** | 7 / 0 | **+1.000** |
| `STC@0.25` | `restore_equal_budget` | 3 / 7 | **+2 / -0** | 6 / 0 | **+0.982** |
| `STC@0.25` | `restore_random_control` | 2 / 7 | +1 / -0 | 5 / 0 | +0.571 |
| `STC@0.25` | `stc_cache_off_fixed_prune` | 1 / 7 | **+0 / -0** | 6 / 1 | +0.339 |
| `STC_PrunerOnly@0.25` | `baseline` | 2 / 7 | 0 / 0 | — | 0.000 |
| `STC_PrunerOnly@0.25` | `restore_additive` | 4 / 7 | **+2 / -0** | 7 / 0 | **+0.911** |
| `STC_PrunerOnly@0.25` | `restore_equal_budget` | 3 / 7 | **+1 / -0** | 6 / 0 | **+1.036** |
| `STC_PrunerOnly@0.25` | `restore_random_control` | 3 / 7 | +1 / -0 | 2 / 1 | +0.214 |

### 20C. 复核口径修正（`#78–#84`）与下一步对照
1. **`#82` 随机对照与等预算干预口径修正**：Run 20 中的 `random_control` 仅做无淘汰并集（对应 `restore_additive` 长度，例如 `850-1` `Stream25` 为 `1,038` token，而 `baseline` 与 `equal_budget` 为 `960` token），且仅用单个 `seed=42`；因此原“严格原预算下稳定超越同长度随机对照”的说法不成立，仅能作探索观察。已在 `run_evidence_restoration.py` 补入**固定相同淘汰集合与替换数量的多随机种子等预算替换**（`restore_random_equal_budget`，5 个预注册种子 `42,101,202,303,404`）以及 `evidence_bboxes` **同时间网格非目标区域等预算对照**（`restore_same_tgrid_nontarget_equal_budget`），将在 `evidence_restoration_128f_v2` 复跑验证。
2. **`#83 / #84` 逐题观察收窄**：
   - `850-3` 在 `Streaming@0.25/0.50` `restore_additive` 下从 `D✗` 变为 `B✓`，但 GT Margin 恰为 **`0.00`**（最高分并列下的 argmax 规则命中，非严格偏好）；已在脚本中单列 `is_tie` 与 `flips_to_correct_strict`。
   - `845-3` 在恢复 `[49, 53]` 全部 `180` 个 token 后仍错（`-0.62 → -0.62`），仅说明该次局部恢复不足（可能涉及时间段/区域框边界、分辨率、等预算淘汰或更广上下文，暂不唯一归因于更长时序依赖）。
3. **`#79` `STC` 缓存与剪枝交互待补四格**：Run 20 仅在原剪枝索引下关闭缓存（`0` 题翻转，`+0.339` margin），而恢复干预仍使用缓存特征；已在 v2 脚本补齐 `缓存开/关 × 原索引/恢复索引` 四格（新增 `stc_cache_off_restored_equal_budget` 与 `stc_cache_off_restored_additive`）。
4. **下一步**：先运行 `scripts/run_evidence_restoration_autodl.sh` 完成 v2（带 `evidence_bboxes`、5 种子等预算随机对照与 `STC` 四格），若目标区域恢复持续优于随机及同网格非目标区域，再开展“硬丢弃 → 仅合并 → 合并加偏置”开发集消融。






---

## Run 21 · 128f 等预算多种子随机对照、空间区域框与 `STC` 2×2 复测（2026-12-07）

在提交 `983cd3c` 上运行 `scripts/run_evidence_restoration_autodl.sh`（归档于 [evidence_restoration_128f_v2](../../research/results/baselines_2026/evidence_restoration_128f_v2/EVIDENCE_RESTORATION.md)，6 题带青色目标框 `evidence_bboxes`，`850-3` 为三段全帧，5 个预注册随机种子 `[42, 101, 202, 303, 404]`）：

### 21A. 多种子等预算对照汇总（按合法等预算配对重算，修正 `#82`）

> 候选不足说明（`#82`）：在原始归档中，`646-2` 的 `restore_same_tgrid_nontarget_equal_budget` 因同时间网格非目标候选数不足（`Stream25`: `29 < 34`，`955 vs 960`；`STC25`: `36 < 54`，`942 vs 960`；`PrunerOnly25`: `34 < 56`，`938 vs 960`），共 15 次种子运行未保持严格等预算；下表已将这 3 组标为不可执行并仅统计合法等预算样本（5 题 / 6 题 / 7 题），全片随机 `restore_random_equal_budget` 全部 28×5=140 次均严格保持原预算。

| Method Spec | 对照类型 (`Target Ref`) | 合法题数 / 不可执行 | 对照均对 / 合法N | 对照 Mean Δ Margin | 目标 − 对照平均 Margin (`胜均值 / 胜全部5种子`) |
|---|---|---:|---:|---:|---|
| `StreamingZeroProbe@0.25` | `restore_random_equal_budget` (`eq`) | 7 / 0 | 2.80 / 7 | -0.039 | **`+0.664`** (`5/7` \| `3/7`) |
| `StreamingZeroProbe@0.25` | `restore_same_tgrid_nontarget_equal_budget` (`eq`) | 5 / 1 (`646-2`) | 2.00 / 5 | +0.155 | **`+0.720`** (`4/5` \| `3/5`) |
| `StreamingZeroProbe@0.50` | `restore_random_equal_budget` (`eq`) | 7 / 0 | 3.40 / 7 | -0.079 | `+0.239` (`3/7` \| `3/7`) |
| `StreamingZeroProbe@0.50` | `restore_same_tgrid_nontarget_equal_budget` (`eq`) | 6 / 0 | 3.00 / 6 | -0.017 | `+0.121` (`3/6` \| `2/6`) |
| `STC@0.25` | `restore_random_equal_budget` (`eq`) | 7 / 0 | 1.00 / 7 | +0.132 | **`+0.332`** (`7/7` \| `3/7`) |
| `STC@0.25` | `restore_same_tgrid_nontarget_equal_budget` (`eq`) | 5 / 1 (`646-2`) | 2.60 / 5 | +0.435 | `+0.140` (`4/5` \| `1/5`) |
| `STC_PrunerOnly@0.25` | `restore_random_equal_budget` (`eq`) | 7 / 0 | 3.20 / 7 | +0.043 | **`+0.368`** (`5/7` \| `2/7`) |
| `STC_PrunerOnly@0.25` | `restore_same_tgrid_nontarget_equal_budget` (`eq`) | 5 / 1 (`646-2`) | 3.00 / 5 | +0.080 | **`+0.445`** (`4/5` \| `3/5`) |

### 21B. `STC@0.25` 2×2 网格、并列检查与新旧漂移定位（`#79 / #83 / #85 / #86`）
- **`STC@0.25` 2×2 子集观察**：`(cache=on, base)` `1/7 (+0.000)`；`(cache=off, base)` `1/7 (+0.321, +0/-0)`；`(cache=on, eq)` `3/7 (+0.464, +2/-0)`；`(cache=off, eq)` `3/7 (+0.893, +2/-0, 6/7 margin 改善)`；`(cache=off, add)` `4/7 (+1.018, +3/-0)`。在本 7 题子集上四格均值交互差为 `0.893 - 0.321 - 0.464 = +0.108`（仍属子集观察，非总体叠加规律）。
- **严格翻转与并列（`#83`）**：`Streaming@0.25` `restore_additive` 在剔除并列后有 `+2/-0` 严格翻转（`856-1`, `850-3`），`restore_equal_budget` 仍为 `3/7`（`856-1` 仅达 `[TIE] +0.00`）；`Streaming@0.50` `restore_equal_budget` 在 `850-3` 取得 `+1/-0` 严格翻转（`-0.12→+0.38`）。
- **`#85` Run 20 → Run 21 baseline 漂移核查**：对照两轮原件发现，28/28 组 baseline logits 最大差 `0.625`、4 组预测改变（如 `Stream50` `850-1` `A→B`），`Full` logits 亦有微变，且 `StreamingZeroProbe` 保留索引 `kept_in_evidence_tgrids_tyx` 在多题变化 1–5 格；`run_evidence_restoration.py` 已补入 `input_ids_sha256`、`pixel_values_sha256`、`gpu_name` / `sdpa_backends` 记录与 `--drift-check-repeats` 复跑探针，待在 `850-1` 上完成 3 次同输入重复检验以定位是否来自非确定性/环境变化。
- **范围说明（`#86`）**：以上 5 种子只度量随机抽样波动而不增加独立视频数；合法配对显示“所选 7 题开发样本上平均 GT margin 差为正”（`Streaming@0.25` 对同网格非目标为 `+0.720`，`Stream50` 仅 `3/7` 与 `3/6` 胜均值），且空间框仅用于诊断、不可进入推理算法。待完成 `850-1` 漂移核查后，即按 `#81` 开展全开发集 **“硬丢弃 → 仅合并 → 合并加偏置”** 三组单变量消融。

### 21C. `#85` `850-1` 同输入 3 次重复性核查闭环（2026-12-07）
- 在提交 `3f77a22`（`NVIDIA RTX 6000D`、`torch 2.12.1+cu130`、`transformers 5.24.1`、`CUDA 13.0`、`bfloat16`、`sdpa`，`flash/mem_efficient/math` 均启用）对 `850-1` 执行 `DRIFT_CHECK_REPEATS=3`：
  - `vit_feature_hashes_unique = 1`、`full_max_abs_logit_diff = 0.0`（`A✓`, `+0.375`）。
  - 4 个方法（`StreamingZeroProbe@0.25 / 0.50`、`STC@0.25`、`STC_PrunerOnly@0.25`）`selector_deterministic = true` 且 `fixed_index_max_abs_logit_diff = 0.0`。
  - 且 `StreamingZeroProbe@0.50` 复测 logits（`A: 26.125, B: 26.125, C: 24.0, D: 23.0`）与 Run 20 原件**逐位完全一致**。
- **结论**：850-1在本次环境的三次重复中未观察到漂移（探针原件已归档至 [drift_check_850_1](../../research/results/baselines_2026/drift_check_850_1/drift_check.json)）；Run 20与Run 21的历史差异原因尚未唯一定位，跨实例/环境差异仍为候选解释（`eval_native_videos.py` 与 `run_evidence_restoration.py` 后续均记录 `gpu_name` 以对齐环境）。第85项完成单题重复性检查并已归档原件，正式进入 `#81` 开发集 **“硬丢弃 → 仅合并 → 合并加偏置”** 三组单变量消融。

---

## Run 22 · `#81` 128f 三组单变量合并与近似 `log(w)` 偏置消融（2026-12-07）

在提交 `3804921`（`NVIDIA RTX 6000D`、`bfloat16`、`attn_impl=sdpa`、`merge_threshold=0.5`）上运行 `scripts/run_merge_ablation_autodl.sh`（`RUN_128F=1`），在既有 32 个长视频 / 96 题（`videomme_unseen_long32_128f.jsonl`，`manifest_sha256=7b32d713eeb2`，128 帧）同一 `videos` 入口上执行 `StreamingZeroProbe` 两档预算（`0.25` 与 `0.50`）的三组单变量消融，产物已解压归档至 [merge_ablation_128f](../../research/results/baselines_2026/merge_ablation_128f/PAIRED_LOGW_VS_ALL_025.md)：

- **实现口径与 `#81` 近似性说明**：
  - 同时间网格内（`t_grid_merge=64`）将每个被淘汰视觉 token 映射到余弦相似度最高的同网格保留锚点，仅当 `best_sim >= 0.5` 时按 `1 + cnt` 做等权质心合并，**保留原锚点的 mRoPE `position_ids`**（非完全等价于相同 key 重复）；
  - `merge_with_logw` 在入 LLM 前通过 `build_4d_causal_logw_attention_mask_torch` 构造 `(1, 1, L, L)` 4D 因果 + 视觉列 `+log(w_k)` 加法注意力偏置掩码，传入 `language_model` 全部 **28 层** SDPA 计算（属近似补偿方法，当前未注入 `FlashAttention-2`）；
  - **独立核销通过**：全部 6 组 `predictions.jsonl` 均为精确 `96` 行、32 唯一 `video_id`、标答与重算正误 100% 一致、`non_finite_count = 0`，且与各自 `summary.json` 零误差对账；同一预算下三臂的逐题 `kept_vis_tokens` 与 `kept_per_tgrid` **100% 完全一致**；且 `hard_drop_025` / `hard_drop_050` 与 Run 19 `native_videos_long32_128f_v2` 对应基线逐题预测与 logits 最大绝对差均为 **`0.000000`**。

### 22A. 128f 三组单变量消融汇总表

| 预算档位 | `merge_mode` | Correct / Total | Acc | Kept / Orig Vis. Tokens | Merged Dropped (`占比`) | Mean / Max `w` | `vit / sel / merge / prefill` (ms, 同步) | Mean Forward (ms) | Mean Wall (ms) | KV (MiB) | Max Peak GPU (MiB) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`0.25`** | `hard_drop` | 44 / 96 | 0.458 | `950.0` / `3,800.0` | `0.0` (`0.0%`) | `1.00` / `1` | `392.2 / 43.1 / 0.0 / 113.0` | 550.23 | 691.71 | 58.09 | 17,972.5 |
| **`0.25`** | `merge_only` | 44 / 96 | 0.458 | `950.0` / `3,800.0` | `1,804.3` (`63.3%`) | `2.90` / `60` | `394.4 / 44.0 / 23.4 / 113.0` | 576.73 | 721.94 | 58.09 | **17,970.7** |
| **`0.25`** | **`merge_with_logw`** | **46 / 96** | **0.479** | `950.0` / `3,800.0` | `1,804.3` (`63.3%`) | `2.90` / `60` | `388.5 / 45.2 / 24.4 / 118.5` | 578.47 | 716.99 | 58.09 | 17,978.5 |
| **`0.50`** | `hard_drop` | **47 / 96** | **0.490** | `1,900.0` / `3,800.0` | `0.0` (`0.0%`) | `1.00` / `1` | `384.3 / 40.0 / 0.0 / 209.1` | 635.32 | 778.04 | 110.04 | **19,119.3** |
| **`0.50`** | `merge_only` | 44 / 96 | 0.458 | `1,900.0` / `3,800.0` | `1,509.8` (`79.5%`) | `1.79` / `60` | `388.6 / 40.2 / 23.8 / 208.9` | 663.42 | 802.74 | 110.04 | 19,126.5 |
| **`0.50`** | **`merge_with_logw`** | **47 / 96** | **0.490** | `1,900.0` / `3,800.0` | `1,509.8` (`79.5%`) | `1.79` / `60` | `440.0* / 43.5 / 26.2 / 230.4` | 742.03 | 888.22 | 110.04 | 19,124.1 |

> *单次运行耗时注：`merge_with_logw_050` 的 `vit_ms` 中位数 `P50 = 377.25 ms`（与其余 5 组 `P50 = 369.51–379.01 ms` 同量级），均值偏高（`440.0 ms`）来自单轮跑批中个别题的 GPU 调度抖动；纯 4D SDPA 掩码带来的 `prefill_ms` 开销实测为 `@0.25` `+5.5 ms`（`113.0 → 118.5 ms`）、`@0.50` `+21.3 ms`（`209.1 → 230.4 ms`），`merge_ms` 均值为 `23.4–26.2 ms`，KV 与峰值显存几乎零增加（`< 8 MiB`）。*

### 22B. 32 视频簇配对统计与逐题翻转明细

- **配对统计汇总（`compare_runs.py`，未作全局跨表校正的探索性结果）**：
  - **`@ 0.25`**（[PAIRED_LOGW_VS_ALL_025.md](../../research/results/baselines_2026/merge_ablation_128f/PAIRED_LOGW_VS_ALL_025.md) / [PAIRED_MERGE_VS_HARD_025.md](../../research/results/baselines_2026/merge_ablation_128f/PAIRED_MERGE_VS_HARD_025.md)）：
    - `merge_only` vs `hard_drop`：`44 vs 44`（`+0.0 pp`, 95% CI `[-4.2, +4.2]`, Perm `p=1.0000`, McNemar `2/2, p=1.0000`）；
    - `merge_with_logw` vs `merge_only`：`46 vs 44`（**`+2.1 pp`**, 95% CI `[-2.1, +6.2]`, Perm `p=0.6136`, Holm `p=1.0000`, McNemar `3/1, p=0.6250`）；
    - `merge_with_logw` vs `hard_drop`：`46 vs 44`（**`+2.1 pp`**, 95% CI `[-3.1, +7.3]`, Perm `p=0.6951`, Holm `p=1.0000`, McNemar `4/2, p=0.6875`）；
    - `merge_with_logw @ 0.25` vs `FullVideoNative`（`47/96`）：`-1.0 pp`（`[-6.2, +4.2]`, `p=1.0000`, `4/5`）。
  - **`@ 0.50`**（[PAIRED_LOGW_VS_ALL_050.md](../../research/results/baselines_2026/merge_ablation_128f/PAIRED_LOGW_VS_ALL_050.md) / [PAIRED_MERGE_VS_HARD_050.md](../../research/results/baselines_2026/merge_ablation_128f/PAIRED_MERGE_VS_HARD_050.md)）：
    - `merge_only` vs `hard_drop`：`44 vs 47`（`-3.1 pp`, 95% CI `[-7.3, +0.0]`, Perm `p=0.2515`, Holm `p=0.2515`, McNemar `0/3, p=0.2500`）；
    - `merge_with_logw` vs `merge_only`：`47 vs 44`（**`+3.1 pp`**, 95% CI `[+0.0, +6.3]`, Perm `p=0.2464`, Holm `p=0.7391`, McNemar `4/1, p=0.3750`）；
    - `merge_with_logw` vs `hard_drop`：`47 vs 47`（`+0.0 pp`, 95% CI `[-4.2, +4.2]`, Perm `p=1.0000`, Holm `p=1.0000`, McNemar `4/4, p=1.0000`）。

- **逐题翻转与 7 道诊断题观察**：
  - **`@ 0.25`**：
    - `hard_drop → merge_only`：`0→1` 2 题（`603-2 +0.500`、`831-2 +0.125`），`1→0` 2 题（`646-2 -0.875`、`884-3 -0.125`），均值 `Δ GT margin = +0.051`；
    - `merge_only → merge_with_logw`：`0→1` 3 题（`646-2 +0.250`、`850-3 +0.375`、`856-3 +0.375`），`1→0` 1 题（`815-1 -0.375`），均值 `Δ GT margin = +0.090`；
    - `hard_drop → merge_with_logw`：`0→1` 4 题（`603-2`、`831-2`、`850-3`、`856-3`），`1→0` 2 题（`815-1`、`884-3`），均值 `Δ GT margin = +0.141`。
  - **`@ 0.50`**：
    - `hard_drop → merge_only`：`0→1` 0 题，`1→0` 3 题（`780-3 -0.875`、`792-1 -0.125`、`850-1 -0.125`），均值 `Δ GT margin = +0.037`；
    - `merge_only → merge_with_logw`：`0→1` 4 题（`646-3 +0.250`、`815-1 +0.125`、`850-3 +0.125`、`856-3 +0.125`），`1→0` 1 题（`646-2 -0.375`），均值 `Δ GT margin = -0.010`；
    - 诊断 7 题中，`850-3` 在 `@0.25` 与 `@0.50` 下均仅在 `merge_with_logw` 翻对（`D→B`，并列 `margin = +0.000`）；`850-1` 在 `@0.50` 下因 `merge_only` 掉错（`A→B, -0.125`）且未在 `logw` 恢复；`646-2` 在 `@0.25` 下 `merge_only` 掉错后被 `logw` 救回（`A→C`），但在 `@0.50` 下反而在 `logw` 翻错（`C→A, m=0.000`）。

### 22C. 机制解读与下一步决策

1. **三组对照分离出了显著的模式差异（仍属 32 视频开发集探索观察，Holm `p >= 0.2515`）**：不加注意力偏置的纯质心合并（`merge_only`）在 `@0.25` 仅与硬丢弃持平（`44 vs 44`）、在 `@0.50` 反而净掉 3 题（`47 → 44`）；加入 `+log(w_k)` 偏置后（`merge_with_logw`），在 `@0.50` 追回掉分（`44 → 47` 持平硬丢弃）并在 `@0.25` 净升 2 题至 `46/96`（与 `FullVideoNative 47/96` 仅差 1 题，且追平 `VideoMemComp kv=1000` 的 `46/96` 但视觉 token 更少 `950 vs 1,130.3`、前向快 `1.77×`：`578.5 vs 1,025.1 ms`）。
2. **`threshold = 0.5` 存在过度合并嫌疑**：在当前 `0.5` 阈值下，`@0.25` 有 **`63.3%`** 被删 token（`1,804.3 / 2,850`）被并入锚点，`@0.50` 甚至有 **`79.5%`** 被删 token（`1,509.8 / 1,900`）被合并，且两档最大单锚点权重均达到整网格上限 **`max_w = 60`**（如 `850-1 / 850-3`）；过低阈值把语义差异较大的背景/邻近 patch 强行平均，可能是 `merge_only @ 0.50` 掉 3 题（`0→1: 0, 1→0: 3`）的直接原因之一。
3. **下一步实验建议**：
   - 在 `128f` 开发集上对 `merge_threshold` 做高阈值小扫描（如 `0.75 / 0.85`，检验减少异质合并后 `merge_with_logw` 能否在 `@0.25 / @0.50` 上进一步扩大相对 `hard_drop` 的净增益）；
   - 并运行 `RUN_128F=0 RUN_512F=1 bash scripts/run_merge_ablation_autodl.sh`，在长序列瓶颈更明显的 `512f`（`cap1900` 与 `0.25`）检验单变量合并与 `+log(w)` 偏置的增益。

### 22D. `128f` 高阈值敏感性扫描（`threshold = 0.75 / 0.85`，同机对照）

在同一 `NVIDIA RTX 6000D` 与提交 `3804921` 上补跑 `merge_threshold ∈ {0.75, 0.85}` × `{0.25, 0.50}` × `{merge_only, merge_with_logw}` 共 8 组并复用同机 `hard_drop` 基线，产物归档于 [merge_ablation_128f_th_sweep](../../research/results/baselines_2026/merge_ablation_128f_th_sweep/th_075/PAIRED_LOGW_VS_ALL_025.md)。全部 8 组均通过 96 题 / 32 视频清单对账、`non_finite_count = 0`、`summary.json` 零误差复算，且逐题 `kept_per_tgrid` 与 `hard_drop` **100% 完全一致**：

| 预算 | `merge_threshold` | `merge_mode` | Correct / 96 | Acc | Merged Dropped (`占比`) | Mean / Max `w` | `merge / prefill` (ms) | Mean Forward (ms) | vs `hard_drop` (`ΔAcc`, `n10/n01`, `Mean ΔMargin`) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `0.25` | `—` | `hard_drop` | 44 / 96 | 0.458 | `0.0` (`0.0%`) | `1.00 / 1` | `0.0 / 113.0` | 550.23 | `—` |
| `0.25` | `0.50` | `merge_only` | 44 / 96 | 0.458 | `1,804.3` (`63.3%`) | `2.90 / 60` | `23.4 / 113.0` | 576.73 | `+0.0 pp` (`2/2`, `+0.051`) |
| `0.25` | `0.50` | **`merge_with_logw`** | **46 / 96** | **0.479** | `1,804.3` (`63.3%`) | `2.90 / 60` | `24.4 / 118.5` | 578.47 | **`+2.1 pp`** (`4/2`, `p=0.6951`, **`+0.141`**) |
| `0.25` | `0.75` | `merge_only` | 45 / 96 | 0.469 | `278.6` (`9.8%`) | `1.29 / 60` | `27.9 / 113.4` | 641.24 | `+1.0 pp` (`1/0`, `+0.029`) |
| `0.25` | `0.75` | `merge_with_logw` | 43 / 96 | 0.448 | `278.6` (`9.8%`) | `1.29 / 60` | `26.7 / 119.1` | 635.92 | `-1.0 pp` (`0/1`, `+0.004`) |
| `0.25` | `0.85` | `merge_only` | 44 / 96 | 0.458 | `37.8` (`1.3%`) | `1.04 / 60` | `20.7 / 113.2` | 627.07 | `+0.0 pp` (`0/0`, `+0.008`) |
| `0.25` | `0.85` | `merge_with_logw` | 44 / 96 | 0.458 | `37.8` (`1.3%`) | `1.04 / 60` | `21.0 / 119.1` | 635.33 | `+0.0 pp` (`0/0`, `-0.001`) |
| `0.50` | `—` | `hard_drop` | **47 / 96** | **0.490** | `0.0` (`0.0%`) | `1.00 / 1` | `0.0 / 209.1` | 635.32 | `—` |
| `0.50` | `0.50` | `merge_only` | 44 / 96 | 0.458 | `1,509.8` (`79.5%`) | `1.79 / 60` | `23.8 / 208.9` | 663.42 | `-3.1 pp` (`0/3`, `+0.037`) |
| `0.50` | `0.50` | `merge_with_logw` | **47 / 96** | **0.490** | `1,509.8` (`79.5%`) | `1.79 / 60` | `26.2 / 230.4` | 742.03 | `+0.0 pp` (`4/4`, `+0.026`) |
| `0.50` | `0.75` | `merge_only` | 45 / 96 | 0.469 | `423.9` (`22.3%`) | `1.22 / 60` | `27.1 / 210.0` | 716.28 | `-2.1 pp` (`0/2`, `+0.004`) |
| `0.50` | `0.75` | `merge_with_logw` | **47 / 96** | **0.490** | `423.9` (`22.3%`) | `1.22 / 60` | `27.7 / 231.1` | 742.80 | `+0.0 pp` (`2/2`, `+0.009`) |
| `0.50` | `0.85` | `merge_only` | 45 / 96 | 0.469 | `65.1` (`3.4%`) | `1.03 / 60` | `23.0 / 210.0` | 721.81 | `-2.1 pp` (`0/2`, `-0.005`) |
| `0.50` | `0.85` | `merge_with_logw` | **47 / 96** | **0.490** | `65.1` (`3.4%`) | `1.03 / 60` | `23.5 / 231.0` | 743.41 | `+0.0 pp` (`2/2`, `-0.009`) |

- **阈值敏感性关键结论（32 视频开发集探索观察）**：
  1. **高阈值导致合并率塌缩，未改善 `0.50` 掉分且削弱 `0.25` 增益**：在 `Qwen2.5-VL` post-ViT 特征空间中，阈值从 `0.50` 提至 `0.75 / 0.85` 时，`@0.25` 合并率从 `63.3%` 骤降至 **`9.8%` / `1.3%`**（`@0.50` 从 `79.5%` 降至 **`22.3%` / `3.4%`**），但极少数静态背景块的 `max_w = 60` 仍触发，且 `0.50` 档边界微差题（`850-1` `margin=+0.000`、`792-1` `margin=+0.125`）在 `merge_only` 下仍翻错（`45/96`）；同时在 `@0.25` 下，`th=0.75` 反而使 `merge_with_logw` 跌至 `43/96`（`Holm p=1.0`），`th=0.85` 退化到与 `hard_drop` 几乎无异（`44/96`, 仅 1 题预测选项变化）。
  2. **方法边界与对方案 B（`512f`）的决策建议**：`th=0.50` 是当前三档中唯一在 `@0.25` 出现正增益信号（`44 → 46/96`, `mean Δmargin = +0.141`）的设定，但高阈值测试表明仅靠收紧合并阈值无法让同网格合并稳定超越 `hard_drop`（在 `0.50` 档三档阈值均严格持平 `47/96`）。因此，不建议整套跑满 `512f`（含 `0.25` 的 3,800-token 4D 掩码高开销组）；若做 `512f` 检验，仅在更极端压缩档 **`cap1900`（`12.5%`）+ `th=0.50`** 做定向验证，随后应转向改进**选择阶段本身**（如结合 Run 20/21 发现：防止局部细节/文本高异质 patch 在首轮即被流式选择器淘汰，或探索任务相关先验/动态重定位）。

### 22E. `512f cap1900`（`12.5%` 极端压缩，`threshold = 0.50`）三组单变量消融（B-lite）

按 22D 决策在同一 `NVIDIA RTX 6000D` 与提交 `3804921` 上执行 512 帧 `cap1900`（`256` 个时间网格、原始均值 `15,200.0` 视觉 token 固定压缩至 `1,900.0`，实际留存 `12.52%`，`merge_threshold=0.5`）三组单变量消融，产物归档于 [merge_ablation_512f_cap1900](../../research/results/baselines_2026/merge_ablation_512f_cap1900/PAIRED_LOGW_VS_ALL_cap1900.md)。全部 3 组通过 96 题 / 32 视频清单核销、`non_finite_count = 0`、全部 96 题 `kept_vis_tokens = 1,900` 且三臂逐题 `kept_per_tgrid` **100% 一致**；其中 `hard_drop_cap1900` 与 Run 19 `native_videos_long32_512f/streaming_cap1900` 逐题预测与 logits 最大绝对差为 **`0.000000`**：

| Method (`512f`, 32 视频 / 96 题) | Correct / 96 | Acc | Kept / Orig Vis. Tokens (`保留率`) | Merged Dropped (`占比`) | Mean / Max `w` | `vit / sel / merge / prefill` (ms) | Mean Forward (ms) | Mean Wall (ms) | KV (MiB) | Max Peak GPU (MiB) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `FullVideoNative` (Run 19 同入口参考) | 45 / 96 | 0.469 | `15,200.0` / `15,200.0` (`100.0%`) | `—` | `—` | `1,663.0 / 0.0 / — / 1,822.5` | 3,490.00 | 4,232.00 | 837.38 | 22,350.4 |
| `hard_drop_cap1900` | 48 / 96 | 0.500 | `1,900.0` / `15,200.0` (`12.52%`) | `0.0` (`0.0%`) | `1.00 / 1` | `1,912.4 / 210.8 / 0.0 / 210.5` | **2,339.34** | **3,054.61** | **110.04** | 19,410.2 |
| `merge_only_cap1900` | 49 / 96 | 0.510 | `1,900.0` / `15,200.0` (`12.52%`) | `5,240.2` (`39.4%`) | `3.76 / 60` | `1,914.4 / 209.0 / 102.1 / 210.5` | 2,441.66 | 3,154.23 | **110.04** | 19,410.0 |
| **`merge_with_logw_cap1900`** | **50 / 96** | **0.521** | `1,900.0` / `15,200.0` (`12.52%`) | `5,240.2` (`39.4%`) | `3.76 / 60` | `1,892.3 / 206.2 / 101.6 / 232.7` | 2,438.70 | 3,147.29 | **110.04** | **19,409.1** |

- **32 视频簇配对与逐题翻转观察（[PAIRED_LOGW_VS_ALL_cap1900.md](../../research/results/baselines_2026/merge_ablation_512f_cap1900/PAIRED_LOGW_VS_ALL_cap1900.md) / [PAIRED_MERGE_VS_HARD_cap1900.md](../../research/results/baselines_2026/merge_ablation_512f_cap1900/PAIRED_MERGE_VS_HARD_cap1900.md)）**：
  - `merge_only` vs `hard_drop`：`49 vs 48`（`+1.0 pp`, 95% CI `[-3.1, +5.2]`, Perm `p=1.0000`, McNemar `3/2, p=1.0000`；`0→1`: `779-3, 858-3, 883-2`, `1→0`: `603-2, 780-3`, 均值 `Δ GT margin = +0.081`）；
  - `merge_with_logw` vs `merge_only`：`50 vs 49`（`+1.0 pp`, 95% CI `[-4.2, +7.3]`, Perm `p=1.0000`, Holm `p=1.0000`, McNemar `4/3, p=1.0000`；`0→1`: `700-3, 856-1, 856-3, 884-1`, `1→0`: `621-2, 648-2, 779-3`, 均值 `Δ GT margin = +0.066`）；
  - `merge_with_logw` vs `hard_drop`：`50 vs 48`（**`+2.1 pp`**, 95% CI `[-4.2, +9.4]`, Perm `p=0.7829`, Holm `p=1.0000`, McNemar `6/4, p=0.7539`；总计 `17` 题选项变化，均值 **`Δ GT margin = +0.147`**, 中位数 `+0.125`）；
  - `merge_with_logw` vs `512f FullVideoNative`：`50 vs 45`（**`+5.2 pp`**, 95% CI `[-3.1, +12.5]`, Perm `p=0.3115`, Holm `p=0.9344`, McNemar `13/8, p=0.3833`，以 `12.5%` 视觉 token 和 `13.1%` KV 体积取得最高点估计）。
- **Run 22 综合研判（跨 `128f` 与 `512f` 的压缩率梯度）**：
  1. 在 `threshold = 0.50` 下，三个输入与预算配置呈现以下观察（帧数同时改变，保留率贡献尚未单独识别）：`50%` 保留（`128f`）为 `47 → 44 → 47`（`+0.0 pp`）；`25%` 保留（`128f`）为 `44 → 44 → 46`（`+2.1 pp`, `Δmargin = +0.141`）；`12.5%` 保留（`512f cap1900`）单调爬坡 **`48 → 49 → 50`**（`+2.1 pp`, `Δmargin = +0.147`），且在 `512f cap1900` 几乎不增加峰值显存（`19,409.1 vs 19,410.2 MiB`）、KV 严格不变（`110.04 MiB`），4D SDPA 掩码带来的 `prefill_ms` 增量仅 **`+22.2 ms`**（`merge_ms = 101.6 ms` 包含逐网格循环、CUDA同步与动态索引开销，具体占比和优化后耗时待profiler实测）。
  2. 但同时须保持审慎：所有 32 开发视频上的单因子配对检验置信区间均跨零（`Holm p >= 0.2515`），且在更重细节的题（如 `621-2` `-2.625`、`780-3` `-1.500`）上合并与偏置仍会带来双向置换（`6/4`）。综合 Run 20/21/22，**同网格合并 + `+log(w)` 可作为低保留率（`≤25%`）下的轻量补偿组件，但主战场应回到“让选择器少丢关键小目标/异质证据”本身**。

---

## Run 23-Prep · Step 1 本地退化题与 2D 空间覆盖诊断（2026-12-07）

基于 Run 22 全量归档、Run 21 [spatial_indices.jsonl](../../research/results/baselines_2026/evidence_restoration_128f_v2/spatial_indices.jsonl) 及 [run_probes.py](../../research/visual_memory/run_probes.py) 完成零 GPU 诊断，为 Step 2A（`2×2` 网格内空间覆盖约束）提供基线基数：

1. **Run 22 关键退化与时间分配失衡**：
   - `621-2`（`512f cap1900` 跌 `-2.625`：`HD B[+2.38] → MO B[+2.50] → LW A[-0.25]`）：`256` 个时间网格中有 **`103` 个（40.2%）仅剩 `1` 个 token**，`merge_only` 尚对，错误发生于 `+log(w)` 阶段（`max_w = 29` 放大了背景/高权锚点）；
   - `780-3`（全局主旨题，两档均错：`128f@0.50` `HD C[+0.50] → MO A[-0.38] → LW A[-1.38]`；`512f` `HD C[+0.12] → MO A[-0.88] → LW A[-1.38]`）：在 `merge_only` 阶段即已翻错，异质 patch 等权平均直接污染了全局表征；
   - `648-2` / `603-2`（`512f cap1900` 退化）：`648-2` 有 `66` 个网格仅剩 `1` token 且 `max_w = 60`；全 96 题在 `512f cap1900` 下共有 **`13.6%`（`3,342 / 24,576`）的时间网格仅剩 `1` 个 token、`29.0%` `≤3` 个**。
2. **2D 空间扎堆与空洞实证（7 题 39 个证据网格，`6×10` 网格 = `15` 个 `2×2` 块）**：
   - 在 `128f @ 0.25` 下，保留 token 中 **`26.9%–52.6%`（合计 `41.6%`、`255 / 613`）扎堆在同一 `2×2` 块内**，导致证据网格平均空出 **`30.0%–49.6%`** 的 `2×2` 空间块（如 `850-1` 空出 `30.0%`、`856-1` 空出 `46.7%`、`621-2` 空出 `41.7%`）。
3. **源码级光栅顺序行偏置（记录但不混入 Step 2A）**：
   - `run_probes.py` 中 `use_intra_frame_dedup` 使用下三角因果掩码 `tril(..., diagonal=-1)` 按左上→右下行优先顺序去重，使顶部行系统性高分、底部行与最右列被系统性压低（7 题 39 个证据网格 `@0.25` 汇总留存：`y = 0..5` 为 `125, 127, 118, 104, 83, 56`，`x = 9` 仅 `24`）。为保证单变量归因，Step 2A 仅开启 `2×2` 网格内空间覆盖约束，暂不改动去重方向与其余评分项。

---

## Run 23 · Step 2A 网格内 `2×2` 空间覆盖选择器单变量消融（`128f @ 0.25`，2026-12-07）

在提交 `70685ba`（`NVIDIA RTX 6000D`、`bfloat16`、`attn_impl=sdpa`、`merge_mode=hard_drop`）上运行 `scripts/run_spatial_selector_autodl.sh`（`RUN_128F=1`），在 32 个开发长视频 / 96 题（`videomme_unseen_long32_128f.jsonl`）同入口比较原 `StreamingZeroProbe`（`spatial_block_size=0`）、`StreamingZeroProbe_spatial2x2`（`spatial_block_size=2`）与 `UniformTemporalPruner`；产物归档于 [spatial_selector_128f_025](../../research/results/baselines_2026/spatial_selector_128f_025/PAIRED_SPATIAL_VS_ALL_025.md)。全部 3 组通过 96 题 / 32 视频清单核销、`non_finite_count = 0`、`summary.json` 零误差复算与逐题等预算对齐，且 `baseline_025` 与 Run 22 `hard_drop_025` 预测与 logits 最大绝对差为 **`0.000000`**：

| Method (`128f @ 0.25`, 96 题) | Correct / 96 | Acc | Kept / Orig Vis. Tokens | `vit / sel / prefill` (ms) | Mean Forward (ms) | Mean Wall (ms) | KV (MiB) | Max Peak GPU (MiB) | `kept_per_tgrid` (`min / med / max`, `<=3`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `FullVideoNative` (Run 18 参考) | 47 / 96 | 0.490 | `3,800.0` / `3,800.0` | `404.3 / 0.0 / 428.7` | 834.55 | 999.75 | 213.95 | 21,422.0 | `50 / 60 / 60`, `0.0%` |
| `UniformTemporalPruner` | 42 / 96 | 0.438 | `950.0` / `3,800.0` | `367.6 / 0.7 / 114.4` | **484.32** | **617.77** | **58.09** | 18,354.1 | `12 / 15.0 / 15`, `0.0%` |
| `StreamingZeroProbe` (`block=0`) | 44 / 96 | 0.458 | `950.0` / `3,800.0` | `375.1 / 42.5 / 112.9` | 532.06 | 662.88 | **58.09** | **17,972.5** | `1 / 14.0 / 52`, `5.1%` |
| **`StreamingZeroProbe_spatial2x2`** | **46 / 96** | **0.479** | `950.0` / `3,800.0` | `374.0 / 53.3 / 112.8` | 541.79 | 672.56 | **58.09** | 18,348.1 | `4 / 15.0 / 15`, `0.0%` |

- **32 视频簇配对与逐题翻转（[PAIRED_SPATIAL_VS_ALL_025.md](../../research/results/baselines_2026/spatial_selector_128f_025/PAIRED_SPATIAL_VS_ALL_025.md)）**：
  - `spatial2x2` vs `StreamingZeroProbe`：`46 vs 44`（**`+2.1 pp`**, 95% CI `[-3.1, +7.3]`, Perm `p=0.6934`, Holm `p=1.0000`, McNemar `4/2, p=0.6875`；`10` 题选项变化，均值 `Δ GT margin = +0.044`）：`0→1` 4 题（`603-2 +0.375`, `845-3 +0.625`, `850-3 +0.875`, `884-2 +0.125`），`1→0` 2 题（`788-1 -1.375`, `815-1 -0.500`）。
  - `spatial2x2` vs `UniformTemporalPruner`：`46 vs 42`（**`+4.2 pp`**, 95% CI `[-1.0, +9.4]`, Perm `p=0.2236`, Holm `p=0.6707`, McNemar `7/3, p=0.3438`）；vs `FullVideoNative`：`46 vs 47`（`-1.0 pp`, `[-6.2, +4.2]`, `p=1.0000`）。
  - **7 道诊断题表现**：`845-3`（`D→C✓, -0.625→+0.000`）与 `850-3`（`D→B✓, -0.375→+0.500`）直接翻对，且 `856-1`（`-0.750→-0.250`）、`646-2`（`+0.875→+1.750`）、`621-2`（`+0.750→+1.875`）GT margin 明显改善；仅 `850-1` 仍错（`-0.625→-0.875`）。
- **关键结构观察与 Step 3 决策（`512f cap1900`）**：
  - 本档（`128f @ 0.25`）`64` 网格 × `15` 个 `2×2` 块恰为 `960` 个代表点（约等于 `0.25` 预算），故 `spatial2x2` 实际在每网格保底了每块 1 个代表点（`med=max=15`）同时消除极少帧饥饿（`<=3` 从 `5.1%` 降至 `0.0%`），且未引入额外合并与 4D 掩码开销（纯前向仅增加 `+9.7 ms` 选择耗时、不增 KV）。
  - 而在 **Step 3（`512f cap1900`）** 中，`256` 网格 × `15` 块 = `3,840` 个代表点 **大于** `1,900` 预算，此时既能测试长序列迁移性，又能把“仅限 `≤1` token/块”与“时序择帧（均留 `7.4/15` 块）”置于真实竞争预算下检验，按计划执行 `RUN_128F=0 RUN_512F=1 bash scripts/run_spatial_selector_autodl.sh`。

### 23B. Step 3 `512f cap1900` 长度迁移检验（2026-12-07）

在提交 `70685ba`（`NVIDIA RTX 6000D`、`bfloat16`、`attn_impl=sdpa`、`merge_mode=hard_drop`、`token_cap=1900`）上运行 `RUN_128F=0 RUN_512F=1 bash scripts/run_spatial_selector_autodl.sh`，归档于 [spatial_selector_512f_cap1900](../../research/results/baselines_2026/spatial_selector_512f_cap1900/PAIRED_SPATIAL_VS_ALL_cap1900.md)。全部 3 组通过 96 题 / 32 视频清单核销、`non_finite_count = 0`、全部 96 题精确保留 `1,900` token、`summary.json` 零误差复算，且 `baseline_cap1900` 与 Run 22E `hard_drop_cap1900` 逐题预测与 logits 最大绝对差为 **`0.000000`**：

| Method (`512f cap1900`, 96 题) | Correct / 96 | Acc | Kept / Orig Vis. Tokens | `vit / sel / prefill` (ms) | Mean Forward (ms) | Mean Wall (ms) | KV (MiB) | Max Peak GPU (MiB) | `kept_per_tgrid` (`min / med / max`, `==1`, `<=3`, `>=15`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `FullVideoNative` (Run 19 参考) | 45 / 96 | 0.469 | `15,200.0` / `15,200.0` | `1,663.0 / 0.0 / 1,822.5` | 3,490.00 | 4,232.00 | 837.38 | 22,350.4 | `—` |
| `UniformTemporalPruner` | 48 / 96 | 0.500 | `1,900.0` / `15,200.0` | `1,669.5 / 0.9 / 209.7` | **1,884.90** | **2,451.26** | **110.04** | **19,407.2** | `7 / 7.0 / 8`, `0.0%`, `0.0%`, `0.0%` |
| `StreamingZeroProbe` (`block=0`) | 48 / 96 | 0.500 | `1,900.0` / `15,200.0` | `1,658.9 / 162.1 / 209.2` | 2,034.88 | 2,593.88 | **110.04** | 19,410.2 | `1 / 6.0 / 53`, `13.6%`, `29.0%`, `11.0%` |
| **`StreamingZeroProbe_spatial2x2`** | **49 / 96** | **0.510** | `1,900.0` / `15,200.0` | `1,668.1 / 200.4 / 209.1` | 2,081.90 | 2,653.93 | **110.04** | 19,408.5 | `1 / 7.0 / 15`, **`5.6%`**, **`15.5%`**, `2.3%` |

- **32 视频簇配对与逐题翻转（[PAIRED_SPATIAL_VS_ALL_cap1900.md](../../research/results/baselines_2026/spatial_selector_512f_cap1900/PAIRED_SPATIAL_VS_ALL_cap1900.md)）**：
  - `spatial2x2` vs `StreamingZeroProbe`：`49 vs 48`（**`+1.0 pp`**, 95% CI `[-5.2, +7.3]`, Perm `p=1.0000`, Holm `p=1.0000`, McNemar `4/3, p=1.0000`；`11` 题选项变化，均值 `Δ GT margin = +0.025`）：`0→1` 4 题（`686-1 +0.625`, `779-3 +0.375`, `856-1 +0.750`, `858-3 +0.750`），`1→0` 3 题（`780-2 -0.250`, `780-3 -0.250`, `883-1 -2.125`）。
  - `spatial2x2` vs `UniformTemporalPruner`：`49 vs 48`（`+1.0 pp`, `[-4.2, +6.2]`, `4/3, p=1.0000`）；vs `FullVideoNative`：`49 vs 45`（**`+4.2 pp`**, `[-6.3, +13.6]`, `14/10, p=0.5705`）。
  - **诊断题与分配均衡变化**：在 `512f cap1900` 竞争预算（`3,840 > 1,900`）下，`spatial2x2` 将单 token 饥饿网格比例从 `13.6% → 5.6%`、`<=3` 网格从 `29.0% → 15.5%`，且 `856-1` 直接翻对（`A→D✓, +0.000→+0.750`）、`621-2` GT margin 进一步升至 `+3.625`（`+1.250`）。
- **Step 2A + Step 3 综合判断与 Step 4 决策**：
  - `spatial2x2`（`hard_drop`）在 `128f @ 0.25`（`44 → 46/96`, `+2.1 pp`）与 `512f cap1900`（`48 → 49/96`, `+1.0 pp`）均拿到正向点估计且不增 KV 与峰值显存（选择段耗时增量：`128f +10.8 ms`、`512f +38.3 ms`），但幅度尚属温和（置信区间跨零）。
  - 按综合顺序进入 **Step 4**：先在固定 `spatial2x2` 索引上对比 `hard_drop / merge_only / merge_zero_bias / merge_with_logw`（`th=0.50`），确认是否需保留合并模块；若复合后仍不足以拉开对三大基线的差距，再进入 **Step 2B**（修复光栅顺序 `tril` 偏置或加入局部异质细节保护）以进一步提升选择器上限。

---

## Run 24 · Step 4 `spatial2x2` 叠加合并与全量 96 题零偏置对照（`128f @ 0.25` & `512f cap1900`，2026-12-07）

在提交 `70685ba`（`NVIDIA RTX 6000D`、`bfloat16`、`attn_impl=sdpa`、`spatial_block_size=2`、`merge_threshold=0.5`）上，于 `128f @ 0.25` 与 `512f cap1900` 复用 Run 23/23B 的 `hard_drop` 输出，并补齐 `merge_only`、`merge_zero_bias`（`w=1` 的 4D 掩码控制）与 `merge_with_logw` 共 6 组运行，产物归档于 [spatial2x2_merge_step4](../../research/results/baselines_2026/spatial2x2_merge_step4/PAIRED_512F_CAP1900_MERGE_ONLY.md)。全部 6 组通过 96 题 / 32 视频清单核销、`non_finite_count = 0`、`summary.json` 零误差复算，且两档各自 4 臂的逐题 `kept_vis_tokens` 与 `kept_per_tgrid` **100% 完全一致**；全量 96 题配对表已用 `compare_runs.py` 本地生成：

### 24A. `128f @ 0.25` 与 `512f cap1900` 四臂结果汇总

| 预算档位 | `merge_mode` (`spatial2x2`) | Correct / 96 | Acc | Merged Dropped (`占比`) | Mean / Max `w` | `vit / sel / merge / prefill` (ms) | Mean Forward (ms) | Mean Wall (ms) | KV (MiB) | Max Peak GPU (MiB) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`128f @ 0.25`** | `hard_drop` (Run 23) | 46 / 96 | 0.479 | `0.0` (`0.0%`) | `1.00 / 1` | `374.0 / 53.3 / 0.0 / 112.8` | **541.79** | **672.56** | **58.09** | 18,348.1 |
| **`128f @ 0.25`** | **`merge_only`** | **47 / 96** | **0.490** | `2,283.6` (`80.1%`) | `3.40 / 46` | `379.5 / 52.7 / 23.3 / 112.9` | 570.15 | 736.26 | **58.09** | 18,347.1 |
| **`128f @ 0.25`** | `merge_zero_bias` | **48 / 96** | **0.500** | `2,283.6` (`80.1%`) | `3.40 / 46` | `376.8 / 51.6 / 23.1 / 118.8` | 571.94 | 724.62 | **58.09** | **18,345.0** |
| **`128f @ 0.25`** | `merge_with_logw` | 46 / 96 | 0.479 | `2,283.6` (`80.1%`) | `3.40 / 46` | `380.9 / 53.8 / 24.0 / 118.7` | 579.29 | 730.10 | **58.09** | **18,345.0** |
| **`512f cap1900`** | `hard_drop` (Run 23B) | 49 / 96 | 0.510 | `0.0` (`0.0%`) | `1.00 / 1` | `1,668.1 / 200.4 / 0.0 / 209.1` | **2,081.90** | **2,653.93** | **110.04** | 19,408.5 |
| **`512f cap1900`** | **`merge_only`** | **52 / 96** | **0.542** | `6,373.3` (`47.9%`) | `4.35 / 60` | `1,751.4 / 219.4 / 90.1 / 209.8` | 2,275.77 | 3,014.02 | **110.04** | 19,409.5 |
| **`512f cap1900`** | `merge_zero_bias` | **52 / 96** | **0.542** | `6,373.3` (`47.9%`) | `4.35 / 60` | `1,723.5 / 215.5 / 90.1 / 232.5` | 2,266.73 | 3,042.83 | **110.04** | **19,406.8** |
| **`512f cap1900`** | `merge_with_logw` | **52 / 96** | **0.542** | `6,373.3` (`47.9%`) | `4.35 / 60` | `1,712.9 / 216.5 / 91.2 / 232.3` | 2,258.19 | 2,996.32 | **110.04** | **19,406.8** |

### 24B. 全量 96 题 `#87` 零偏置审计、配对检验与关键发现

1. **全量 96 题 `#87` 零偏置路径核查（`merge_only` 2D vs `merge_zero_bias` 4D `w=1`）**：
   - `128f @ 0.25`：`80 / 96` 题存在非零 logits 差（最大绝对差 `0.375`、均值 `0.122`），引发 **`2 / 96`** 题预测变化（`815-1`, `831-2`）与 **`1 / 96`** 题正误变化（`815-1` `47 → 48`），4D 掩码使 `prefill_ms` 增加 `+5.9 ms`（`112.9 → 118.8 ms`）；
   - `512f cap1900`：`72 / 96` 题存在非零 logits 差（最大绝对差 `0.375`、均值 `0.113`），引发 **`2 / 96`** 题预测变化（`850-3`, `884-1`）、`0 / 96` 题正误变化（同为 `52 / 96`），4D 掩码使 `prefill_ms` 增加 **`+22.7 ms`**（`209.8 → 232.5 ms`）。
2. **`spatial2x2 + merge_only` 的交互反转发现（`+log(w)` 在均匀锚点上反而冗余/有害）**：
   - 原选择器的 `merge_only` 在 `128f@0.50` 掉3题；该配置不能与空间版 `128f@0.25` 直接作同条件交互归因。空间版合并率提高（`128f` 从 `63.3% → 80.1%`、`512f` 从 `39.4% → 47.9%`），但当前按特征相似度分配锚点，没有空间距离约束，邻近性与污染机制尚待检验。**纯质心合并在两档开发集的正确数点估计高于空间版硬丢弃，尚未证明稳定优势**（[PAIRED_128F_025_MERGE_ONLY.md](../../research/results/baselines_2026/spatial2x2_merge_step4/PAIRED_128F_025_MERGE_ONLY.md) / [PAIRED_512F_CAP1900_MERGE_ONLY.md](../../research/results/baselines_2026/spatial2x2_merge_step4/PAIRED_512F_CAP1900_MERGE_ONLY.md)）：
     - **`128f @ 0.25`**：`47/96`（`+1.0 pp` vs `spatial2x2`, `2/1`；`+3.1 pp` vs 原 `StreamingZeroProbe`, `4/1`, `p=0.3745`；**`+5.2 pp` vs `Uniform 42/96`, 95% CI `[+1.0, +9.4]`, `7/2`, `p=0.0627`**；与 `FullVideoNative 47/96` 持平，前向 `570.15 vs 834.55 ms`、KV `58.09 vs 213.95 MiB`）；
     - **`512f cap1900`**：**`52/96`**（`+3.1 pp` vs `spatial2x2 49/96`, `4/1`, `p=0.3886`；**`+4.2 pp` vs 原 `StreamingZeroProbe 48/96`, 95% CI `[+0.0, +9.4]`, `6/2`, `p=0.2259`**；**`+4.2 pp` vs `Uniform 48/96`, 95% CI `[+0.0, +9.4]`, `6/2`, `p=0.2111`**；**`+7.3 pp` vs `512f FullVideoNative 45/96`, `16/9`, `p=0.2385`**，Holm `p=0.8443`）。
   - 反观在 `spatial2x2` 上额外叠加 `+log(w)`（`merge_with_logw` vs `merge_zero_bias`）：在 `128f` 反而跌 2 题（`48 → 46`，`1→0: 4, 0→1: 2`），在 `512f` 未增总分（`52 vs 52`，`4/4` 置换）且导致 `621-2` 幻灯片文字题剧烈掉分（`-4.875`）、`603-2`（`-1.875`）、`730-1`（`-1.500`）大幅退化，同时牺牲 2D `FlashAttention-2` 兼容性并多出 4D 掩码 prefill 开销。
3. **候选配置确定**：综合当前sdpa开发集结果与避免显式4D偏置掩码的实现成本，将 **`StreamingZeroProbe_spatial2x2_merge_only`**（`spatial_block_size=2` + `merge_mode=merge_only` + `merge_threshold=0.5`）定为当前主候选配置（`merge_with_logw` 从主线移除）；同时保留 **Step 2B**（修复 `tril` 光栅顺序行偏置或优化选择特征）与 **Step 5**（三大顶会同条件配平对照）供后续推进。


### Run 24 后执行口径同步（2026-12-07）

最新安排以[研究方向的Run24后当前执行顺序](../../研究方向.md)为准。Run23/23B/24已经完成，历史各Run的“下一步”仅保留当时决策，不作为当前待办。FlashAttention-2兼容性未在本轮GPU记录中实测。先分离空间选择与时间配额贡献，同时准备当前候选的计时和匹配基线；不重跑已完成步骤、不继续扩大logw阈值搜索。

---

## Run 25 · 阶段 1 选择器机制拆解、反向扫描与 `128f @ 0.50` 补齐（2026-12-07）

在提交 `8986b39`（`NVIDIA RTX 6000D`、`bfloat16`、`attn_impl=sdpa`）上运行 `scripts/run_stage1_diagnostics_autodl.sh`，归档于 [stage1_diagnostics_128f](../../research/results/baselines_2026/stage1_diagnostics_128f/diag_025/STAGE1_DIAGNOSTICS.md)。全部 8 组输出（`diag_025` 7 臂 + `spatial2x2_merge_only_050`）均通过 96 题 / 32 视频清单核销、`non_finite_count = 0`、`summary.json` 零误差复算，配对组逐网格配额严格对齐；且 `orig_stream` / `sp_stream` 与 Run 23 归档的预测与 logits 最大绝对差均为 **`0.000000`**：

### 25A. `buf_units` 感知的 `2×2` 配额 × 空间选择拆解（`128f @ 0.25`，关闭合并）

| Arm (`diag_025`) | 配额来源 | 网格内选择 | `buf_units` 历史特征 | 对角格精确复现率 (`Jaccard`) | Correct / 96 | Acc |
|---|---|---|---|---:|---:|---:|
| `orig_stream` | 原流式 | 原评分 top-k | 原流式 | — | 44 / 96 | 0.458 |
| `c00_orig_q_orig_intra` | 原流式配额 `q_orig` | 原评分 top-k | 固定 `raw_scores_orig` | **`96 / 96` (`1.0000`)** | 44 / 96 | 0.458 |
| `c01_orig_q_sp_intra` | 原流式配额 `q_orig` | `2×2` 块代表优先 | 固定 `raw_scores_orig` | — | 43 / 96 | 0.448 |
| `c10_sp_q_orig_intra` | 空间流式配额 `q_sp` | 原评分 top-k | 固定 `raw_scores_orig` | — | 44 / 96 | 0.458 |
| `c11_sp_q_sp_intra` | 空间流式配额 `q_sp` | `2×2` 块代表优先 | 固定 `raw_scores_orig` | **`0 / 96` (`0.9214`)** vs `sp_stream` | **46 / 96** | **0.479** |
| `sp_stream` | 空间流式 `q_sp` | `2×2` 块代表优先 | 空间流式 | — | **46 / 96** | **0.479** |

- **拆解与耦合实证**：
  1. **验证了 `buf_units` 耦合预期**：固定 `raw_scores_orig` 的 `c00` 与 `orig_stream` 逐题 `96/96` 完全一致；但 `c11` 与真实 `sp_stream` 为 `0/96` 逐题完全一致（平均 Jaccard `0.9214`），说明空间选择改变 `buf_units` 后最终保留集合发生变化；按逐题等大小集合公式 `(1−J)/(1+J)` 重算，单侧替换比例平均为 **4.1367%**（不过 `c11` 与 `sp_stream` 在总分上同为 `46/96`，仅 `884-2` 与 `815-1` 一正一负互换）。
  2. **固定历史分数四格中观察到协同的点估计，尚未作交互项检验**：在固定 `raw_scores_orig` 四格（[PAIRED_2X2_CELLS.md](../../research/results/baselines_2026/stage1_diagnostics_128f/diag_025/PAIRED_2X2_CELLS.md)）中，仅改配额不改网格内选择（`c10 = 44`）或仅改网格内选择不改配额（`c01 = 43`）均未取得提升；**只有“均衡时间配额 + `2×2` 块优先”（`c11 = 46`, `sp_stream = 46`）才共同取得 `+2` 题增益**（`c11` vs `c01`：`46 vs 43`, `3/0`, Perm `p=0.2611`）。

### 25B. 纯去重顺序翻转诊断（`tril` vs `triu`，`128f @ 0.25`）

| Arm (`diag_025`) | 帧内去重掩码 | `y=0..5` 留存分布（全 96 题合计） | Correct / 96 | Acc | vs `orig_stream` (`ΔAcc`, `n10/n01`) |
|---|---|---|---:|---:|---|
| `orig_stream` | `tril(diag=-1)`（左上→右下） | `17286, 17472, 16719, 15618, 14451, 9654` | 44 / 96 | 0.458 | `—` |
| `rev_stream` | `triu(diag=+1)`（右下→左上） | `9225, 12789, 15993, 17367, 18381, 17445` | **46 / 96** | **0.479** | **`+2.1 pp`** (`3/1`, `p=0.6216`) |
| `sp_stream` | `tril` + `2×2` 块优先 | `15174, 15369, 15945, 14646, 19353, 10713` | **46 / 96** | **0.479** | `+2.1 pp` (`4/2`) |

- **实证结论**：保持真实 2D 坐标、mRoPE 与帧间 `motion` 不变，仅把 `tril` 翻成 `triu`，两者的平均 Jaccard 仅 **`0.4138`**（逐题单侧替换比例平均为 **42.2103%**；`1−Jaccard` 不是替换比例），且 `y=0..5` 留存倾向完全反转（`orig`: 顶行 `17.3k` / 底行 `9.7k`；`rev`: 顶行 `9.2k` / 底行 `17.4k`），同时 `rev_stream` 在 `850-1`（门牌题 `B→A✓`）、`730-1`、`780-3` 翻对（[PAIRED_REV_VS_ORIG.md](../../research/results/baselines_2026/stage1_diagnostics_128f/diag_025/PAIRED_REV_VS_ORIG.md)）。这**证实单向 `tril` 引入了强光栅起始边位置偏置**，为阶段 3（Step 2B 对称去重）提供了直接实证依据。

### 25C. `merge_only`（`th=0.50`）源 → 锚点 2D 空间距离统计（`128f @ 0.25`）

| Stream | 合并率 (`merged / dropped`) | 源→锚点平均 2D 网格欧氏距离 | 同 `2×2` 空间块内合并占比 |
|---|---:|---:|---:|
| `orig_stream` (`block=0`) | `63.3%` | `3.040` | `16.2%` |
| **`sp_stream` (`block=2`)** | **`80.1%`** | **`2.910`** | **`23.0%`** |

- 空间均匀化后，不仅总体可合并率由 `63.3% → 80.1%`，源→锚点 2D 网格距离缩短（`3.040 → 2.910`），且落在同一 `2×2` 块内的局部合并占比由 `16.2%` 提高至 **`23.0%`**（相对 `+42%`）。

### 25D. `StreamingZeroProbe_spatial2x2_merge_only @ 128f 0.50` 补齐与三基线真实资源对照

- 在 `128f @ 0.50`（`spatial_block_size=2` + `merge_only` + `th=0.50`）测得 **`48 / 96`（`0.500`）**：平均保留 `1,900.0` 视觉 token（合并 `1,645.0 / 1,900` 丢弃 token、`mean_w = 1.87`, `max_w = 46`），`vit / sel / merge / prefill` = `402.3 / 51.8 / 24.7 / 209.2 ms`，`forward = 690.09 ms`，`wall = 843.01 ms`，`KV = 110.04 MiB`，`peak = 19,782.4 MiB`（[PAIRED_SPATIAL_MERGE_050.md](../../research/results/baselines_2026/stage1_diagnostics_128f/PAIRED_SPATIAL_MERGE_050.md)：vs `StreamingZeroProbe@0.50` `+1.0 pp, 4/3, p=1.0000`；vs `FullVideoNative` `+1.0 pp, 4/3, p=1.0000`）。
- **128f 同 `videos` 入口下真实资源与分数并列（不作跨预算等价）**：
  - `~950` token 档：`spatial2x2_merge_only @ 0.25`（`950.0` tok, `58.09 MiB` KV, `570.15 ms` fwd）**`47/96`**，高于 `STC @ 0.25`（`42/96`, `948.0` tok, `57.98 MiB` KV, `362.1 ms` fwd）与 `VideoMemComp kv=1000`（`46/96`, `1,130.3` tok, `67.95 MiB` KV, `996.6 ms` fwd）；
  - `~1,900` token 档：`spatial2x2_merge_only @ 0.50`（`1,900.0` tok, `110.04 MiB` KV, `690.09 ms` fwd, `19,782 MiB` peak）**`48/96`**，高于 `VideoMemComp kv=1950`（`46/96`, `1,948.2` tok, `112.67 MiB` KV, `887.7 ms` fwd）、持平 `STC dual_anchor @ 0.50`（`48/96`），距 `STC gaussian @ 0.50`（`49/96`, `1,900.0` tok, `455.2 ms` fwd, `21,968 MiB` peak）与 `FluxMem`（`49/96`, `3,259.5` tok, `184.38 MiB` KV, `765.7 ms` fwd）仍差 `1` 题。
- **阶段 2 / 阶段 3 推进决策**：阶段 1 已确认两项关键可行动信号——① `512f` 三核心对手匹配配置尚未摸底（阶段 2）；② 单向 `tril` 扫描确有强烈光栅位置偏置（`Jaccard=0.4138`，阶段 3 具备充分诊断依据做**对称帧内去重**单变量实验）。建议先跑通阶段 2（三大基线 `512f cap1900` 单轮摸底）或与阶段 3（对称去重）紧邻验证，随后在阶段 4 冻结并独立盲测。

---

## Run 26 · 阶段 2：三大核心基线 `512f cap1900` 单轮摸底与 `128f` 补缺（2026-12-08）

在提交 `65dcc2f`（`NVIDIA RTX 6000D`、`bfloat16`、`attn_impl=sdpa`）上运行 `scripts/run_stage2_baselines_512f_autodl.sh`，归档于 [stage2_baselines_512f_cap1900](../../research/results/baselines_2026/stage2_baselines_512f_cap1900/PAIRED_STAGE2_512F_CAP1900.md)。全部 6 组独立进程输出（`512f` 5 臂共享 `manifest_sha256=c2b2bedc...`、`128f` 1 臂共享 `manifest_sha256=7b32d713...`）均通过 96 题 / 32 视频清单核销、`non_finite_count = 0`、`summary.json` 零误差复算，且 3 份配对统计 JSON 经本地 `compare_prediction_files` 复算完全一致：

### 26A. `512f`（32 长视频 / 96 题）三大核心基线同入口单轮摸底

| Method (`512f`, 96 题) | 实现口径与配置差异 | Correct / 96 | Acc | Kept / Orig Vis. Tokens | Mean Forward / Wall (ms) | Mean KV (MiB) | Max Peak GPU (MiB) |
|---|---|---:|---:|---|---:|---:|---:|
| **`StreamingZeroProbe_spatial2x2_merge_only`** *(Run 24 归档)* | 我方候选（`block=2`, `merge_only`, `th=0.50`, `cap=1900`） | **52 / 96** | **0.542** | **`1,900.0`** / `15,200.0` | `2,275.8` / `3,014.0` | **110.04** | **19,409.5** |
| `STC (gaussian)` | 本地 Qwen2.5-VL 网格 Cacher + 精确 `--token-cap 1900` | 48 / 96 | 0.500 | `1,900.0` / `15,200.0` | **`1,351.8`** / **`1,941.9`** | **110.04** | 19,415.0 |
| `STC (dual_anchor)` | 同上（`prune_strategy=dual_anchor`, `--token-cap 1900`） | 42 / 96 | 0.438 | `1,900.0` / `15,200.0` | **`1,329.4`** / **`1,929.7`** | **110.04** | 19,415.0 |
| `VideoMemComp` | 本地 Transformers 4/5 适配（`kv_budget_per_layer=1900`, `tri_hybrid`, `calls=3,003`） | 41 / 96 | 0.427 | `2,007.4` / `15,200.0` | `4,392.3` / `5,009.0` | 115.91 | 19,444.1 |
| `FluxMem` *(compact)* | 官方算法直载（`short=4, medium=12, pair_sim=0.50`） | 47 / 96 | 0.490 | `4,855.3` / `15,200.0` | `2,437.4` / `3,104.8` | 271.66 | 20,231.8 |
| `FluxMem` *(official)* | 官方默认参数（`short=8, medium=32, pair_sim=None`） | 47 / 96 | 0.490 | `7,496.7` / `15,200.0` | `2,777.1` / `3,456.3` | 416.11 | 20,768.0 |
| `UniformTemporalPruner` *(Run 23B)* | 均匀时间抽留对照（`cap=1900`） | 48 / 96 | 0.500 | `1,900.0` / `15,200.0` | `1,884.9` / `2,451.3` | 110.04 | 19,407.2 |
| `FullVideoNative` *(Run 18)* | 无压缩全视觉参考 | 45 / 96 | 0.469 | `15,200.0` / `15,200.0` | `3,490.0` / `4,232.0` | 837.38 | 22,350.4 |

- **按视频簇配对检验（[PAIRED_STAGE2_512F_CAP1900.md](../../research/results/baselines_2026/stage2_baselines_512f_cap1900/PAIRED_STAGE2_512F_CAP1900.md) / [PAIRED_STAGE2_512F_VARIANTS.md](../../research/results/baselines_2026/stage2_baselines_512f_cap1900/PAIRED_STAGE2_512F_VARIANTS.md)）**：
  - `StreamingZeroProbe_spatial2x2_merge_only` (`52/96`) vs `STC (gaussian)` (`48/96`)：**`+4.2 pp`** (`[-2.1, +10.4]`, Perm `p=0.3567`, Holm `p=0.8443`, McNemar `9/5, p=0.4240`)；vs `STC (dual_anchor)` (`42/96`)：**`+10.4 pp`** (`[+2.1, +18.8]`, Perm `p=0.0305`, Holm `p=0.0610`, McNemar `14/4, p=0.0309`)；
  - vs `VideoMemComp (kv=1900)` (`41/96`)：**`+11.5 pp`** (`[+3.1, +20.8]`, Perm `p=0.0276`, Holm `p=0.1380`, McNemar `17/6, p=0.0347`)；
  - vs `FluxMem (compact)` (`47/96`)：**`+5.2 pp`** (`[-2.1, +12.5]`, Perm `p=0.3045`, Holm `p=0.8443`, McNemar `10/5, p=0.3018`)；vs `FluxMem (official)` (`47/96`)：**`+5.2 pp`** (`[-4.2, +14.6]`, Perm `p=0.4224`, McNemar `13/8, p=0.3833`)。
- **关键摸底发现（准确率、KV 与时延的真实定位）**：
  1. 在 `512f` 上，我方候选 **`52/96` 高于全部 3 个核心基线的两类配置**（`STC gaussian 48`、`FluxMem 47`、`VideoMemComp 41`）且保持最小 KV（`110.04 MiB` vs `FluxMem 271.66/416.11 MiB`）与最低峰值显存（`19,409.5 MiB`）；同时 `VideoMemComp` 因 `kv=1900` 频繁触发 Stage-2 KV 压缩（`3,003` 次调用）前向达 `4,392.3 ms`、且准确率跌至 `41/96`。
  2. **速度短板清晰可见**：`STC (gaussian)` 凭借 `STC-Cacher`（缓存复用 `96/256 = 37.5%` ViT 网格）将 ViT 耗时从 `~1,751 ms` 压至 `1,043.7 ms`，总前向仅 **`1,351.8 ms`**（快于我方候选 `2,275.8 ms`）；同时本次为单轮顺序摸底，未做阶段 4 统一预热与交错重复测时。
  3. **开发集边界**：32 视频 / 96 题为开发集，`vs STC (gaussian)` 与 `vs FluxMem` 的 95% CI 仍跨零（Holm `p=0.8443`），不可据此宣称统计显著超越；最终结论须在独立盲测集上确立。

### 26B. `128f @ 0.50` `FluxMem` 紧凑档补缺

- `FluxMem (compact: short=4, medium=12, pair_sim=0.50)` 在 `128f` 保留 `2,509.1 / 3,800` 视觉 token（`143.35 MiB` KV, `705.6 ms` fwd, `20,779.0 MiB` peak），得 **`47 / 96`（`0.490`）**；同图 `StreamingZeroProbe_spatial2x2_merge_only @ 0.50` 以更少 token（`1,900.0`）和更低 KV（`110.04 MiB`）得 **`48 / 96`（`0.500`）**（[PAIRED_STAGE2_128F_050.md](../../research/results/baselines_2026/stage2_baselines_512f_cap1900/PAIRED_STAGE2_128F_050.md)：`+1.0 pp`, `5/4`, `p=1.0000`）。

### 阶段 2 完成后的执行决策

- 阶段 1（Run 25）与阶段 2（Run 26）均已完成并归档。阶段 1 已实证单向 `tril` 存在强光栅起始边偏置（`Jaccard=0.4138`），而阶段 2 表明在 `128f` 上我方仅与 `STC`/`FluxMem` 差 1 题、且在 `512f` 上前向时延仍落后 `STC`（`2,275.8 vs 1,351.8 ms`；wall为`3,014.0 vs 1,941.9 ms`）。按研究路线，下一步可先执行**阶段 3（Step 2B：对称帧内去重单变量验证）**检验能否消除位置偏置并补强 `128f`/`512f` 准确率，随后进入**阶段 4**（冻结唯一最终配置、向量化合并、统一预热 + 交错重复测时 + `FlashAttention-2` 实测、并在完全排除 32 开发视频的独立长视频集上执行一次性盲测）。



### Run 25/26 复核后的解释边界（2026-12-08）

14组结果及6份配对表复算一致。阶段二完成了单轮摸底，FluxMem与VideoMemComp仍非同1900实际资源上限。当前候选在512f的52/96高于三个核心方法所测配置的点估计，但显著性、严格预算匹配与独立泛化尚未验收。阶段一证明顺序敏感，不预先证明对称去重可改善block=2+merge_only。下一步及完整问题见[纠错记录90–94与89更新](../../纠错记录.md)、[研究方向当前入口](../../研究方向.md)。

---

## Run 27 · 优先级 1（有限范围 Step 2B：`128f @ 0.25` 对称帧内去重单变量对照与止损决策，2026-12-08）

在提交 `cb2e45a`（`NVIDIA RTX 6000D`、`bfloat16`、`attn_impl=sdpa`、`spatial_block_size=2`、`merge_mode=merge_only`、`merge_threshold=0.5`、`--save-kept-indices`）上运行 `scripts/run_step2b_symdedup_128f_autodl.sh`，归档于 [step2b_symdedup_128f_025](../../research/results/baselines_2026/step2b_symdedup_128f_025/STEP2B_128F_025_REPORT.md)。两组独立进程输出均通过 96 题 / 32 视频清单核销（`manifest_sha256=7b32d713...`）、`non_finite_count = 0`、`summary.json` 零误差复算，全量 `kept_indices`（90题各960个、6题各800个，均值950个）与 `input_sha256_16`（`96/96` 一致）均已落盘；同轮 `candidate_forward_025` 与 Run 24 归档 `128f_025_merge_only` 逐题 logits 最大绝对差为 **`0.000000`**（`0` 题翻转）：

| Arm (`128f @ 0.25`, `block=2, merge_only`) | 帧内去重模式 | Correct / 96 | Acc | Kept / Orig Vis. | Merged / Mean w | `vit / sel / merge / prefill` (ms) | Mean Forward / Wall (ms) | Mean KV (MiB) |
|---|---|---:|---:|---|---:|---|---:|---:|
| **`candidate_forward_025`** | `forward` (`tril`) | **47 / 96** | **0.490** | `950.0` / `3,800.0` | `2,283.6` / `3.40` | `367.2 / 49.9 / 21.7 / 112.8` | **553.3** / **786.9** | 58.09 |
| `step2b_symdedup_025` | `symmetric` (优先级排序) | 45 / 96 | 0.469 | `950.0` / `3,800.0` | `2,304.7` / `3.42` | `369.1 / 57.8 / 22.4 / 112.8` | 563.9 / 790.8 | 58.09 |

- **配对统计与诊断指标（[PAIRED_STEP2B_128F_025.md](../../research/results/baselines_2026/step2b_symdedup_128f_025/PAIRED_STEP2B_128F_025.md)）**：
  - `symmetric` vs `forward`：**`-2.1 pp`**（`45 vs 47`, 95% CI `[-6.2, +2.1]`, Perm `p=0.6245`, Holm `p=1.0000`, McNemar `1/3, p=0.6250`）；均值 `Δ GT margin = -0.0755`。
  - **逐题翻转**：`0→1` 仅 `1` 题（`815-1`: `A→B`, `-0.000→+0.125`）；`1→0` 达 `3` 题（`875-2`: `A→B, 0.000→-0.250`、`646-3`: `D→C, +0.500→-0.125`、`788-1`: `C→A, +0.125→-0.125`）。
  - **选择偏移与 #90 口径替换率**：两组 `kept_indices` 平均 Jaccard 为 **`0.5052`**，逐题单侧替换率 `(1−J)/(1+J)` 均值为 **`33.30%`**；在 90 道 `6×10` 网格题上，`y=0..5` 行留存由 `[14319, 14481, 14979, 13821, 18087, 10713]` 变为 `[12291, 16509, 14319, 14481, 16977, 11823]`（顶行 `y=0` 偏置下降、底行 `y=5` 回升）。
  - **耗时变化**：选择阶段由 `49.88 ms` 增至 `57.76 ms`（`+7.88 ms`），前向由 `553.32 ms` 增至 `563.85 ms`（`+10.53 ms`）。
- **止损决策（按预先约定口径执行）**：优先级排序去重改变了行留存分布，但尚未证明消除位置偏置；该实现在 `block=2 + merge_only` 主候选上于 `128f @ 0.25` 未达到预先规定的净准确率收益门槛（净 `-2` 题、均值 `Δ GT margin = -0.0755`、选择耗时增加）。按 [研究方向](../../研究方向.md) 优先级 1 规定，**立即停止 Step 2B 对称去重，不扩跑 `128f@50%` 与 `512f`，继续保留当前主候选 `StreamingZeroProbe_spatial2x2_merge_only`（`forward`）**，推进优先级 2（三大基线正式资源匹配协议）与优先级 3（模块级 Profile 与合并向量化）。



### Run27审查补充（2026-12-08）

两组原始结果与配对检验复算一致，继续保留forward主候选，停止此次symmetric变体，不扩跑50%和512f。停止依据是开发筛选门槛，不是显著负效应或所有对称去重无效的证明。6题逐网格配额随算法改变；行计数不能单独证明偏置消除。新增输入哈希包含GPU回CPU复制并计入wall，跨版本/跨方法wall比较需统一埋点口径。详见[纠错记录95–97及89/94进展](../../纠错记录.md)。

---

## Run 28 · 优先级 2（4 视频 12 题无准确率盲校准与 `eval_native_videos` 计时边界实机验证，2026-12-08）

在提交 `95d918a`（`NVIDIA RTX 6000D`、`bfloat16`、`attn_impl=sdpa`、`torch 2.12.1+cu130`、`transformers 5.24.1`）上运行 `scripts/run_resource_calibration_autodl.sh`（预注册 4 个开发视频 / 12 题校准清单 `dev4_512f.jsonl`，`manifest_sha256=fb2bd2b9...`），归档于 [CALIBRATION_REPORT.md](../../research/results/baselines_2026/resource_calibration_dev4/cal_512f/summary/CALIBRATION_REPORT.md)。全部 8 组已产出输出均满足 `12/4` 完整题目覆盖与 `non_finite_count = 0`（注：`flux_s1_m2_sim015` 未在 `512f` 产出结果，脚本允许失败后继续，具体失败原因未见归档stderr/退出码，待补证据），`calibration_summary.json` 经本地零误差复算确认。本轮**资源汇总与选型逻辑排除准确率及预测字段**；原始评测产物仍含这些字段，选型仅依据资源计量对齐：

| Arm (`512f`, `dev4 12q/4v`) | Kept Vis (min / mean / max) | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Rel KV | Max Layer KV | Peak GPU (MiB) | Fwd / Wall (ms) | 匹配状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `candidate_cap1900_sanity` | `1900 / 1900.0 / 1900` | `108.66 / 110.46 / 115.99` | `+0.00 / +0.00` | `+0.00%` | `-` | `19400.5` | `2177.7 / 2728.1` | `strict_matched` |
| `stc_gaussian_cap1900` | `1900 / 1900.0 / 1900` | `108.66 / 110.46 / 115.99` | `+0.00 / +0.00` | `+0.00%` | `-` | `19302.7` | `1338.1 / 1875.0` | `strict_matched` |
| `vmc_kv1650` | `1734 / 1774.8 / 1826` | `100.52 / 103.61 / 106.91` | `-6.85 / -4.05` | `-6.20%` | `3972` | `19384.3` | `4028.5 / 4584.7` | `under_budget` |
| **`vmc_kv1750`** | **`1834 / 1874.8 / 1926`** | **`105.98 / 109.08 / 112.38`** | **`-1.38 / +1.42`** | **`-1.25%`** | **`4194`** | **`19405.5`** | **`3986.4 / 4553.3`** | **`strict_matched`** |
| `vmc_kv1800` | `1884 / 1924.8 / 1976` | `108.72 / 111.81 / 115.12` | `+1.35 / +4.16` | `+1.23%` | `4305` | `19418.1` | `3997.2 / 4559.6` | `band_matched` |
| `vmc_kv1850` | `1934 / 1974.5 / 2026` | `111.45 / 114.54 / 117.85` | `+4.08 / +6.89` | `+3.69%` | `4416` | `19423.6` | `3996.4 / 4546.8` | `band_matched` |
| `flux_s2_m6_sim035` | `1352 / 2322.8 / 3087` | `81.05 / 133.58 / 173.96` | `+23.12 / +64.91` | `+20.93%` | `-` | `19567.2` | `2025.3 / 2570.3` | `unmatched_over_budget` |
| `flux_s2_m4_sim025` | `593 / 1020.2 / 1421` | `39.54 / 62.35 / 82.85` | `-48.11 / -26.20` | `-43.56%` | `-` | `19244.9` | `1905.8 / 2477.1` | `under_budget` |

- **关键验收结论**：
  - **候选计时边界与数值复现**：`candidate_cap1900_sanity` 已确认 `audit_timing_scope="outside_wall_and_forward"`、`kept_indices` 与 `input_sha256_16` 完整落盘，且相对 Run 24 归档 12 题逐题 logits 最大绝对差为 **`0.000000`**（`0/12` 翻转）。
  - **`Video-MemComp` 定标（`512f`）**：`kv_budget_per_layer=1750` 在不改动原生机制的前提下精准落入 `strict_matched`（`109.08 vs 110.46 MiB`，均值 `-1.38 MiB`、最大单题差 `+1.42 MiB <= 2.00 MiB`，最终各层最大KV长度 `max_layer_kv_len=4194`，非过程峰值），正式定为 `512f` 全量 96 题同资源对照配置；`1800` 虽均值在 `+1.23%` 带宽内但最大单题差 `+4.16 MiB` 超出 `+2.00 MiB` 容差。
  - **`FluxMem` 夹逼定位（`512f`）**：原生参数 `(2, 6, 0.35)`（均值 `2322.8` / `133.58 MiB`）与 `(2, 4, 0.25)`（均值 `1020.2` / `62.35 MiB`）已将 `1900 / 110.46 MiB` 夹逼在 `pair_sim ∈ [0.25, 0.35]` 区间；因逐视频保留量跨度较大（动态内容依赖），下一步先补跑 `(2,4,0.30)`、`(2,4,0.32)`、`(2,6,0.30)`、`(2,6,0.32)` 四点细化夹逼，同时补齐 `128f` 校准（`scripts/run_matched_512f_and_flux_cal_autodl.sh`），再决定 `FluxMem` 归入 `band_matched` 还是维持 `unmatched_over_budget` 原生曲线对照。


---

## Run 29 · 优先级 2（`512f` 全量 96 题 Video-MemComp `kv1750` 同资源对照 + `FluxMem` 夹逼与 `128f` 4 视频校准，2026-12-08）

提交 `6f20a28`，脚本 `scripts/run_matched_512f_and_flux_cal_autodl.sh`，归档于 [matched_512f_vmc1750_and_cal](../../research/results/baselines_2026/matched_512f_vmc1750_and_cal/PAIRED_MATCHED_512F_VMC1750.md)。全部输出经逐文件大小核对；全部校准臂 `12q/4v`、`non_finite_count = 0`；96 题 VMC 资源审计经本地复算一致。

### A. `512f` 96 题 Video-MemComp `kv_budget_per_layer=1750`
- 资源（对候选逐题配对）：`kept 1770 / 1857.4 / 1932`，`kv 101.45 / 107.71 / 114.46 MiB`，`ΔKV mean / max = -2.33 / +1.75 MiB`（`-2.12%`），`max_layer_kv_len=4232`，判级 **`strict_matched`**。其资源略低于候选（均值少约 2.3 MiB），不是恰好等量。
- 准确率：**40 / 96**（此前 `kv1900` 为 41/96，资源 +5.3%）。候选 `52/96` 对其 `+12.5 pp`，95% CI `[+4.2, +21.9]`，McNemar `16/4, p=0.0118`，Holm `p=0.0420`。
- 同批对照：对 STC `+4.2 pp`（CI `[-2.1, +10.4]`，Holm `0.633`）、对 Uniform `+4.2 pp`（Holm `0.633`）、对 Full@0.25 `+7.3 pp`（Holm `0.633`）。
- 耗时：forward `4160.2 ms`、wall `4716.1 ms`（候选 `2275.8 / 3014.0`，STC `1351.8 / 1941.9`），峰值 `19407.4 MiB`。
- 口径限制：这是开发集（已反复使用的 32 视频）上的结果，Holm 仅覆盖本表四项比较；对 VMC 的差距不等于独立确认。VMC 为本地适配实现，且速度慢主要与其逐块压缩机制和本地实现有关，不据此推断原作者实现的速度。

### B. `FluxMem` `512f` 夹逼（4 视频 12 题，仅资源）
| 配置 `(short, medium, pair_sim)` | Kept 均值 | KV 均值 (MiB) | ΔKV mean / max (MiB) | Rel | 判级 |
|---|---:|---:|---|---:|---|
| `(2,6,0.35)` | 2322.8 | 133.58 | `+23.12 / +64.91` | `+20.93%` | `unmatched_over_budget` |
| `(2,6,0.32)` | 2011.9 | 116.58 | `+6.12 / +42.98` | `+5.54%` | `unmatched_over_budget` |
| `(2,6,0.30)` | 1686.9 | 98.81 | `-11.65 / +16.24` | `-10.55%` | `unmatched_over_budget` |
| `(2,4,0.32)` | 1897.5 | 110.32 | `-0.14 / +27.56` | `-0.12%` | `band_matched` |
| `(2,4,0.30)` | 1619.2 | 95.11 | `-15.35 / +14.55` | `-13.90%` | `unmatched_over_budget` |
| `(2,4,0.25)` | 1020.2 | 62.35 | `-48.11 / -26.20` | `-43.56%` | `under_budget` |

- 按预注册选型顺序，`(2,4,0.32)` 为 `512f` 的最优资源近似配置，但它仅是**均值**对齐：逐题 `ΔKV` 最大 `+27.56 MiB`，逐题保留量范围 `980–2404`，因为 FluxMem 的保留量由内容自适应而非硬上限。只有 12 题，需在 96 题上复核均值，判级仍可能变化。该配置不是严格同上限，只能称“均值带宽匹配”。

### C. `128f` 校准（4 视频 12 题，仅资源）
- **`@0.25`（参照均值 `920.0` token / `56.86 MiB`）**：VMC `kv750` `-2.98%`、`kv800` `+1.82%` 均为 `band_matched`（逐题最大 `+4.54` / `+7.27 MiB`），`kv850/900` 超出；无 strict。FluxMem `(2,6,0.35)` `+7.50%`、`(2,4,0.30)` `-20.21%`、`(2,4,0.25)` `-41.64%`，均未进入 ±5%，需在 `pair_sim 0.30–0.35` 间进一步细化。
- **`@0.50`（参照均值 `1840.0`）**：VMC `kv1800` `-3.21%`、`kv1850` `-1.74%` 为 `band_matched`，`1700/1750` 的均值分别为 `-6.96%/-5.06%`（低于带宽），且逐题最大差 `+12.07/+14.41 MiB` 超过+2MiB容差，因此进入未匹配兜底类别。所有 `kv` 的 `kept` 最小值均为 `1293`、`max_layer_kv_len` 均为 `2551`，说明至少一题的 stage-1 保留量低于预算，未被 `kv` 上限触发，调 `kv` 对该题无效。无 strict。
- 样本只有 4 视频 12 题，且每个参照档位的逐题资源差受视频形状影响，不能保证 96 题仍落入同一判级。

### 按预注册规则的暂定配置（待 96 题复核）
| 档位 | VMC | FluxMem |
|---|---|---|
| `512f cap1900` | `kv1750`（strict，已跑 96 题） | `(2,4,0.32)`（band，待 96 题） |
| `128f @0.25` | `kv800`（band，待 96 题） | 未进入 ±5%，需细化 |
| `128f @0.50` | `kv1850`（band，待 96 题） | 尚未校准 |


### Run28/29审核补充（2026-12-08）

24组输出、5份资源报告和1份配对表复算一致，19项相关测试通过。strict_matched按预注册容差规则成立，不表示逐题精确等量；VMC1750有9/96题KV高于候选但都在+2MiB内。FluxMem(2,4,0.32)有9/12题超过+2MiB，当前仅均值band；固定参数补96题后再判级。max_layer_kv_len来自最终层长度，不是全过程峰值，现有数字不能支持过程KV峰值结论。下一步与完整边界见研究方向及纠错记录98–101、93/89进展。

---

## Run 30 · 优先级 2（`512f` 全量 96 题 `FluxMem (2,4,0.32)` 与 `128f` 两档 `Video-MemComp` 全量 96 题补齐，2026-12-08）

提交 `2283655`，运行 `scripts/run_full96_matched_autodl.sh`（`bfloat16`、`attn_impl=sdpa`），归档于 [full96_matched](../../research/results/baselines_2026/full96_matched/PAIRED_512F_3CORE_BASELINES.md)。三组均通过 `96` 唯一 `(video_id, question_id)` 键、`32` 视频、`non_finite_count = 0`、摘要与资源审计（含超 `+2.0 MiB` 题数/视频数）本地零误差复算：

| Arm (`96q / 32v`) | Correct / 96 | Kept Vis (min / mean / max) | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Over-tol Q / V | Rel KV | Peak GPU (MiB) | Fwd / Wall (ms) | 最终资源判级 |
|---|---:|---|---|---|---|---:|---:|---:|---|
| `flux_512f_s2_m4_sim032` | `45 / 96` | `965 / 2421.4 / 4303` | `58.73 / 138.55 / 241.77` | `+28.51 / +131.41` | `71 / 24` | `+25.91%` | `19700.2` | `2003.0 / 2543.4` | **`unmatched_over_budget`** |
| `vmc_128f025_kv800` | `46 / 96` | `863 / 930.9 / 984` | `52.66 / 57.04 / 64.37` | `-1.05 / +7.27` | `6 / 2` | `-1.80%` | `18023.6` | `993.2 / 1118.6` | **`band_matched`** |
| `vmc_128f050_kv1850` | `46 / 96` | `1293 / 1882.2 / 2027` | `76.29 / 109.07 / 119.68` | `-0.97 / +19.28` | `57 / 19` | `-0.89%` | `19296.5` | `875.9 / 1004.7` | **`band_matched`** |

- **`512f` 主档统一三大核心基线配对检验（[PAIRED_512F_3CORE_BASELINES.md](../../research/results/baselines_2026/full96_matched/PAIRED_512F_3CORE_BASELINES.md)，仍为 32 视频开发集，非独立确认）**：
  - vs **`STC`**（`gaussian, cap1900`，`strict_matched`：`110.04 MiB`）：`+0.042`（95% CI `[-0.021, +0.104]`，Perm `p=0.3567`，Holm `p=0.3567`，McNemar `9/5, p=0.4240`）。
  - vs **`VideoMemComp`**（`kv1750`，`strict_matched`：`107.71 MiB`）：`+0.125`（95% CI `[+0.042, +0.219]`，Perm `p=0.0105`，Holm `p=0.0315`，McNemar `16/4, p=0.0118`）。
  - vs **`FluxMem`**（`(2,4,0.32)`，**`unmatched_over_budget`**：`138.55 MiB`, `+25.91%`, `71/96` 题超 `+2 MiB`）：`+0.073`（95% CI `[+0.010, +0.135]`，Perm `p=0.0649`，Holm `p=0.1298`，McNemar `9/2, p=0.0654`）。
- **`512f` `FluxMem` 结论与停调**：12 题校准时 `(2,4,0.32)` 为均值 `band_matched`，但扩至 96 题后均值升至 `138.55 MiB`（`+25.91%`），`71/96` 题（`24/32` 视频）超 `+2.0 MiB`，实测降级为 `unmatched_over_budget`（印证 #101 边界覆盖样本外推限制）。按预注册协议，**不再为 `512f FluxMem` 继续追参**，保留其完整原生资源曲线（`official 416.11 MiB -> 47/96`、`compact 271.66 MiB -> 47/96`、`tight (2,4,0.32) 138.55 MiB -> 45/96`）作为原生超预算对照。
- **`128f` `Video-MemComp` 全量补齐**：`kv800`（`46/96` vs 候选 `47/96`，`+1.0 pp`, CI `[-5.2, +7.3]`, McNemar `5/4, p=1.0000`, `final max_layer_kv_len=2152`）与 `kv1850`（`46/96` vs 候选 `48/96`，`+2.1 pp`, CI `[-3.1, +8.3]`, McNemar `4/2, p=0.6875`, `final max_layer_kv_len=2798`）在 96 题上均保持 **`band_matched`**（非严格逐题上限）。

---

## Run 31 · 优先级 2（`FluxMem 128f` 两档预登记一维资源校准，4 视频 12 题，2026-12-08）

提交 `5bc7cc4`，运行 `scripts/run_fluxmem_128f_cal_autodl.sh`（`bfloat16`、`attn_impl=sdpa`、4 视频 12 题清单 `dev4_128f.jsonl`）。6 个新增臂全部 `exit_code = 0`、`12q / 4v`、`non_finite_count = 0`，两份 `calibration_summary.json` 经本地零误差复算确认；资源报告及选型逻辑不使用准确率字段，仅按资源对齐判级：

- **`128f @ 0.25`**（固定 `short=2, medium=4`，`pair_sim ∈ {0.25, 0.30, 0.33, 0.36, 0.40}`；参照均值 `920.0` token / `56.86 MiB`，[cal_025/CALIBRATION_REPORT.md](../../research/results/baselines_2026/fluxmem_128f_cal/cal_025/summary/CALIBRATION_REPORT.md)）：
  - 单调递增：`kept 487.0 → 709.8 → 826.9 → 959.0 → 1093.7`（`kv 33.19 → 45.37 → 51.78 → 59.00 → 66.36 MiB`）。
  - 选定 **`flux_s2_m4_sim036`**：`kept 775 / 959.0 / 1100`，`kv 47.96 / 59.00 / 68.25 MiB`，`ΔKV mean/max = +2.13 / +16.41 MiB`（`+3.75%`，`4/12` 题 / `2/4` 视频超 `+2 MiB`），判级 **`band_matched`**（`17179.7 MiB`，`552.8 / 681.7 ms`）。
- **`128f @ 0.50`**（固定 `short=4, medium=8`，`pair_sim ∈ {0.35, 0.40, 0.45}`；参照均值 `1840.0` token / `107.18 MiB`，[cal_050/CALIBRATION_REPORT.md](../../research/results/baselines_2026/fluxmem_128f_cal/cal_050/summary/CALIBRATION_REPORT.md)）：
  - 单调递增：`kept 1309.4 → 1576.9 → 1753.3`（`kv 78.16 → 92.79 → 102.44 MiB`）。
  - 选定 **`flux_s4_m8_sim045`**：`kept 1257 / 1753.3 / 2062`，`kv 74.70 / 102.44 / 121.30 MiB`，`ΔKV mean/max = -4.74 / +16.41 MiB`（`-4.42%`，`4/12` 题 / `2/4` 视频超 `+2 MiB`），判级 **`band_matched`**（`17589.8 MiB`，`641.1 / 781.8 ms`）。
- **冻结与单次全量约定**：以上两档均为 12 题均值 `band_matched`（非逐题硬上限）；下一步通过 `scripts/run_fluxmem_128f_full96_autodl.sh` 在全量 96 题上各跑一次并直接按实测重新判级，不再回调参数，随后转入优先级 3（模块级 Profile 与有条件合并向量化）。

---

## Run 32 · 优先级 2 收官（`FluxMem 128f` 两档单次全量 96 题与三档 × 三大基线开发集总表，2026-12-08）

提交 `a05fb0a`，运行 `scripts/run_fluxmem_128f_full96_autodl.sh`（`bfloat16`、`attn_impl=sdpa`），归档于 [fluxmem_128f_full96](../../research/results/baselines_2026/fluxmem_128f_full96/flux_128f025_s2_m4_sim036/PAIRED_3CORE_BASELINES.md)。两组均通过 `96` 唯一 `(video_id, question_id)` 键、`32` 视频、`non_finite_count = 0`、全量资源审计与 `compare_runs` 零误差复算：

### A. Run 32 新增两组全量 96 题结果与统一配对检验
- **`flux_128f025_s2_m4_sim036`**（`128f @ 0.25`, `short=2, medium=4, pair_sim=0.36`）：
  - **资源**：`kept 578 / 1066.5 / 1577`，`kv 37.24 / 64.46 / 92.75 MiB`，`ΔKV mean/max = +6.37 / +33.74 MiB`（`+10.97%`，`62/96` 题 / `22/32` 视频超 `+2 MiB`）→ 全量实测降级为 **`unmatched_over_budget`**（按协议不回调参数）。
  - **准确率与耗时**：`39 / 96`（`18322.0 MiB`，`519.9 / 635.8 ms`）。
  - **统一 `128f @ 0.25` 三基线 Holm 表（[PAIRED_3CORE_BASELINES.md](../../research/results/baselines_2026/fluxmem_128f_full96/flux_128f025_s2_m4_sim036/PAIRED_3CORE_BASELINES.md)）**：
    - vs `STC`（`strict_matched`）：`+0.052`（95% CI `[-0.021, +0.135]`，Perm `p=0.3071`，Holm `p=0.6141`，McNemar `10/5, p=0.3018`）
    - vs `VideoMemComp kv800`（`band_matched`）：`+0.010`（95% CI `[-0.052, +0.073]`，Perm `p=1.0000`，Holm `p=1.0000`，McNemar `5/4, p=1.0000`）
    - vs `FluxMem`（`unmatched_over_budget`）：`+0.083`（95% CI `[+0.031, +0.135]`，Perm `p=0.0067`，Holm `p=0.0201`，McNemar `8/0, p=0.0078`）
- **`flux_128f050_s4_m8_sim045`**（`128f @ 0.50`, `short=4, medium=8, pair_sim=0.45`）：
  - **资源**：`kept 1238 / 1924.0 / 2423`，`kv 73.28 / 111.35 / 137.98 MiB`，`ΔKV mean/max = +1.31 / +27.51 MiB`（`+1.19%`，`52/96` 题 / `20/32` 视频超 `+2 MiB`）→ 保持 **`band_matched`**（均值带宽匹配，非逐题硬上限）。
  - **准确率与耗时**：`45 / 96`（`19831.2 MiB`，`604.3 / 725.6 ms`）。
  - **统一 `128f @ 0.50` 三基线 Holm 表（[PAIRED_3CORE_BASELINES.md](../../research/results/baselines_2026/fluxmem_128f_full96/flux_128f050_s4_m8_sim045/PAIRED_3CORE_BASELINES.md)）**：
    - vs `STC`（`strict_matched`）：`-0.010`（95% CI `[-0.062, +0.042]`，Perm `p=1.0000`，Holm `p=1.0000`，McNemar `4/5, p=1.0000`）
    - vs `VideoMemComp kv1850`（`band_matched`）：`+0.021`（95% CI `[-0.031, +0.083]`，Perm `p=0.7577`，Holm `p=1.0000`，McNemar `4/2, p=0.6875`）
    - vs `FluxMem`（`band_matched`）：`+0.031`（95% CI `[-0.021, +0.083]`，Perm `p=0.4467`，Holm `p=1.0000`，McNemar `6/3, p=0.5078`）

### B. 优先级 2 收官总表（32 开发视频 / 96 题，含资源判级，非独立盲测结论）

| 档位 | 方法（配置） | Correct / 96 | Kept Vis 均值 | Final KV 均值 (MiB) | 资源判级（vs 同档候选） | Fwd / Wall (ms) |
|---|---|---:|---:|---:|---|---:|
| **`512f cap1900`** | **我方候选**（`spatial2x2_merge_only`） | **52 / 96** | `1900.0` | `110.04` | `reference` | `2275.8 / 3014.0` |
| `512f cap1900` | `STC`（`gaussian, cap=1900`） | `48 / 96` | `1900.0` | `110.04` | `strict_matched`（`+0.00/+0.00`） | `1351.8 / 1941.9` |
| `512f cap1900` | `VideoMemComp`（`kv=1750`） | `40 / 96` | `1857.4` | `107.71` | `strict_matched`（`-2.33/+1.75`） | `4160.2 / 4716.1` |
| `512f cap1900` | `FluxMem`（`2,4,0.32`） | `45 / 96` | `2421.4` | `138.55` | `unmatched_over_budget`（`+25.91%`, `71/24`） | `2003.0 / 2543.4` |
| **`128f @ 0.25`** | **我方候选**（`spatial2x2_merge_only`） | **47 / 96** | `950.0` | `58.09` | `reference` | `570.2 / 736.3` |
| `128f @ 0.25` | `STC`（`gaussian, 0.25`） | `42 / 96` | `948.0` | `57.98` | `strict_matched`（`-0.11/+0.00`） | `362.1 / 514.8` |
| `128f @ 0.25` | `VideoMemComp`（`kv=800`） | `46 / 96` | `930.9` | `57.04` | `band_matched`（`-1.80%`, `6/2`） | `993.2 / 1118.6` |
| `128f @ 0.25` | `FluxMem`（`2,4,0.36`） | `39 / 96` | `1066.5` | `64.46` | `unmatched_over_budget`（`+10.97%`, `62/22`） | `519.9 / 635.8` |
| **`128f @ 0.50`** | **我方候选**（`spatial2x2_merge_only`） | `48 / 96` | `1900.0` | `110.04` | `reference` | `690.1 / 843.0` |
| `128f @ 0.50` | `STC`（`gaussian, 0.50`） | `49 / 96` | `1900.0` | `110.04` | `strict_matched`（`+0.00/+0.00`） | `455.2 / 614.9` |
| `128f @ 0.50` | `VideoMemComp`（`kv=1850`） | `46 / 96` | `1882.2` | `109.07` | `band_matched`（`-0.89%`, `57/19`） | `875.9 / 1004.7` |
| `128f @ 0.50` | `FluxMem`（`4,8,0.45`） | `45 / 96` | `1924.0` | `111.35` | `band_matched`（`+1.19%`, `52/20`） | `604.3 / 725.6` |

- **收官结论与后续转向**：三档 × 三基线全量对照已收齐：在目标主档 **`512f cap1900`** 上，我方候选（`52/96`）正确数点估计高于三个核心基线，但资源条件不同（VMC平均最终KV更低，FluxMem失配，不能概括为候选预算对每个对手均更严）（对 `strict_matched` 的 `VideoMemComp` Holm `p=0.0315`，对 `strict_matched` 的 `STC` `+4` 题、CI 跨零，对超预算 `25.91%` 的 `FluxMem` `+7` 题）；在 `128f` 两档上仍存在明显取舍（`0.25` 优于 `FluxMem` Holm `p=0.0201`、`0.50` 略低于 `STC` 1 题）。上述结果均基于 32 开发视频且仍待**过程 KV 高水位采集、模块 Profile 与有条件合并向量化、统一预热交错重复测时及 FlashAttention-2 验收**，完成后再上独立盲测集确认。




### Run 30–32 审计补充（2026-12-08）

新增11组预测、7份资源汇总和6份配对表复算一致，详见纠错记录102–103。开发对照收齐，资源校准结束；不是全部满足同一硬上限。上表Fwd/Wall来自跨轮单次运行，只用于诊断，正式性能仍需冻结后统一预热交错重复。FlashAttention-2为兼容性与收益验证选项，不要求不兼容方法强制切换。

逐档Holm每次只覆盖三个对照；若对三档九项作联合声明，九项校正敏感性检查中最小p为0.060294，无p<0.05。不替换原逐档表，也不据此追加开发调参；独立确认须提前约定主档和检验族。

---

## Run 33 · 优先级 3 第一步（`512f` 4 视频 12 题模块级 Profile、过程 KV 高水位与一致性验收，2026-12-08）

提交 `c8c3ecf`，在 `NVIDIA RTX 6000D`（`bfloat16`、`attn_impl=sdpa`、`--warmup-items 1`、`--collect-profile`）上运行 `scripts/run_profile_and_kv_hwm_autodl.sh`（`dev4_512f.jsonl` 4 视频 12 题），归档于 [PROFILE_REPORT.md](../../research/results/baselines_2026/profile_512f_dev4/summary/PROFILE_REPORT.md)。四组均通过 `12q/4v`、`non_finite_count = 0` 及 `profile_summary.json` 本地零误差复算：

### A. 模块耗时拆解（mean / median ms，诊断口径含同步边界，不替代无 profiler 正式交错测时）
| Arm (`512f`, `dev4 12q/4v`, `warmup=1`) | Prep | ViT | Select / Comp | Merge | Prefill | Forward | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`candidate_512f_cap1900`** | `544.9 / 550.2` | `1641.3 / 1623.1` | `206.6 / 205.6` | `84.9 / 84.6` | `213.0 / 210.3` | `2148.8 / 2136.5` | `2693.7 / 2698.3` |
| `stc_512f_cap1900` | `548.8 / 551.2` | `984.6 / 990.2` | `94.3 / 94.2` | `0.0 / 0.0` | `213.1 / 210.7` | `1294.9 / 1300.1` | `1843.8 / 1853.6` |
| `vmc_512f_kv1750` | `561.0 / 556.1` | `1640.5 / 1612.6` | `1316.2 / 1349.0` | `0.0 / 0.0` | `1080.9 / 1106.0` | `4045.2 / 4076.8` | `4606.2 / 4629.4` |
| `flux_512f_s2_m4_sim032` | `550.0 / 554.2` | `1631.8 / 1613.6` | `89.6 / 93.3` | `0.0 / 0.0` | `209.5 / 221.7` | `1933.8 / 1935.4` | `2483.7 / 2482.4` |

- 注：`vmc_512f_kv1750` 内部拆分：`stage1_ms = 443.1`、`kv_compress_ms = 873.1`、`prefill_ms = 1080.9`（逐块与压缩开销为主因）。

### B. 最终 KV vs 边界观测过程 KV 高水位及一致性复现
| Arm | Final KV mean/max (MiB) | Obs Peak KV mean/max (MiB) | Final / Obs Layer | Peak Stage | Peak GPU (MiB) | Parity Max \|ΔLogit\| / Flips |
|---|---:|---:|---:|---|---:|---:|
| `candidate_512f_cap1900` | `110.46 / 115.99` | `110.46 / 115.99` | `2121 / 2121` | `single_pass_prefill` | `19409.8` | `0.000000` / `0` |
| `stc_512f_cap1900` | `110.46 / 115.99` | `110.46 / 115.99` | `2121 / 2121` | `single_pass_prefill` | `18858.3` | `0.000000` / `0` |
| `vmc_512f_kv1750` | `109.08 / 112.38` | `109.10 / 112.38` | `4194 / 4194` | `after_chunk_append` | `19406.1` | `0.250000` / `0` |
| `flux_512f_s2_m4_sim032` | `109.27 / 139.40` | `109.27 / 139.40` | `2549 / 2549` | `single_pass_prefill` | `19466.0` | `1.875000` / `5` |

### C. 关键发现与后续决策依据
1. **瓶颈定位（候选 vs `STC` 前向差 `+853.9 ms`）**：
   - **`ViT` 占 `+656.7 ms`（76.9%）**：`STC` 借缓存复用将 ViT 压至 `984.6 ms`，我方与 VMC/FluxMem 均为全量 ViT（`1631.8–1641.3 ms`）。
   - **选择 vs 剪枝占 `+112.3 ms`（13.2%）**：`206.6` vs `94.3 ms`。
   - **合并仅占 `+84.9 ms`（9.9%）**：仅占我方前向 `4.0%`、总请求 `3.1%`；`Prefill`（`213.0` vs `213.1 ms`）与 `Prep`（`544.9` vs `548.8 ms`）几乎无差异。
   - **对第二步优化的指示**：与研究方向预判一致，纯合并向量化（上限 `< 85 ms`）无法弥补全量 ViT 与缓存复用 ViT 的 `+656.7 ms` 差距，但若单独实施只需极小改动即可在验收口径一内验证；是否实施需权衡工程收益与不开启新 ViT 复用分支的约束。
2. **过程 KV 高水位**：`VideoMemComp` 边界采样峰值（`109.10 / 112.38 MiB`，`after_chunk_append`）与最终 KV（`109.08 / 112.38 MiB`）几乎重合，仅说明被采样的主缓存边界未见明显增长；未包含压缩内部代理缓存副本及新旧缓存并存，不能据此判断全过程KV驻留峰值。
3. **一致性尚未全部通过**：Candidate与STC相对旧归档logits零差、零翻转；VMC最大差0.25、零翻转，仅能确认答案一致。FluxMem相对Run30同12题保留量全部变化，最大logit差1.875、5题翻转。历史Run29/30也存在保留量漂移，但尚无固定输入/特征、随机状态、预热和profile开关控制，不能据此排除本轮打点影响或归因上游随机算子。

### Run33审计补充

四组原始预测与profile_summary复算一致，41项相关测试通过。VMC观测值仅为主缓存边界统计，不包括_compress_kv_cache内显式深拷贝的代理缓存及重建时并存缓存；故全过程总驻留KV仍缺测量。observed_peak_max_layer_kv_len随字节峰值更新，不是独立的全边界层长最大值。原始记录保留不改，详见纠错记录104–106。

下一步先补FluxMem/VMC一致性控制、KV采样范围和验收门禁；不直接宣布进入正式冻结。Profile定位结论可用于安排优先级，合并向量化为可选项，FA2与无诊断交错测时尚未完成。

---

## Run 34：`FluxMem` 受控一致性定位与 `Video-MemComp` 全过程去重 KV 存储采样（`dev4_512f`, `289fb73` / `f003d84`, 2026-12-08）

- **实验目的**：落实 [纠错记录](../../纠错记录.md) 104–106 与 [研究方向](../../研究方向.md) 顺序 2，在固定 4 开发视频 / 12 题（`dev4_512f.jsonl`，`bfloat16`，`sdpa`，`torch 2.12.1+cu130`，`transformers 5.24.1`，`FluxMem@6fdbf65`）上：
  1. 对 `FluxMem` 逐一控制输入/视觉特征哈希、逐题重置 Python/NumPy/Torch/CUDA 种子、逐题全新 `FluxMem` 对象、`warmup=0/1` 与 `collect_profile` 开关，定位 5/12 翻转根因；
  2. 对 `Video-MemComp` 比较同输入同版本 `collect_profile=False` vs `True`，并补采 `_compress_kv_cache` 显式代理副本、代理 prefill 与缓存重建交接处的去重同时存活 KV 存储字节与独立最大层长峰值。
- **归档路径**：[parity_and_vmc_kv_diag_dev4/summary/DIAG_REPORT.md](../../research/results/baselines_2026/parity_and_vmc_kv_diag_dev4/summary/DIAG_REPORT.md)（全部 8 组 12/12 完整、零非有限，本地复算与 `diag_summary.json` 逐字段零差）。

### A. 受控两两对照结果

| 对照 | Q | Pred Flips | Max `|ΔLogit|` | Max `|ΔKeptVis|` | Input Hash | VisFeats Hash | KeptIdx Hash | CompEmbeds Hash |
|---|---:|---:|---:|---:|---|---|---|---|
| `flux_repeat_r1_vs_r2`（同输入、seed=42、逐题新对象、w=0、no_prof） | `12` | `1` | `2.250000` | `248` | `12/12` | `12/12` | `0/12` | `0/12` |
| `flux_fresh_vs_reuse`（新对象 vs 复用对象） | `12` | `2` | `1.375000` | `197` | `12/12` | `12/12` | `0/12` | `0/12` |
| `flux_w0_vs_w1`（warmup=0 vs 1，预热后重置种子） | `12` | `3` | `2.000000` | `259` | `12/12` | `12/12` | `0/12` | `0/12` |
| `flux_noprof_vs_prof`（no_prof vs collect_profile） | `12` | `4` | `1.500000` | `182` | `12/12` | `12/12` | `0/12` | `0/12` |
| `flux_seed42_vs_seed43`（seed=42 vs 43） | `12` | `1` | `1.250000` | `183` | `12/12` | `12/12` | `0/12` | `0/12` |
| `flux_ref30_vs_s42_r1`（相对 Run 30 归档） | `12` | `2` | `1.125000` | `316` | `-` | `-` | `-` | `-` |
| `vmc_noprof_vs_prof`（同输入同版本 profile 开关） | `12` | `0` | `0.375000` | `0` | `-` | `-` | `-` | `-` |
| `vmc_ref29_vs_noprof`（同为 no_prof 相对 Run 29 归档） | `12` | `0` | `0.250000` | `0` | `-` | `-` | `-` | `-` |

- `FluxMem` 6 组在 12 题上正确数分布 `5/12–6/12`，均值最终 KV `108.03–111.91 MiB`（`kept_mean = 1855.6–1926.6`）；`VMC` 两组均为 `5/12`、`kept_mean = 1874.8`、`kv_mean = 109.08 MiB`（`max|Δstage1_kept| = 3`，`max|Δkv_compress_calls| = 0`，`max|Δkv_mib| = 0.000000`）。

### B. `Video-MemComp` 全过程显式 KV 驻留明细（主缓存 vs 去重同时存活存储 vs Allocator 峰值）

- **最终主缓存 KV**（mean / max）：`109.08 / 112.38 MiB`
- **观测主缓存峰值 KV**（mean / max）：`109.10 / 112.38 MiB`（`after_chunk_append`）
- **观测同时存活去重 KV 存储峰值**（mean / max）：**`309.61 / 316.42 MiB`**（`at_cache_rebuild_handoff`，达最终主缓存的 **`2.84×`**）
- **独立单层最大长度峰值**：`4194`（`after_chunk_append`，与最终最大层长一致）
- **PyTorch Allocator 显存峰值**（max）：`19409.3 MiB`

| 采样阶段 | 事件数 | 最大主缓存 KV (MiB) | 最大同时存活去重 KV 存储 (MiB) | 最大单层长度 |
|---|---:|---:|---:|---:|
| `after_chunk_append` | `540` | `112.38` | `112.38` | `4194` |
| `before_compress` | `516` | `110.25` | `110.25` | `4167` |
| `after_proxy_clone` | `357` | `110.25` | `220.50` | `4167` |
| `after_proxy_prefill` | `357` | `110.25` | `220.72` | `4167` |
| `at_cache_rebuild_handoff` | `357` | `95.70` | `316.42` | `3902` |
| `after_compress` | `357` | `95.70` | `95.70` | `3902` |
| `final` | `12` | `112.38` | `112.38` | `4194` |

### C. 实证结论
1. **#104 定位进展（尚未根因闭环）**：在 `input_ids`（`12/12`）与 `vis_feats`（`12/12`）逐位一致、逐题全新 `FluxMem` 对象、逐题重置 Python/NumPy/Torch/CUDA 种子、无 warmup、无 profile 的严格重复（`flux_repeat_r1_vs_r2`）下，`fluxmem_algo.process_memory_streaming`（`6fdbf65`）输出立刻产生 `0/12` 哈希一致、`max |ΔKeptVis| = 248`、`max |ΔLogit| = 2.25` 与 `1/12` 预测翻转。当前证据将漂移重点定位到压缩路径，常规种子设置未实现复现；对象复用、预热和profile不是漂移的必要条件，但其附加影响尚未排除。后续正式/独立评测中应对 `FluxMem` 预登记固定重复次数并报告分布（不挑选最佳单轮）。
2. **#105 测量闭环**：`Video-MemComp` 虽然最终主缓存逻辑 KV 为 `109.08 MiB`，但在 `_compress_kv_cache` 的深拷贝（`220.50 MiB`）与重建交接瞬间（`309.61 / 316.42 MiB`），显式存活的去重 KV 存储峰值接近最终主缓存的 `2.84×`。主缓存逻辑量、去重同时存活存储量与 allocator 峰值已完全分列并留存逐阶段事件证据。
3. **#106 VMC 数值波动定位**：同输入同版本 `vmc_noprof_vs_prof`（`0.375 / 0 翻转`）与同为 `no_prof` 的 `vmc_ref29_vs_noprof`（`0.250 / 0 翻转`）量级一致，且伴随 `stage1_kept_vis_tokens` 最多 `3` token 的 BF16 边界抖动（最终 `kv_mib` 与 `kv_compress_calls` 零差），尚不能确认非collect_profile引入；缺同版本同条件重复与中间特征对照，BF16边界抖动仍为待验证解释。

### Run34审计补充

8项配对及KV事件汇总复算一致，46项相关测试通过。指定显式缓存的驻留采样缺口已主要补齐，但独立层长指标仍指主缓存。Run34诊断脚本未调用strict-gate，不是正式PASS证书。先补FluxMem完整压缩调用重复与VMC同条件重复/中间阶段摘要，再决定随机性协议与是否补跑受影响正式档；详见纠错记录104–107和研究方向文末。

---

## Run 35（2026-12-08，`77d1cdc`）：`FluxMem`（#104）与 `Video-MemComp`（#107）最小根因诊断

- **环境与输入**：`NVIDIA GeForce RTX 5090`、`PyTorch 2.12.1+cu130`、`Transformers 5.24.1`、`Qwen2.5-VL-7B-Instruct`（`bfloat16`、`sdpa`）、`FluxMem@6fdbf65`。使用 `diagnose_root_cause.py` 对固定单题完整序列化输入包执行逐位克隆（`torch.equal` 断言）重复与逐阶段探针，产物归档于 [ROOT_CAUSE_REPORT.md](../../research/results/baselines_2026/root_cause_diag_run35/ROOT_CAUSE_REPORT.md) 与 [root_cause_summary.json](../../research/results/baselines_2026/root_cause_diag_run35/root_cause_summary.json)。

### A. `FluxMem`（#104）根因定位（`2LDriAWltwM / 883-1`，`seed=42`）
- **非确定性 GPU 重复**：在逐位一致输入与全新 `FluxMem` 对象下，`gpu_r1` vs `gpu_r2` 首个调用栈分歧点为 `step=3, method=_frame_grids`（`args_match=True`, `reason=same_args_different_output`），导致 `OutSeq = 1961 vs 1985`、`Pred = D vs B`（发生翻转）。
- **静态源码扫描（5 处命中）**：上游 `fluxmem.py` / `utils.py` 中**无任何 Python / NumPy / PyTorch 显式随机数调用**，命中算子包括 `fluxmem.py` 第 164/557 行 `torch.unique` 与第 564/566 行 `index_add_`（以及 `utils.py` 第 24 行 `torch.empty`）。
- **确定性模式与 CPU 对照**：开启 `torch.use_deterministic_algorithms(True, warn_only=True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8` 后，`gpu_det_r1`、`gpu_det_r2` 与 `cpu_r1`、`cpu_r2` **四次运行输出完全逐位一致**（`OutSeq = 1919`、`CompEmbeds Hash = fb6ff0f74e28eaf2`、`KeptIdx Hash = f5676f95928cfa4e`）。
- **边界说明**：开启 `warn_only=True` 时，PyTorch 仍对 `_histc_cuda`（浮点输入）发出 1 条无确定性实现警告；当前仅在单题 `883-1` 上验证了确定性闭合，仍需在完整 `dev4_512f` 12 题上用 `--deterministic` 通过 `summarize_profile --require-refs --strict-gate` 实测验收，不能仅凭单题外推。

### B. `Video-MemComp`（#107）根因定位（`2LDriAWltwM / 883-3` & `1wzgMHrkrys / 779-2`）
- **非确定性交错重复**：在两题逐位一致输入上，纯同条件重复 `noprof_r1 vs noprof_r2` 即在 `stage1_chunks` 阶段产生分歧（`883-3` `max |ΔLogit| = 0.125`、`stage1_kept = 5893` 相同但特征哈希不同；`779-2` `max |ΔLogit| = 0.500`），证实数值差源自 `Stage 1` 内部 CUDA 非确定性原子累加（`_bipartite_merge_single` 中 `index_add_`），而非 `collect_profile` 开关。
- **确定性模式闭环**：开启 `torch.use_deterministic_algorithms(True, warn_only=True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8` 后，**零确定性算子警告**，两题 `det_noprof_r1 vs det_noprof_r2` 从 `Stage 1` → `Stage 2` → `Final KV` → `Logits` 全部逐位一致（`first_divergence_stage = none`、`max |ΔLogit| = 0.000000`、`pred_flip = False`）。

---

## Run 36（2026-12-08，`1321a15`）：`dev4_512f` 12 题确定性严格门禁验收（`PASS`）

- **门禁命令与退出码**：显式执行 `python -m research.visual_memory.summarize_profile --arm FluxMem=.../flux_det_r2_prof/predictions.jsonl --ref FluxMem=.../flux_det_r1_noprof/predictions.jsonl --arm VideoMemComp=.../vmc_det_prof/predictions.jsonl --ref VideoMemComp=.../vmc_det_noprof/predictions.jsonl --require-refs --strict-gate --max-pred-flips 0 --max-logit-diff 0.0`（`CUBLAS_WORKSPACE_CONFIG=:4096:8`），**`EXIT_CODE = 0`**，**`Overall Gate: PASS`**。完整产物归档于 [PROFILE_REPORT.md](../../research/results/baselines_2026/deterministic_gate_dev4_run36/gate_summary/PROFILE_REPORT.md)、[profile_summary.json](../../research/results/baselines_2026/deterministic_gate_dev4_run36/gate_summary/profile_summary.json) 与 [gate_invocation.txt](../../research/results/baselines_2026/deterministic_gate_dev4_run36/gate_summary/gate_invocation.txt)。
- **`FluxMem`（`r1 no_prof` vs `r2 prof`，`--deterministic --seed 42 --reset-seed-per-item --fresh-algo-per-item --warmup-items 1`）**：
  - 12/12 题：`Missing Logits = 0`、`Non-Finite = 0`、**`Max |ΔLogit| = 0.000000`**、**`Pred Flips = 0`**、`Gate = PASS`；
  - `acc = 5 / 12`、`Final KV = 100.12 / 123.59 MiB`（较 Run 34 非确定性 `108–112 MiB` 明显下移）、`Forward = 2695.1 ms (no_prof) / 2818.3 ms (prof)`（`Wall = 3376.5 / 3520.3 ms`、`Peak GPU = 19894.0 MiB`）。
- **`Video-MemComp`（`no_prof` vs `prof`，`--deterministic --warmup-items 1`）**：
  - 12/12 题：`Missing Logits = 0`、`Non-Finite = 0`、**`Max |ΔLogit| = 0.000000`**、**`Pred Flips = 0`**、`Gate = PASS`；
  - `acc = 5 / 12`、`Final KV = 109.08 / 112.38 MiB`、`Live Storage KV = 309.61 / 316.42 MiB`（`at_cache_rebuild_handoff`）、`Forward = 5831.5 ms (no_prof) / 5803.3 ms (prof)`（`Wall = 6533.5 / 6500.7 ms`、`Peak GPU = 19409.2 MiB`）。

---

## Run 37（2026-12-08，`54e6ebd`）：主档 `512f` 96 题确定性补测与 `FlashAttention-2` 实机验收

### A. 主档 `512f` 96 题确定性补测（`--deterministic --attn-impl sdpa`）
- **`FluxMem (2, 4, 0.32)`**（`--seed 42 --reset-seed-per-item --fresh-algo-per-item --warmup-items 1`）：
  - `47 / 96`（`49.0%`）、`mean_kv_mib = 129.61 MiB`（相对候选 `110.04 MiB` 高 `+17.78%`，仍属 `unmatched`）、`kept_vis = 2257.9`、`Forward = 2827.0 ms`、`Wall = 3496.3 ms`、`Peak GPU = 19644.2 MiB`；归档见 [flux_512f_96q_det/summary.json](../../research/results/baselines_2026/det_96q_and_fa2_run37/flux_512f_96q_det/summary.json)。
- **`Video-MemComp (kv1750)`**（`--warmup-items 1`）：
  - `40 / 96`（`41.7%`）、`mean_kv_mib = 107.71 MiB`（`strict`）、`kept_vis = 1857.4`、`Forward = 5892.1 ms`、`Wall = 6570.2 ms`、`Peak GPU = 19413.3 MiB`；归档见 [vmc_512f_96q_det/summary.json](../../research/results/baselines_2026/det_96q_and_fa2_run37/vmc_512f_96q_det/summary.json)。
- **主档 `512f` 96 题配对统计（候选 `52/96` vs 三基线，归档于 [COMPARE_512F_96Q_DET.md](../../research/results/baselines_2026/det_96q_and_fa2_run37/compare_512f_det/COMPARE_512F_96Q_DET.md)）**：
  - vs `STC`（`48/96`）：`Mean ΔAcc = +0.042`（95% CI `[-0.021, +0.104]`、`Perm. p = 0.3567`、`Holm p = 0.3567`、McNemar `9 / 5, p = 0.4240`）；
  - vs `VideoMemComp`（确定性 `40/96`）：`Mean ΔAcc = +0.125`（95% CI `[+0.052, +0.198]`、`Perm. p = 0.0052`、`Holm p = 0.0156`、McNemar `16 / 4, p = 0.0118`）；
  - vs `FluxMem`（确定性 `47/96`）：`Mean ΔAcc = +0.052`（95% CI `[+0.000, +0.104]`、`Perm. p = 0.1275`、`Holm p = 0.2550`、McNemar `6 / 1, p = 0.1250`）。

### B. `FlashAttention-2` 实机验收结果
- 环境探测（[env_probe.txt](../../research/results/baselines_2026/det_96q_and_fa2_run37/fa2_acceptance/env_probe.txt) / [STATUS.txt](../../research/results/baselines_2026/det_96q_and_fa2_run37/fa2_acceptance/STATUS.txt)）：`NVIDIA GeForce RTX 5090`（`capability (12, 0)`）、`torch 2.12.1+cu130`、`cuda 13.0` 环境下 `flash_attn: NOT_INSTALLED`（`FA2_STATUS=UNAVAILABLE`, exit code 2）。
- 按既定验收口径，**正式锁定 `sdpa` 为全部四方法共同可用且语义一致的唯一冻结后端**。

---

## Run 38（2026-12-08，`e18f6b2`）：冻结配置无诊断 3 轮交错（未完全位置平衡）重复测时（`dev4_512f`）

- **测时条件**：基于 [2026-12-08-frozen-protocol.md](2026-12-08-frozen-protocol.md) 冻结配置，`collect_profile=False`、`warmup_items=1`、`sdpa`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`（`VideoMemComp` 与 `FluxMem` 启用 `--deterministic`），按 3 轮交错（未完全位置平衡）顺序测量 4 视频 / 12 题。全部 4 臂均通过 `Clean=YES` 检查，且 3 轮间均实现 **`Round Flips = 0`、`Max |ΔLogit| = 0.000000`**。归档见 [TIMING_REPORT.md](../../research/results/baselines_2026/interleaved_timing_dev4_run38/summary/TIMING_REPORT.md) 与 [timing_summary.json](../../research/results/baselines_2026/interleaved_timing_dev4_run38/summary/timing_summary.json)。

| 方法 | 轮次 | Forward med (IQR) [min–max] ms | Wall med (IQR) [min–max] ms | Peak GPU (MiB) | KV mean/max (MiB) | 轮间翻转 / Max `|ΔLogit|` |
|---|---:|---|---|---:|---|---:|
| `Candidate` | `3` | `2208.8 (179.5) [2075.1–2402.2]` | `2923.3 (207.0) [2754.0–3127.2]` | `19409.8` | `110.46 / 115.99` | `0 / 0.000000` |
| `STC` | `3` | `1298.0 (34.3) [1215.4–1510.9]` | `2001.6 (87.6) [1840.7–2204.6]` | `19193.4` | `110.46 / 115.99` | `0 / 0.000000` |
| `VideoMemComp` | `3` | `5822.8 (388.8) [5281.9–6141.5]` | `6505.9 (424.4) [6004.6–6844.3]` | `19409.3` | `109.08 / 112.38` | `0 / 0.000000` |
| `FluxMem` | `3` | `2767.5 (201.4) [2634.1–2978.1]` | `3454.7 (168.9) [3283.4–3665.1]` | `19436.9` | `100.12 / 123.59` | `0 / 0.000000` |

- **延时对比结论**：在无诊断正式条件下，冻结候选（`2208.8 ms` 前向中位数）较 `FluxMem`（`2767.5 ms`）前向快 **`1.25×`**，较 `VideoMemComp`（`5822.8 ms`）前向快 **`2.64×`**，较开启 ViT 特征缓存复用的 `STC`（`1298.0 ms`）慢 `+910.8 ms`。

---

## Run 39（2026-12-08，`c735419`）：独立长视频一次性盲测确认（60 视频 / 180 题，Cycle 1 结项）

- **历史ID不重叠的盲测集**：`60 videos / 180 questions`，严格排除全部 `116` 个历史试点、开发与诊断视频（`overlap_count = 0`），清单 SHA-256 `3524de4f52479c35d334b845e07a4c526120dd61a1721a10f4c693be06b22f43`。完整归档见 [BLIND_SUMMARY.md](../../research/results/baselines_2026/blind_long_512f_run39/summary/BLIND_SUMMARY.md)、[blind_manifest_audit.json](../../research/results/baselines_2026/blind_long_512f_run39/summary/blind_manifest_audit.json) 与 [compare_blind_512f.json](../../research/results/baselines_2026/blind_long_512f_run39/summary/compare_blind_512f.json)。

### A. 四方法准确率、独立集资源重分级与实测耗时

| 方法 | 正确数 / 总题数（Acc） | Mean Kept Vis | Mean KV (MiB) | ΔKV vs Cand | Resource Tier | Forward (ms) | Wall (ms) | Peak GPU (MiB) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `Candidate` | `96 / 180 (53.3%)` | `1900.0` | `110.43` | `+0.00%` | `reference` | `2235.8` | `2914.4` | `19413.0` |
| `STC` | `98 / 180 (54.4%)` | `1900.0` | `110.43` | `+0.00%` | `strict_matched` | `1325.6` | `2009.4` | `19415.1` |
| `VideoMemComp` | `102 / 180 (56.7%)` | `1871.3` | `108.86` | `-1.42%` | `strict_matched` | `5890.5` | `6575.7` | `19423.8` |
| `FluxMem` | `97 / 180 (53.9%)` | `2223.1` | `128.10` | `+16.00%` | `unmatched_over_budget` | `2851.6` | `3540.0` | `19875.4` |

### B. 预登记主检验族配对检验（Holm-Bonferroni 校正）

| 对比（`StreamingZeroProbe_spatial2x2_merge_only` @ 0.125） | Mean ΔAcc | 95% Bootstrap CI | Perm. p | Holm p | McNemar (`n10/n01`, p) |
|---|---:|---|---:|---:|---:|
| vs `STC` | `-0.011` | `[-0.072, +0.050]` | `0.8608` | `1.0000` | `16 / 18, p=0.8642` |
| vs `VideoMemComp` | `-0.033` | `[-0.106, +0.033]` | `0.4453` | `1.0000` | `18 / 24, p=0.4408` |
| vs `FluxMem` | `-0.006` | `[-0.067, +0.056]` | `1.0000` | `1.0000` | `14 / 15, p=1.0000` |

### C. Cycle 1 结项结论
- 在排除 116 个历史视频后的 60 个独立长视频（180 题）上，开发集（32 视频）中 `Candidate` 对三大基线的准确率优势**未能复现**（`VideoMemComp 56.7%` > `STC 54.4%` > `FluxMem 53.9%` > `Candidate 53.3%`，三组 Holm 校正后均 `p = 1.0000`）。
- 严格遵守预注册盲测纪律，**不根据盲测结果回调任何参数**，Cycle 1（Blind Zero-Probe 空间选择线）正式结项并完整封存；后续所有新方法设计作为 Cycle 2（新开发周期）展开。

### Run35–39审核口径补充（2026-12-08）

独立确认未支持准确率超越，不能解释为已证明劣于或等效。Run38统计先逐题取三轮中位数再跨题汇总，IQR不是轮间测量噪声区间；速度比限定为冻结确定性配置与4开发视频。约310MiB VMC过程KV是开发子集诊断值，不是60视频盲测实测。Run39本地ID排除复核通过，原始manifest尚需从云端补档重算SHA。“未安装FA2”不是FA2性能验收。后续Cycle2以研究方向文末为准，问题108–110已记入纠错记录。

---

## Run 40（2026-12-08，`8e432c4`）：Cycle 2 小批预验（`dev7` 21 题，`--query-weight 0.5` vs `0.0`）—— 负结果止损

- **实验范围与本地核验**：基于 `dev32` 失败分解（[FAILURE_DECOMPOSITION.md](../../research/results/baselines_2026/dev32_failure_decomposition/FAILURE_DECOMPOSITION.md)），选取覆盖全部 9 道 `selection_loss_full512_right` 错题的 7 个开发视频 / 21 题（`manifests/dev7_selection_loss_512f.jsonl`，`manifest_sha256=29170dd0931ac0b882ad71b398e831a062a89ddc65c90f8efed59632597a5aae`，**零使用 Run 39 盲测视频**）。单变量对比 `StreamingZeroProbe_spatial2x2_merge_only` 在 `--query-weight 0.0`（`qw000`）与 `--query-weight 0.5`（`qw050`，使用第 0 层 `embed_tokens` 问题嵌入与 post-ViT 视觉特征的最大 token 余弦相关性并做 `[0, 1]` min-max 归一化）的差异。本地已完成清单 SHA-256、21 题键完整性、4 选项有限 logits、正误标记与全部汇总均值复算校验（均通过）。归档见 [cycle2_dev7_summary.json](../../research/results/baselines_2026/cycle2_query_score_dev7_run40/summary/cycle2_dev7_summary.json) 与 [CYCLE2_DEV7_REPORT.md](../../research/results/baselines_2026/cycle2_query_score_dev7_run40/summary/CYCLE2_DEV7_REPORT.md)。

| Arm | Correct / 21 | Acc | `selection_loss` 挽回 | Gained / Lost QIDs | Mean Merged Dropped | `select_ms` | `forward_ms` | `wall_ms` | `kv_mib` | Max Peak GPU (MiB) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `qw000` (`query_weight=0.0`) | `7 / 21` | `33.3%` | - | - | `6233.14` | `278.15` | `2259.2` | `2955.6` | `110.45` | `19405.8` |
| `qw050` (`query_weight=0.5`) | `6 / 21` | `28.6%` | `1 / 9` (`0iED5BojTMI/780-3`) | Gain: `780-3` / Loss: `883-2`, `856-1` | `6621.24` | `280.04` | `2238.4` | `2940.2` | `110.45` | `19415.1` |

- **回归对照核验（`qw000` vs 96q 归档）**：`qw000` 与历史 96 题归档在全部 21 题上保持完全一致的 `kept_per_tgrid` 与 `merged_dropped_tokens`，跨 21 题最大 logit 差仅 `0.250`；唯一的预测翻转 `0kRsiSdDFYg/884-1`（标答 `C`）为两个错误选项之间 `0.125`（1 ULP）的 `bfloat16` 边界平手切换（归档 `A=24.125, B=24.250 -> B`；`qw000` `A=24.125, B=24.125 -> A`）。
- **机制诊断与止损结论（STOP）**：
  1. `qw050` 仅增加 `+1.89 ms` 选择耗时（通过 `<=20 ms` 门禁），但导致全部 `21 / 21` 题的 `kept_indices_sha256_16` 发生扰动、平均被合并丢弃 token 数从 `6233.14` 升至 `6621.24`，最终仅挽回 `1 / 9` 道 `selection_loss` 题（`0iED5BojTMI/780-3`），同时引入 `2` 道原本做对题目的退化（`2LDriAWltwM/883-2`、`3HEYqZgC4ko/856-1`，净变 `-1` 题）；
  2. 待验证的机制解释（本轮未作归因实验）：第 0 层 `embed_tokens` 文本嵌入与 post-ViT 视觉隐状态尚未经历 LLM 跨模态对齐，且 `[0, 1]` min-max 拉伸在平坦余弦分布上放大噪声、扭曲原本时间覆盖；
  3. **执行止损（STOP）**：立即停止第 0 层 `--query-weight` 方案，**不扩展至 `dev32` 96 题，也不对第 0 层嵌入做权重网格搜索**。

### Run40审计补充

两臂原始汇总和改善/退化名单核对一致，17项相关测试通过。保留STOP决策，不扩展当前Layer0配置或权重网格；这不是证明所有问题相关选择无效。dev7为错误富集诊断集，selection_loss为完整输入与压缩预测差异代理，未验证证据丢失。查询实际包含问题和所有选项；单轮+1.89ms不代表稳定性能门禁通过。Run39清单SHA已独立复算通过，旧缺档待办关闭。下一步推荐先暂停新GPU跑批并整理导师立项汇报（方向C），浅层跨模态对齐问题评分（方向A）做可行性准备，免代理克隆的轻量层级KV压缩（方向B）保留备选，详见研究方向和纠错记录111–114。

## Run 41–42 结果与 Run 43 验证计划（2026-12-12）

Run 41（4977fbc）在 dev32 的 18 个视频、25 道翻转题上，保留全部视觉特征并联合处理位置后从 9/25 变为 20/25。该子集按答案筛选，不能外推整体收益。

Run 42（362bf8d）在 dev32 的 32 视频、96 题、4 排列上完成 3072 条记录。256 个时间网格只有 43 个连续时间值（15–57），连续编号未改变时间坐标，八组仅四种有效设置。视频后所有位置加 33 后，全量原排列 45→62，四排列平均 52.08%→60.94%；1900 原排列 52→52，平均 54.95%→55.21%。两者收益相差 8.59 个百分点。排除 Run 41 的题后全量仅增 4.58 个百分点，按视频重采样区间跨零。原 16 道压缩收益题有 15 道平移后全量也正确。尚未证明坐标重叠有害或位置调整能改善压缩。

### Run 43（预登记，待云端实测）

沿用 Run 42 清单、模型、bf16、SDPA、4 次循环排列。运行 bash scripts/run43_position_scan_autodl.sh。A 全量，B/C/D 分别为 1900/3800/7680，预算内固定特征及保留索引。为排除跨批差异，重跑 A1/A3/B1/B3。共 18 个条件，96×4×18=6912 条，每视频 216 条。

- E6 全量起点扫描 25、33、41、50、58、66、90、122。1 为原始 25，3 为 58，其他以 p 加起点标记。扫描为探索性分析，不将开发集最高点当成确认结果。
- E7 四预算配对比较 58 与 25。先看全量与 1900 的收益差，再观察两档中间预算。预算变化同时影响信息量和序列长度。
- E8 A/B 各加 text 和 time2。text 保留 vision_end 原位，仅平移此后整个后缀（含问题、选项和回答提示）33，和 3 比较结束标记效应。time2 仅将视觉时间值改为 15+2×(t−15)，保留重复关系与后文原位。该干预也改变视觉和文本的相对距离。
- 校验清单哈希、原始坐标范围、结束标记及实际保留序列的位置哈希。每视频 NPZ 保存首题原排列位置及索引。按题平均四排列后按视频配对 bootstrap 2000 次，另报原排列和逆映射稳定性。原排列 A1/B1 核对历史 logits。各区间未做多重校正，Run 39 保持封存。
- 本地 19 项测试及 Bash 语法检查通过。归档 32 视频首题各四个条件的 128 个位置哈希均复现。该核验不含新 GPU 推理。

## Run 43 实测与 Run 44 机制验证（2026-12-12）

Run 43（b3850d3）dev32 共 6912 条，四组复跑与 Run 42 的 1536 条 logits 一致。全量后文起点 25 为 52.08%，41/50 为 61.98%，58 为 60.94%。仅平移结束标记后文本为 61.20%。25→58 对全量、7680、3800、1900 的收益分别为 +8.85、+2.60、−2.08、+0.26 pp。开发集探索不构成独立验证。883-1 在两种起点下均从 7680 四次全对变为 3800 四次全错。

Run 44 用于判断同预算压缩能否受益。单独改变位置不能证明压缩模块的贡献。脚本 scripts/run44_autodl.sh，结果按视频续跑。

- e9：dev32 512 帧，Full 与 7680，保持 vision_end 固定，后缀原位或 T/H/W/HW/THW 加 33。96 题 × 4 排列 × 12 条件 = 4608 条。报告题内平均准确率、逆映射稳定性、视频成簇配对区间。优先 THW 对原位及 THW 对 T/HW。单轴打破文本三轴一致性，仅作机制干预。
- e10：冻结全量原位、后缀固定 +33、按视觉最大时间值+1与结束标记位置之差平移后缀。先比较自适应与原位，再与固定比较。256 和 384 帧共用 32 个未用长视频、96 题，种子 44，两档各 1152 条。排除历史与 Run 39，不能用旧视频填补。这里改变采样帧数，不能据此声称跨视频时长泛化。实际位置重复时停止。仅属机制验证，样本以后不得再作独立确认。
- preview 与 e11：先用三道开发题的 512 帧预览人工标注。regions.json 每题一个列表，每个区域为 [首帧,末帧,x0,y0,x1,y1]，0 起始、含末帧，矩形为原帧宽高归一化坐标。按每两帧一时间网格及相交空间单元取并集。E11 固定原位，对照 Full、3800 原方法、同索引关闭合并、证据恢复、五个随机恢复种子。随机对照不补证据，和证据组共同移除同一批非标注 token，重新做相同合并。3×4×9=108 条，以单题相对随机均值的变化为诊断；置换还改变 token 的位置分布。不得将使用标注的恢复作为可部署方法。
- 本地 22 项测试与 Bash 语法通过。Run 43 的 32 份首题坐标上，两个预算每组均有六个不同位置哈希，96 个已知参照匹配。未执行云端 GPU。无真实标注与独立清单前不报告 E10/E11 成绩。

## Run 44 E11 配对前检查与补充对照 E11m（2026-12-12）

[E9](../../research/results/baselines_2026/cycle2_axis_controls_dev32_run44_e9/E9_ANALYSIS.md) 的 7680 五项增益区间均跨零。沿用原位，检查 [E11 标注](../../research/results/baselines_2026/cycle2_evidence_dev3_run44_e11/ANNOTATIONS.md) 与时间分布。下表仅重放 Run 43 的 C（3800）与 D（7680）索引。原恢复组的新增格全部在标注时段，随机组极少落在这些时段。即使原 E11 恢复成功，也可能来自对相应时段的集中采样。

|题目|原恢复新增格 / 时间网格数|原随机五种子落入标注时段的新增格数|D 保留且 C 缺失的标注格|E11m 每侧可配对格数|两侧不同索引集合数（内 / 外）|
|---|---|---|---:|---:|---|
|883-1|91 / 3|1、0、0、0、0|60|16|5 / 1|
|779-2|79 / 5|1、0、1、0、4|68|56|5 / 5|
|700-2|266 / 9|6、3、2、4、3|88|27|5 / 5|

在 AutoDL 仓库根目录先运行 `bash scripts/run44_autodl.sh e11`，再运行 `bash scripts/run44_autodl.sh e11m`。两者默认读取仓库已填的 regions.json，可用 REGIONS 指定其他文件。分别输出 108 和 156 条，分目录续跑。E11m 单独重算 Full、C、D。核对原位四排列的索引、位置和 logits 与 Run 43 A1/C1/D1 是否一致，再解释新结果。

E11m 在每个两帧网格内取 D 保留而 C 缺失的格子中标注内外数量的较小值，两侧各无放回抽取这么多格（种子 0–4）。从 C 中既不在 D 又不在标注内的格子统一移除等量（种子 42），重新合并。逐对保持 3800 总量、时间直方图和移除项相同。空间位置、特征和合并结果仍会变化。883-1 对照侧只有一种可选集合，种子与排列都不能计为独立视频。

逐题查看 summary.json 的 cases。先平均四排列，再平均五种子。主看正确答案分差（正确选项 logit 减最高错误选项 logit）的 region_minus_outside 和 region_minus_3800，同时报告准确率。仅胜过外侧可能是对照受损。两项均改善且准确率也恢复才支持进一步检查区域信息。无改善只约束本次局部替换，尤其 883-1 仅覆盖 16/60。三题均使用答案辅助标注，不能据此宣称可部署或泛化。尚无 E11/E11m GPU 结果。

<a id="cycle2-fixed-rerun"></a>
## 2026-12-14｜Cycle 2 纠错后的云端复验（六组已复核）

**状态**　GitHub 分支 `codex/cycle2-gpu-rerun` 已核验为 [769e805](https://github.com/halchd5cv/rely-ar-vlm/commit/769e8053f78d88b16769d394edcb3449b6000f3b)。本地代码 `278a777`，报告勘误 `97a6d28`。已回收 29,184 条预测，六组汇总逐字段复现。详见[验收报告](cycle2-fixed-audit/README.md)和[本地归档哈希](cycle2-fixed-audit/SHA256SUMS)。旧结果的适用范围见[纠错记录 115–122](../../纠错记录.md#cycle2-retrieval-audit)。

### 固定条件与顺序

仅使用 Video-MME dev32、512 帧、Qwen2.5-VL-7B、每题 4 种循环排列。Run 39 与 204 个预留视频保持隔离。记录实际 GPU、Torch、Transformers、注意力后端、提交和清单哈希。以下命令从已切换至发布版的 AutoDL 仓库根目录执行，使用默认输出路径，勿复用旧版 OUT_DIR。

```bash
(
  set -e
  test "$(git rev-parse HEAD)" = 769e8053f78d88b16769d394edcb3449b6000f3b
  unset OUT_DIR
  for teacher in T33 orig; do
    for precision in bf16 int4; do
      TEACHER="$teacher" PRECISION="$precision" bash scripts/run_option_c_v2_autodl.sh
    done
  done
  for teacher in orig T33; do
    TEACHER="$teacher" bash scripts/run_oqm_autodl.sh
  done
)
```

默认输出在 `/root/autodl-tmp/outputs/`。每组保留目录和同名 `.tar.gz`，记录归档 SHA-256。下表预期条数按 32 视频 × 3 题 × 4 排列 × 实验臂数计算。

| 输出目录 | 预期预测条数 | 复核状态 |
|---|---:|---|
| `fixed_optc_v2_bf16_T33` | 6,144 | 条数及汇总通过 |
| `fixed_optc_v2_int4_T33` | 6,144 | 条数及汇总通过 |
| `fixed_optc_v2_bf16_orig` | 6,144 | 条数及汇总通过 |
| `fixed_optc_v2_int4_orig` | 6,144 | 条数及汇总通过 |
| `fixed_oqm_kv_orig` | 2,304 | 条数及汇总通过 |
| `fixed_oqm_kv_T33` | 2,304 | 条数及汇总通过 |

### 验收顺序

- [x] 核对每组 run.json、summary.json、32 份 JSONL 和 32 份 NPZ。检查唯一键、四排列完整性、非有限 logits 和选项还原，独立复算原序、平均、全对与一致数。
- [x] 同位置下对齐 BF16 与 INT4 的题目编号、骨干和逐臂选段索引。若选段不同，先定位差异，不能把准确率差异全部归给量化。
- [x] 与同预算候选比较，再比较 L26 与均匀、中性、两道错配问题。先在题内平均四排列，两道错配分别报告并另算均值，按视频做配对区间。检查各臂救回和新增错误。
- [x] 分列历史库、骨干及索引、KV 与组键。v2 的 read_ms 已含定位、组装、回答，不重复相加。每视频一次的 neutral_ms 单列。缺失的峰值显存、编码和端到端延迟记为未测。
- [x] 确认 OQM 输出独立的 oqm_bf16_raw 与 oqm_4bit_raw，并核对实际 Token 数。保留适配版标识，官方配置复现仍需单独验收。
- [x] 将实测值、差异解释及归档位置追加到本节。复核通过前不引用旧 57.03% 作为 INT4 成绩，不报告 8.7 倍实测收益。

### 复验结论（2026-12-14）

清单勾选表示检查已执行。六组数据和实现复核通过，官方基线复现、峰值显存与端到端耗时仍未验收。T33、3800 的 INT4 L26 为 56.25%，相对候选 +0.52 个百分点，视频配对 95% 区间 [−3.13, +4.69]。orig 为 54.43%，相对候选 −1.04 [−4.69, +2.86]。相同路由下 BF16 到 INT4 的持久特征与骨干合计由 116.91 降至 51.97 MiB。下一步优先验证固定骨干时回填的增量价值。见[逐臂数据](cycle2-fixed-audit/arms.csv)与[配对比较](cycle2-fixed-audit/paired.csv)。

## 2026-12-15 至 2026-12-20｜Cycle 2 后续实验总览索引（C3–C44）

以下汇总 C3–C43 各阶段核心实测状态与对应记录入口，与前文 Run 1–44 及六组复验形成完整闭环；各轮统计边界与代码核验详情同步见[纠错记录](../../纠错记录.md#c34-c43-audit)。

| 实验范围 | 核心内容与实测结论 | 状态 | 详细记录入口 |
| --- | --- | --- | --- |
| `C3–C9` | 固定 3300 骨干局部恢复潜力验证、无标答注意力/似然/JS/交互选段与 SigLIP 复验；有标答有空间，无标答均未稳定超对照。 | 已完成 | [c3-audit](c3-audit/README.md) · [c4-offline](c4-offline/README.md) · [c5-residual](c5-residual/README.md) · [c6-offline](c6-offline/README.md) · [c7-offline](c7-offline/README.md) · [c8-offline](c8-offline/README.md) · [c9-anatomy](c9-anatomy/ANATOMY_ANALYSIS.md) |
| `C10–C19` | 典型失败剖析（含 `883-1`）、压缩损失配对拆解、整段恢复、配额/合并/内容与坐标干预；证实合并普遍造成精度退化。 | 已完成 | [c10-failures](c10-failures/README.md) · [c11-dev32](c11-dev32/README.md) · [c12-paired](c12-paired/README.md) · [c13-dev8](c13-dev8/README.md) · [c14-dev8](c14-dev8/README.md) · [c15-dev8](c15-dev8/README.md) · [c16-dev32](c16-dev32/README.md) · [c17-dev32](c17-dev32/README.md) · [c18-dev32](c18-dev32/README.md) · [c19-dev32](c19-dev32/README.md) |
| `C20–C30` | 8×8 网格特征敏感性定位、单/双向与并列重评筛选、删除 25–200 特征与可靠性判断；敏感特征易改答但方向不稳定，难指导取舍。 | 已完成 | [c20-dev32](c20-dev32/README.md) · [c21-dev32](c21-dev32/README.md) · [c22-dev32](c22-dev32/README.md) · [c23-dev32](c23-dev32/README.md) · [c24-dev32](c24-dev32/README.md) · [c25-dev32](c25-dev32/README.md) · [c26-dev32](c26-dev32/README.md) · [c27-dev32](c27-dev32/README.md) · [c28-dev32](c28-dev32/README.md) · [c29-dev32](c29-dev32/README.md) · [c30-dev32](c30-dev32/README.md) |
| `C31–C33` | C31 开发集三档预算扫描（3500 档分段合并领先 `+3.12 pp`）；C32 换用 32 段独立预留视频未能复现（`−1.04 pp`），且证实开启合并导致流式/分段同步掉分；C33 跳水/斐济记分牌干预未见稳定联合恢复收益。 | 已完成 | [c31-benchmark](c31-benchmark/README.md) · [c32-reserve](c32-reserve/README.md) · [c33-binding](c33-binding/results.md) |
| `C34–C37` | 视觉记忆失效诊断（C34）、扰动敏感性与备用代表点（C35）、LM 通用提示 JS 探测（C36）、候选排序蒸馏跨视频迁移（C37）；全部主检验 Holm 校正均不显著（`holm ≥ 0.1979`）。 | 已完成 | [c34-abd](c34-abd/README.md) · [c35-stability](c35-stability/README.md) · [c36-decision](c36-decision/README.md) · [c37-distill](c37-distill/README.md) |
| `C38` | MLVU 跨数据集视觉分布保持实验（保留协议与代码供追溯，未执行云端实测）。 | 已取消 | [c38-distribution](c38-distribution/README.md) |
| `C39–C41` | 跨片段人物关联严格双段筛查；C39 `dual_binding` 为 `0` 题，C40 人工复标与严筛后仅余 `1` 题（`p08_left`），C41 在 37 视频 / 128 题中仅 `4` 题通过严格准入。 | 已完成 | [c39-links](c39-links/README.md) · [c40-links](c40-links/README.md) · [c41-links](c41-links/README.md) |
| `C42` | LongVidSearch 2-Hop 全量 37 视频 / 128 题运行及无标注对比选择器；自动评分 `common_n=111` 下 `full=39`、`stc=37`、`query_single=40`、`query_pair=42`。 | 已完成（自动评分） | [c42-links](c42-links/README.md) |
| `C43` | 专属性门控选择性配对（`c43_links_07157925844a.tar.gz`，离线 `--audit` 通过）；双段增强命中 `29→35`（丢失 `6→2`）。正式人工盲审（`common_n=119`）：`ours=37/122 (30.33%)` vs `query_pair=32/123 (26.02%)`（净胜 `+5`）、`stc=32/124 (25.81%)`（净胜 `+5`），但与等量消融 `matched=38/123 (30.89%)` 完全打平（5 胜 5 负），95% CI 全跨零，`development_pass=False`。 | 已完成（人工盲审定案） | [c43-links](c43-links/README.md) · [c43_review.py](../../scripts/c43_review.py) |
| `C44` | 有界初筛（`cap8`）+ 盲先验全量去混杂（`α=1.0`）（`c44_deconf_3ec780dd2e64.tar.gz`，RTX PRO 6000 Blackwell，`SHA256SUMS 79/79`，`--audit` 通过）。正式人工盲审（628 条：继承 C43 `323` 条 + 新增 `305` 条，修改 `43` 条，`common_n=124`）：`cap8_deconf_ours=42/125 (33.60%, common 33.87%)`、`c43_ours=44/126 (34.92%, common 33.87%)`、`cap8_deconf_matched=40/125 (32.00%)`、`full=37/127 (29.13%)`、`stc=32/126 (25.40%)`；`development_pass=False`。核心发现：`cap8+deconf` 将 `both=1` 条件准确率从 `39.39%` 提至 **`55.88%`**（`+16.5 pp`），但过度扣减伤了 `both=0` 兜底（`33.33%→25.27%`），直接导向 C45 TDE 部分反事实减法（`α=0.50/0.65`）。 | 已完成（人工盲审定案） | [c44-deconf](c44-deconf/README.md) |
| `C45` | 通用提示部分扣减（`α=0.50/0.65`，原 `c39_links.medoids`，`c45_tde_42e92ee18750.tar.gz`，RTX 6000D）。人工盲审（571 条，继承 446 条）：`tde50_ours=40/126`、`tde65_ours=41/126`（均与同 `α` matched 打平，分别 `2/2` 与 `3/3`），**`tde65_single=45/126 (35.71%)`** 成为最干净的免训练开发基线；`development_pass=False`。 | 已完成（人工盲审定案） | [c45-tde](c45-tde/README.md) |
| `C46–C48` | 旧 37 视频 / 128 题上固定 `tde65_single` 的格内局部匹配（C46）、门控（C47）、query 门控（C48）迭代（均 `RTX 6000D`）。人工盲审 `local=44/127`（`-2`）、`gate=44/127`（`-2`）、`query_gate=41/127`（`-5`），均未击败 `tde65_single=45/126 (35.71%)`；`development_pass=False`。 | 已完成（未超基线） | [c46-local](c46-local/README.md) |
| `C49–C50` | C49 遇 LoVR 限流退回本地旧 16 视频 pilot（`c49_pilot_3d8e120a9baa.tar.gz`）；C50 对冻结 C49 掩码做 64/128-token 解码回放（`c50_replay_f7e4a4b52605.tar.gz`）。 | 已完成（开发回放） | [c49-learned](c49-learned/README.md) |
| `C51` | 冻结 C49 Ridge 排序 vs 同网格等量交换（旧 37 视频内切分 21 视频 / 68 题，`c51_paired_30aec221c3ed.tar.gz`）。**代理反转**：自动 `count_matched=28/66 (42.42%)`、`learned=26/65 (40.00%)` > `tde65_single=25/66 (37.88%)`；**人工盲审**（已落盘 `.rely-data/c51-analysis/reviewed.json`）：`tde65_single=21/66 (31.82%)` > `learned=20/67 (29.85%, +2/-4)` > `count_matched=19/67 (28.36%)`；`development_pass=False`。 | 已完成（代理反转） | `.rely-data/c51-analysis/reviewed.json` |
| `C52` | C49 残差交换 + 视频留一法 jackknife 门控（同一 21 视频 / 68 题，`c52_gate_795636fc93da.tar.gz`）。自动 `margin_matched=28/67 (41.79%)`、`adaptive=27/66 (40.91%)` > `tde65_single=25/66 (37.88%)`；**人工盲审**（已落盘 `.rely-data/c52-analysis/reviewed.json`）：`tde65_single=21/66 (31.82%)` > `learned=20/67 (29.85%)` > `adaptive=19/66 (28.79%, +3/-5)` = `margin_matched=19/66 (28.79%)`；`development_pass=False`。 | 已完成（代理反转） | `.rely-data/c52-analysis/reviewed.json` |
| `C53` | 16 视频 / 60 题训练 17 个 MLP + Ridge 对照（同一 21 视频 / 68 题，`c53_mlp_3595253d2e2c.tar.gz`）。自动 `linear=linear_matched=29/66 (43.94%)`、`mlp_gate=28/66 (42.42%)`、`mlp=26/66 (39.39%)` > `tde65_single=25/66 (37.88%)`；**人工盲审**（已落盘 `.rely-data/c53-analysis/reviewed.json`）：`tde65_single=21/66 (31.82%)`、`mlp=21/67 (31.34%, +2/-3)`、`linear=20/67 (29.85%)`、`linear_matched=22/67 (32.84%)`、非主臂 `mlp_gate=23/67 (34.33%)`；`development_pass=False`。 | 已完成（未超基线） | `.rely-data/c53-analysis/reviewed.json` |
| `C54` | 原拟在 C53 的 16 视频 / 60 题上叠加 `MSE + pairwise softplus` 并将主臂改挂 `rank_gate`；因旧 21 视频已复用 4 轮且教师 `logp` / 自动判分与人工盲审系统性反转，**已在云端运行前正式叫停**（`scripts/run_c54_autodl.sh` 已加终止护栏，代码保留备查）。 | 已叫停（未运行） | `research/visual_memory/c54.py` |
| `C55` | **预注册外部确认**：免训练、复用通用提示前向的 `tde65_single` 在 **32 段全新未见 Video-MME 预留长视频**（`c55_tde_external_8e26f88222df.tar.gz`，RTX 6000D，`SHA256SUMS 35/35`，`--audit` 通过，与 `dev32`/Run 39/Run 44/C32 零重叠，`15,360→3,500` token = `22.79%`，仅最终 LM prefill 快 `4.89×`）。`tde65_single=206/384 (53.65%, shift0 52/96=54.17%, all4 36/96=37.50%)` > `stc=202/384 (52.60%)` > `query_single=198/384 (51.56%)`，`full=211/384 (54.95%)`；相对 `query_single` `+2.08 pp` (`+13/-5`, `Δmargin=+0.0977`, CI `[-1.04, +5.47]`, `p=0.3086`)，相对 `stc` `+1.04 pp` (CI `[-3.91, +6.25]`, `p=0.7686`)。零重调 `α` 曲线呈倒 U 型并在预注册 **`0.65`** 处达峰（`0.35/0.50/0.65/0.80/1.00`: `51.04/52.34/53.65/52.86/52.60%`）；因 `N=32` 簇区间跨零，`external_pass=False`。 | 已完成（离线核验通过） | [c55-tde-external](c55-tde-external/README.md) |
| `C56` | **导师五步法主线**：去静态背景前景关联 `fg_sim` + 时空前景新颖度填充 $\nu(t,u)$ + 双侧保护门控 + 初筛消融（`c56_fg_assoc_e5f280a5241b.tar.gz`，RTX 6000D，`SHA256SUMS 79/79`，`--audit` 通过，37 视频零漂移）。正式人工盲审（`622` 条：继承 `513` + 历史未决 `3` + 新增 `106`，修改 `9/106`，`common_n=125`）：**`c56_matched=49/127 (38.58%, +8/-5 vs tde65_single)`** > **`c56_ours=47/127 (37.01%, +8/-7 vs tde65_single, +10/-5 vs tde65_ours, +21/-8 vs stc)`** > `tde65_single=45/126 (35.71%)` > `fg_single=44/126` > `c56_bg_ours=43/125` > `tde65_ours=41/126` > `c56_fgmed_ours=40/127` > `full=query_single=37/126` > `stc=34/128`；`development_pass=False`（`c56_ours` 落后按锚点显著性排序的 `c56_matched` `-2` 且 CI 跨零）。初筛上限：`bg_medoids_64=68/128` > `fg_medoids_64=58/128`。**勘误**：等量对照同时改变准入和排序，101 题接纳了非正专属性候选。对 TDE65 的配对区间跨零，独立收益未确认。 | 已完成 | [C56](c56-fg-assoc/README.md) |
| `C57` | **预注册外部确认**：将 C56 胜出主臂 `fg_anchor_assoc`（=`c56_matched`）及对照臂（`fg_single`/`fg_bg_assoc`/`fg_excl_assoc`）零超参重调带到 **64 段全新未见 Video-MME 长视频**（`c57_fg_external_013f076a4471.tar.gz`，RTX 6000D，`SHA256SUMS 68/68`，`--audit` 通过，剔除 `dev32`/Run 39/Run 44/C32/C55 并自动跳过 `xGcfBRkJSWQ` `narrow-grid:40`，`192` 题 × `4` 循环排列 = `768` 次评分，`15,320→3,500` token = `22.85%`，仅最终 LM prefill 快 `4.88×`）。`fg_bg_assoc=372/768 (48.44%, shift0 97/192, all4 73/192)` > `fg_anchor_assoc=369/768 (48.05%, shift0 97/192, all4 73/192)` = `stc=369/768` > `fg_excl_assoc=368/768 (47.92%)` > `query_single=367/768 (47.79%)` > `tde65_single=fg_single=365/768 (47.53%)`，`full=377/768 (49.09%)`；全部预注册配对 CI 跨零（`holm_p=1.0000`，`external_pass=False`）。**勘误**：主臂和 TDE65 严格计分均为 356，并列均分均为 366.67。4.88 倍未计入编码、通用提示与题干前向和选择，端到端未测。 | 已完成 | [C57](c57-fg-external/README.md) |


## 2026-12-24｜C58–C63 HERBench 多片段时间关联诊断

[导师建议](../../研究方向.md) · [六题逐例复核](c62-order-loss/six-cases.md) · [30 个事件的帧索引与掩码计数](c62-order-loss/six-events.csv)

同一开发集共 31 个 HD-EPIC 视频、9 位拍摄者、154 道五选一事件排序题。Qwen2.5-VL-7B-Instruct，五种选项轮换，主指标在并列最高时均分，依次按轮换、题、视频和拍摄者等权。以下各包位于本地 research/results/baselines_2026/，已核对各自 SHA256SUMS。轮次间有预测复用，不计作独立重复验证。

| 轮次与结果包 | 要检验的问题 | 实测与判读 |
|---|---|---|
| [C58](c58-abd/README.md) · c58_abd_ae0dff4f7233.tar.gz | 3500 Token 下的候选排序及准入 | A 26.01%、B 25.68%、D 25.83%。A−B 与 B−D 的 Holm p 分别为 0.297、0.719，未证实收益。 |
| [C59](c59-baselines/README.md) · c59_baselines_5ec19023703d.tar.gz | 加入 Full 与强基线 | Full 512 帧 15360 Token 为 29.18%，STC 27.02%，TDE65 Single 24.91%。差值未区分事件缺失、关联和一般难度。 |
| [C60](c60-oracle/README.md) · c60_oracle_46341283537e.tar.gz | 标注辅助定位与文本顺序 | Uniform 25.17%、Cached 26.61%、Native 29.67%。Native−Cached 校正 p=0.4375。纯题 21.99%、乱序文本 16.08%、有序文本 69.99%，有字面匹配优势。使用含 Native 的七组最终包。 |
| [C61](c61-order/README.md) · c61_order_cf406cbfd349.tar.gz | 局部重复与全局顺序 | N/R/NS/RS 为 29.67/30.73/21.22/21.06%。N−NS 为 +8.45 个百分点，校正 p=0.0156。重复与顺序交互 −1.22 个百分点，校正 p=0.4297。 |
| [C62](c62-order-loss/README.md) · c62_order_loss_c1fa51736ba0.tar.gz | 固定选择集合后测量压缩前后顺序效应差 | Full 原序 29.18%、乱序 19.12%，差 10.06 个百分点，校正 p=0.0195。STC、Blind、Stem、Actions 顺序效应分别缩小 2.39、2.13、2.27、3.48 个百分点，对应校正 p 为 0.3203、0.2695、0.2695、0.1875。尚未证实压缩损害跨片段关联。 |
| [C63](c63-evidence-swap/README.md) · c63_evidence_swap_a421d78988f3.tar.gz | 6 道共同退化题的空间恢复与定向时间交换 | `SHA256SUMS 16/16`。跨 GPU（Blackwell vs RTX 6000D）BF16 舍入（`0.125–0.25`）导致 `ASII_590`（`Full 0.60→0.50`）与 `ASII_1828`（`actions →0.60`）翻转，`base_flips` 偏离 6/6。空间恢复 `restore−random` 多在 `0.00 ~ ±0.033`；主例 `ASII_495` 在 `Full` 下亦未通过 `pair_both`。**C64**（`codex/c64-pair-margin`）已在运行前叫停并清理，详见[纠错记录](../../纠错记录.md#c56-c64-audit)。 |
| [C64](c64-low-budget-scan/README.md) · `c64_low_budget_scan_7c25161c04a8.tar.gz` | Video-MME `dev32` 高压缩比工作点扫描（`512/1024/1500/3500`） | `RTX 6000D`，`SHA256SUMS 35/35`，`--audit` 通过（17 臂，`tie_fraction` 主指标，同预算探测）。`Full=62.89%`；`STC` 掉分随预算收紧急剧放大：`3500 −6.90 pp`、`1500 −12.02 pp`、`1024 −15.76 pp`、**`512 −19.57 pp (p=0.00007)`**。`512` 档 `tde65_single=45.31% (strict 44.27%, all4 30/96)` 最高（vs `stc_512 +2.00 pp`, `[-3.26, +7.42]`, `holm_p=1.0000`）；`1024–3500` 档因 `core+k×40` 挤压全局覆盖而略落后 `stc`。 | 已完成（离线核验通过） |
| [C65](c65-budget512-alloc/README.md) · `c65_budget512_alloc_0693d0e80f09.tar.gz` | `512` Token 档全局覆盖 vs 关键帧粒度配比实验 | `RTX 6000D`，`SHA256SUMS 35/35`，`--audit` 通过，与 C64 5 重叠臂零漂移。`core=256` 下单调：`p=32 (45.31%) > p=16 (43.01%) > p=8 (41.34%)`；`core=384`：`p=16 (44.01%) > p=8 (42.19%)`；`core=0` 跌至 `41.28%–42.34% (s0=38.54%)`。最优 `tde65_c256_k8_p32=45.31%` 仅领先 `stc_512` `+2.00 pp (holm_p=1.0000)`，距 `full (62.89%)` 仍差 `−17.58 pp`。**结论**：瓶颈不在配比，而在单阶段 `stc_512` 探测定位质量。 | 已完成（离线核验通过） |
| [C66](c66-pooled-probe-512/README.md) · `c66_pooled_probe_512_70c8f5d47f15.tar.gz` | 全空间覆盖池化探针 + 有界 `512` 粗到精定位（`B=512`） | `RTX 6000D`，`SHA256SUMS 35/35`，`--audit` 通过，与 C65 4 重叠臂零漂移。`pooled256_512=45.79%`（`all4 32/96`，唯一正 `margin +0.0202`，`query 36.8 ms`，vs `stc_512 +2.47 pp, holm_p=1.0000`）；`full_probe_512=43.97%`（`1826 ms`）反而低于 `pooled256_512` 与 `uniform_512 (44.79%)`，证伪「稀疏探针看漏」假设。Oracle-of-arms 达 `57.12%`（6 探针臂）/ `60.46%`（8 臂），证实 `B=512` 容量充足（`49/56` `full≥0.75` 可挽回），根因在 `last_hidden_state` 余弦定位信号噪声过大与边界偏置（`full_probe_512` 首尾 `21.0%`）。 | 已完成（离线核验通过） |
| [C67](c67-attn-probe-512/README.md) · `c67_attn_probe_512_2f8a73855a82.tar.gz` | 中高层 Cross-Attention 对数去偏定位 + 帧内前景选择（`B=512`） | `RTX 6000D`，`SHA256SUMS 35/35`，`--audit` 通过，与 C66 4 重叠臂零漂移。`attn_full_tde_512=48.57%`（`argmax 49.74%`, `margin +0.2165`, vs `stc_512 +5.25 pp p=0.1022`, vs C66 `full_probe_512 +4.60 pp`），突破 `45%` 天花板；但仍有尾部偏置（`>=240: 24.1%`）。`pooled256` 注意力因空间模糊产生首帧 sink（`<16: 25.7%–28.3%`），`NMS(4)` 挽回 `+3.95 pp`（`41.06%→45.01%`），同 8 帧 `fg_priority` 单因素 `+1.39 pp`（`qW/qL 19/12`, `dM +0.1126`）。 | 已完成（离线核验通过） |
| [C68](c68-unblurred-attn-512/README.md) · `c68_unblurred_attn_512_231dc45fc290.tar.gz` | 未模糊稀疏前景 Cross-Attention 纯对数比（`α=1.00`）+ `fg_priority`（`B=512`） | `RTX 6000D`，`SHA256SUMS 35/35`，`--audit` 通过，与 C67 4 重叠臂零漂移。`attn_full_tde10_fg_512=49.87%`（`strict 47.92%`, `s0 53.12%`, `all4 32/96`, vs `stc_512 +6.55 pp p=0.0687`, `>=240: 24.1%→10.2%`），刷新 `B=512` 纪录；`fg_priority` 单因素增益连胜 `3/3`（`+1.39→+1.82→+4.95 pp`, `qW/qL 25/13`）。稀疏内部探针受密度单调限制：`fg512 43.06% → fg1024 45.44% → full 49.87%`。 | 已完成（离线核验通过） |
| [C69](c69-siglip-fg-512/README.md) · `c69_siglip_fg_512_49e1176154f8.tar.gz` | SigLIP 全帧检索 + 因果 TDE + 混合两阶段注意力 + `fg_priority`（`B=512`） | `RTX 6000D`，`SHA256SUMS 36/36`，`--audit` 通过，与 C68 4 重叠臂零漂移。纯 SigLIP 仅 `43.45%–44.10%`（全部低于 `uniform_512 44.79%`，与 `attn_full_tde10_fg_512` 重合仅 `0.32/8`，落后 `−5.77~−6.42 pp`, `siglip_tde65 p=0.0449`）；混合两阶段 `siglip_c2f_attn_fg_512=45.40%`（`all4 33/96`, `+1.30 pp`, `margin +0.0026`）；`attn_full_tde65_fg_512=48.52%`，`attn_full_tde10_fg_512=49.87%` 仍居第一。**C64–C69 收束**：所有 prefill 前捷径均卡在 `43–45.8%`，下一步 C70 转向单遍飞行中（in-flight）对数注意力剪枝。 | 已完成（离线核验通过） |
| [C70](c70-inflight-prune-512/README.md) · `c70_inflight_prune_512_3cfdb1e88540.tar.gz` | 单遍飞行中因果对数注意力剪枝（`L∈{2,7,14}`, `B=512`） | RTX 6000D，SHA256SUMS 35/35。与 C69 的 full、stc_512 得分一致。FastV 从 L7 的 44.49% 升至 L14 的 59.51%。L14 两种 causal 策略分别为 59.07%、59.38%，与同层 FastV 的差异均未达显著。前缀计时混入此前分支计算，不能据此报告可靠加速比。 | 已完成（离线核验通过） |
| [C71](c71-phase-transition-scan/README.md) · `c71_phase_transition_scan_6dd221c76b47.tar.gz` | 层间剪枝扫描（`L=8..14`, `drop_all` vs `random512` vs `fastv512`） | RTX 6000D，SHA256SUMS 35/35。与 C70 的 full、L14 FastV 得分一致。drop_all 从 L13 的 49.09% 升至 L14 的 56.64%（+7.55 个百分点）。L8–13 FastV 比随机低 2.34 至 8.29 个百分点，L14 高 1.43 个百分点，逐层比较经 Holm 校正后均未达显著。 | 已完成（离线核验通过） |
| [C72](c72-upper-phase-scan/README.md) · `c72_upper_phase_scan_bb4f8436097e.tar.gz` | 层间剪枝扩展扫描（`L∈{14,15,16,17,18,20}`） | RTX 6000D，SHA256SUMS 35/35。与 C71 的 full 和 L14 三组结果一致。L14、L15 FastV 对随机和全部删除的四项比较经 Holm 校正均未达显著。L16 三组均为 61.72%，逐题预测仍有差异。L16、17、18、20 的 drop_all 相对 full 低 0.26 至 1.30 个百分点，L17 未校正 p = 0.01595。未测 L19。 | 已完成（离线核验通过） |
| [C73](c73-blind-kv-phase-512/README.md) · `c73_blind_kv_phase_512_b65f8d4d420f.tar.gz` | 无题写入 `use_cache=True` 层间 KV 压缩与带通分配（等效 `B=512` / `28.00 MiB`） | `RTX 6000D`，`SHA256SUMS 35/35`，`--audit` 通过；`full` 与 C72、`stc_512` 与 C70 零漂移（`d_tf=0.0`），`full_kv` 相对 `full` `d_tf=0.00 pp`。无题 `kv_blind_B0=32.64%`（vs `full_kv −30.25 pp, p<1e-5`）；同 `28.00 MiB`（`29.7×` 压缩、读 `27.7 ms`）下 `kv_band_grid_512=51.95%`（`all4 39/96`，vs `stc_512_kv +8.81 pp, p=0.030, holm=0.272`；vs `kv_pyramid_grid_512 +4.69 pp, p=0.017`；vs `kv_uni_grid_512 +3.17 pp, p=0.087, holm=0.349`）；`kv_inflight16_grid_512=50.26%` 与 `kv_trunc16_grid_512=50.13%` 持平，写入 `1814.7→1108.6 ms`（`1.64×`）。 | 已完成（离线核验通过） |
| [C74](c74-kv-layer-allocation/README.md) · `c74_kv_layer_allocation_fd648d2b807f.tar.gz` | 等预算（`14,336` / `28.00 MiB`）、等截止层（`L17`）视觉 KV 层间分配机制验证（8 臂：含诊断 `post18`） | `RTX 6000D`，`SHA256SUMS 36/36`，`--audit` 通过；与 C73 4 重叠臂（`1,536` 行）严格零漂移（`max\|Δlogit\|=0.0`）。`full_kv=62.89%`、`late18=51.95%`、`trunc16=50.13%`、`uni18=49.48%`、`uni28=48.78%`、`mid18=46.83%`、`early18=45.14%`、`post18=39.28%`。主检验族（Holm `m=4`）：`H1(uni18−uni28)=+0.69 pp (exact p=0.648, holm=0.648)`、`H2(late18−uni18)=+2.47 pp (exact p=0.090, holm=0.181)`、`H3a(late18−early18)=+6.81 pp (mc p=0.006, holm=0.024)`、`H3b(late18−mid18)=+5.12 pp (exact p=0.033, holm=0.100)`；次级 `D1(late18−post18)=+12.67 pp (mc p=0.00023, holm=0.00161)`。预注册总判定 `bandpass_position_specificity_supported=false`（`post18` 暴跌但同时改变位置/截止层/连续性，暂不将 Band-Pass 定为核心创新，转向 C75 七组层间敏感性扫描）。 | 已完成（离线核验通过） |
| [C75](c75-kv-layer-sensitivity/README.md) · `c75_kv_layer_sensitivity_bb5f7dc3a03e.tar.gz` | 7 组 × 4 层双轨（平滑 `att128` vs 清零 `drop0`）等预算视觉 KV 敏感性扫描（`14,336` / `28.00 MiB`，16 臂） | `RTX 6000D`，`SHA256SUMS 36/36`，`--audit --strict-ref-logits` 通过；与 C74/C73 双锚严格零漂移（`max\|Δlogit\|=0.0`）。双轨高度一致（`spearman_tie = spearman_margin = 0.8571`，`gap_artifact_warning=false`），均定位 **`G3(L12–15)`** 最敏感（`att128: −3.21 pp / Δm −0.139, exact p=0.092, holm=0.550`；`drop0: −5.64 pp / Δm −0.363, exact p=0.036, holm=0.253`）、`G0(L0–3)` 与 `G5–G6(L20–27)` 冗余（`+0.04~+1.39 pp`），且 `G1–G4(L4–19)` 双轨连续 LOO 全负；主区域 `L8–15`（`m=4`）Holm `p=0.149–0.221`，次级 `L12–19 vs L20–27`（`drop0`）`−4.62 pp (holm=0.0597)`。预注册总判定 `ready_for_cross_model_c76=false`（`dev32` 十二轮探索收束，待导师拍板后续跨模型或大样本方案）。 | 已完成（离线核验通过） |
| [C76](c76-cross-dataset-sensitivity/README.md) · `c76_cross_dataset_sensitivity_a9be113ffb11.tar.gz` | 跨数据集独立验证：`LongVideoBench` 纯视觉无字幕 `180` 视频 / `440` 题（`2,116` 题-轮换），23 臂三轨（新增全覆盖 `att256` + 复现 `att128`/`drop0`），固定 `14,336` / `28.00 MiB` | `RTX 6000D`，`SHA256SUMS 186/186`，`c76.audit` 通过（`videomme_overlap=0`，`2` 段 CPU 解码 SIGKILL 样本按预注册替补）。`full_kv=58.77%`、`uni28=50.58%`。Tier 1 主确认（`att256`, Holm `m=2`）：`P1(G3 vs L0–7)=−0.65 pp [−1.52,+0.20] (holm=0.294)`、`P2(G3 vs L20–27)=−0.34 pp [−1.25,+0.54] (holm=0.465)`，**`primary_att256_g3_confirmed=False`**（紧致 CI 排除 `≥2–3 pp` 效应）；但 **`drop0 G3(L12–15)` 强显著复现**：`−3.10 pp [−4.98,−1.32] (mc p=0.00073, holm=0.00511, drop2=−2.51 pp)`，`R3/R4 holm=0.00188/0.00222`，而其余 6 组 `drop0` 均仅 `−0.66~+0.79 pp (holm≥0.893)`（`G1` 从 C75 `#2` 反转为 `#7` 最不敏感，三轨 `P(G3) margin=0.996–1.000`）。预注册总判定 `drop0_only_warning=True`、`ready_for_cross_model_c77=False`。 | 已完成（离线核验通过） |
| [C77](c77-joint-reduction-gate/README.md) · `c77_joint_reduction_gate_474328399399.tar.gz` | 算法收益与联合削减双轨门禁：`LongVideoBench` 冻结 `180` 视频 / `440` 题（`2,116` 轮换），12 臂（Anchors + `L0` STC/Uniform + 联合早退 `16/12 MiB` + 翻转证伪 + 等预算重分配），活跃层均 `256/256` 全覆盖 | `RTX 6000D`，`SHA256SUMS 187/187`，`--audit --strict-c76-logits` 通过（双锚 `2,116/2,116` 行 `max\|Δlogit\|=0.0`）。Gate 1 非劣效（`−1.50 pp`）全 PASS：`inflight16(16M)=50.70% (+0.12 pp [−0.88,+1.05], LM写 1.74×/含ViT 1.20×)`、`slim12(12M)=50.95% (+0.37 pp [−0.78,+1.44])`，`D1(早退−切片)=+0.02 pp`，C76 单组和交互 `I_deep=+0.47 pp / I_slim=+0.44 pp`（无超加性坍塌），`D3(slim12−flip12)=+1.30 pp [+0.36,+2.28] (holm=0.04105)`。F1 等预算重分配全阴性（`late18=50.45%, −0.13 pp, holm=1.000`）。F2 对 `L0` STC（`512=47.24%, 256=45.88%`）全胜（`slim12 vs stc256 +5.07 pp, holm=0.00008`），**`route=pareto_savings_saturation_win`**；**关键边界**：次级 `uniform_512_kv`（`28M`, LM 写 `58.7 ms` = `31.26×` / 含 ViT `1.63×`）达 **`51.00%`（`margin +0.4413`）**，与 `uni28/inflight16/slim12` 持平（差 `−0.42~−0.05 pp`），提示盲写全前缀注意力未胜 `L0` 均匀采样。 | 已完成（离线核验通过） |
| [C78](c78-uniform-slim-pareto/README.md) · `c78_uniform_slim_pareto_c47daf4d8239.tar.gz` | `Uniform-512 + Slim12` 极简低 KV 与独立 E2E Pareto 门禁：`LongVideoBench` 冻结 `180` 视频 / `440` 题（`2,116` 轮换），9 臂独立前缀写入 + 10 臂 `4×3` 循环平衡交错独立端到端测速与峰值显存基准 | `RTX 6000D`，`SHA256SUMS 188/188`，`--audit --strict-c77-logits` 通过（双锚 `2,116/2,116` 行 `max\|Δlogit\|=0.0`）。Gate 1 非劣效（`−1.50 pp` vs `uniform_512_kv 51.00%`）全 FAIL：`u512_inflight16(16M)=50.04% (−0.97 pp [−2.01,−0.02])`、`u512_slim12_uni(12M)=50.27% (−0.73 pp [−1.82,+0.27])`、`u512_slim12_attn(12M)=50.30% (−0.70 pp [−1.73,+0.25])`；F1 相对 `12/14 MiB` 均匀基线全 `holm=1.000`；F2 `M1(slim12−flip12)=+2.00 pp [+0.25,+3.81] (p=0.02664, holm=0.10656)`、`M2(vs orig_slim12 50.95%)=−0.68 pp (p=0.645)`、`M3(attn−uni)=+0.03 pp (p=0.921)`；独立 E2E 受 ViT 编码主导（`~2.65 s`, 峰值 `18,575 MiB`），所有 `L0` 臂总加速均 `1.66–1.67×`（`orig_slim12 1.21×`），**`route=stop_l0_slim12`**。 | 已完成（离线核验通过） |

**C64–C78 评测边界**　十二轮共用 dev32 的 32 个视频、96 道题。每题四次选项轮换，每组共 384 次评分。按视频聚类仍无法消除反复选层、调参带来的偏差。以上层间差异属于开发集探索。验证非劣效或显著性需冻结策略、层号和超参数，在未参与开发的视频上一次性检验。C74–C75 已将实测共享/单臂耗时及 harness 驻留峰值显存与估算值物理分离（`bandpass_position_specificity_supported=false`, `ready_for_cross_model_c76=false`），其结果仍不得作为独立部署性能或已证实相变机制。C77 在 `LongVideoBench 180` 上样本外证伪了 `late18` 等预算涨点（`−0.13 pp, holm=1.000`），证实 `12 MiB` 联合早退非劣效与 `L8–15 > L0–7`（`holm=0.041`），同时暴露 `uniform_512_kv`（`51.00%`, `58.7 ms` LM 写）与所有全前缀驱逐盲写臂准确率持平的对照边界。C78 进一步证实将 `L15` 早退/`Slim12` 直接叠加到 `Uniform-512` 上未通过非劣效且独立端到端受 ViT 瓶颈主导（`~2.65 s`, 所有 `L0` 臂 `1.66–1.67×`），预注册裁定 `stop_l0_slim12`，免训练静态层剪枝路线正式收束。

C70–C72 在已知题目与选项时剪除 Decoder 视觉隐藏状态，仅以 `use_cache=False` 计算单步选择题分数。C72 L16 全部删除的 LM prefill 耗时比为 1.62×。计入视觉编码后，单题估算为 1.18×，三题共享编码估算为 1.34×。C73 在严格无题写入、`use_cache=True` 下实测多题后缀读取（`27.7 ms`/题，视觉 KV `831.25→28.00 MiB`）与写期早退（`1814.7→1108.6 ms`），但计时仍不含视觉编码 `3.096 s`、规划 `0.285 s` 与驱逐切片开销。尚未实测端到端加速、生成时的动态显存释放或长生成质量。

按[研究方向](../../研究方向.md)，题目未知时压缩历史视觉记忆能否保留跨片段证据关联仍待验证。层间剪枝结果可用于提出机制假设，不能代替双片段证据测试。是否将推理加速作为主线待与导师讨论。

C62 的逐题二值诊断按五次轮换至少三次严格答对，四格依次为对→对、对→错、错→对、错→错。STC 为 19/11/12/112，Blind 为 19/11/6/118，Stem 为 19/11/8/116，Actions 为 21/9/6/118。至少一组退化 14 题、改善 16 题。共同退化 6 题均恰好以 3/5 通过 Full。本次已核验对应 5 个视频的 2560 帧和局部掩码，未确认任何一题满足严格双片段充分性。593 先查局部证据，495 先做定向交换。未完成独立人工核查和单因素恢复干预。
