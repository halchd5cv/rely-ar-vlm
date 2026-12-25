# C74｜等预算、等截止层条件下的视觉 KV 层间分配机制验证（预注册方案）

> 状态：**代码与离线审计就绪，待 AutoDL GPU 实测**  
> 分支：`research/c74-kv-layer-allocation` ｜ 范围：**仅限 `Video-MME dev32` 探索性机制诊断**（剩余约 75 段未见长视频继续封存）

## 1. 研究动机

C73 中带通分配 `kv_band_grid_512`（`L0..9=256, L10..17=1472, L18..27=0`）达 `51.95%`，但独立复算显示：
- 相对均匀分配 `kv_uni_grid_512`（`48.78%`）：`+3.17 pp`（`10` 胜 / `6` 负 / `16` 平，精确双侧符号翻转 `p = 0.08737`，`holm_p = 0.349`）；
- 相对简单截断 `kv_trunc16_grid_512`（`50.13%`）：`+1.82 pp`（`8` 胜 / `5` 负 / `19` 平，精确双侧符号翻转 `p = 0.22290`）。

由于 C73 中 `band` 与 `uniform` 同时改变了「截止层 / 有效层数」和「层内分布形状」，目前无法区分收益来自 **深层截断与预算重分配**、**同截止层下的非均匀加厚**，还是 **L10–17 区间的位置特异性**。C74 旨在隔离这三个因素并允许证伪带通假设，现阶段不提前开展 KL 蒸馏、可学习潜记忆槽或复杂自适应模块训练。

## 2. 设计审核与修正记录

在实现前对实验设计完成审核，并在代码中落实以下 5 项修正：

1. **`Uniform18` 整数余数保守放置**：`14,336 = 18 × 796 + 8`。沿用 C73 `trunc16` 的 `divmod` 约定，`L0..9 = 796`、`L10..17 = 797`、`L18..27 = 0`（总计精确 `14,336`）。将 `+8` 个余数 token（`0.056%`）放在 `L10..17`，对假设 H2（`Late-heavy > Uniform18`）属于保守方向。
2. **新增 1 个预注册诊断臂 `kv_post18_grid_512`（主检验族外）**：若仅比较 `Early / Middle / Late` 三臂而出现 `Late > Middle > Early`，仍无法排除“加厚位置越深越好”的单调混杂。因此预注册 `post18`（`L0..9=256, L10..17=0, L18..25=1472, L26..27=0`），保持完全相同的多重集合 `{1472: 8, 256: 10, 0: 10}`，置于主检验族外作单调性证伪对照。
3. **4 臂自动化 C73 对齐校验**：`full_kv`、`kv_uni28_grid_512`、`kv_late18_grid_512`、`kv_trunc16_grid_512` 与 C73 逐一对应。`--compare-c73` 强制校验 `mask_hash`、`position_hash`、`visual_layer_tokens`、`visual_kv_bytes`、`total_kv_bytes` 100% 一致，并报告 `max|Δlogit|`、`mean|Δlogit|`、预测翻转数及各指标差值。
4. **修复 C73 计时混叠与显存记录缺口**：C73 将 9 臂 `evict_ms` 合并计时且未记录峰值显存，首个视频含 CUDA warmup 噪声（`score_ms` 首视频 `184.9 ms` vs 中位数 `33.3 ms`）。C74 按臂独立计时 `select_ms`、`slice_ms`、`evict_ms = select_ms + slice_ms`、逐层 `layer_write_ms[28]` / `layer_score_ms[28]` 及各阶段峰值显存（明确标注为 harness 驻留口径，非独立部署值），同时报告 `mean` 与 `median`。
5. **精确双侧符号翻转检验与异常视频诊断**：对非零视频差值个数 `m <= 20` 的配对比较（C73 实测 `m = 13..16`），采用半空间枚举（固定首符号 `+1`，`2^(m-1)` 种配置）计算精确双侧 `p` 值；仅 `m > 20` 时回退至 `100,000` 次蒙特卡洛（含 `+1` 校正）。同步输出逐视频胜/负/平、完整 `per_video_deltas`、逐视频留一法（LOO）极值、前二正收益视频贡献占比及逐题翻转明细。

## 3. 冻结实验协议（8 臂：7 核心 + 1 预注册诊断）

严格复用 C73 的模型（`Qwen2.5-VL-7B-Instruct` BF16 SDPA）、`Video-MME dev32` 512 帧缓存（SHA-256 强制校验）、`T33` 位置编码、四次选项循环轮换、严格无题写入（截断至 `<|vision_end|>`）、`use_cache=True`、`grid-balanced` 选择器（`<|vision_end|>` mRoPE 注意力 × `‖V‖₂`）与评分协议。所有受控臂总视觉 KV 预算严格固定为 **`14,336` 层-token（`28.00 MiB`）**。

| 实验臂 | 类型 | 28 层预算分布 | 有效层数 / 截止层 | 多重集合 | C73 对应锚 |
| --- | --- | --- | --- | --- | --- |
| `full_kv` | 核心参照 | `28 × N` | `28 / L27` | — | `full_kv` |
| `kv_uni28_grid_512` | 核心对照 | `28 × 512` | `28 / L27` | `{512: 28}` | `kv_uni_grid_512` |
| `kv_uni18_grid_512` | 核心对照 | `L0..9: 796, L10..17: 797, L18..27: 0` | `18 / L17` | `{796: 10, 797: 8, 0: 10}` | — |
| `kv_early18_grid_512` | 核心实验 | `L0..7: 1472, L8..17: 256, L18..27: 0` | `18 / L17` | `{1472: 8, 256: 10, 0: 10}` | — |
| `kv_mid18_grid_512` | 核心实验 | `L0..4: 256, L5..12: 1472, L13..17: 256, L18..27: 0` | `18 / L17` | `{1472: 8, 256: 10, 0: 10}` | — |
| `kv_late18_grid_512` | 核心实验 | `L0..9: 256, L10..17: 1472, L18..27: 0` | `18 / L17` | `{1472: 8, 256: 10, 0: 10}` | `kv_band_grid_512` |
| `kv_trunc16_grid_512` | 核心对照 | `L0..11: 843, L12..16: 844, L17..27: 0` | `17 / L16` | `{843: 12, 844: 5, 0: 11}` | `kv_trunc16_grid_512` |
| `kv_post18_grid_512` | 预注册诊断 | `L0..9: 256, L10..17: 0, L18..25: 1472, L26..27: 0` | `18 / L25` | `{1472: 8, 256: 10, 0: 10}` | — |

注：`kv_uni18`、`kv_early18`、`kv_mid18`、`kv_late18` 四臂具有完全相同的截止层（`L17`）、有效层数（`18`）、总预算（`14,336`）、选择算法与写入流程。禁止根据运行结果修改任何层间分配策略。

## 4. 预注册假设、检验族与判定标准

- **主指标**：`tie_fraction`（并列均分）；辅助指标：`strict_accuracy`、`argmax_accuracy`、`shift0`、`all4_strict`、`mean_margin`。
- **统计单位与检验**：以**视频**为独立统计单位（`n = 32`），计算配对 bootstrap 95% CI（`10,000` 次抽样，种子 `74`）、双侧符号翻转检验（`m <= 20` 时精确枚举，否则 `100,000` 次 MC + `+1` 校正）与 Holm-Bonferroni 校正。
- **主确认检验族（`m = 4`）**：
  - `H1_cutoff_redistribution`：`kv_uni18_grid_512 − kv_uni28_grid_512`（深层截断与预算重分配贡献）
  - `H2_nonuniform_at_L17`：`kv_late18_grid_512 − kv_uni18_grid_512`（同截止层下非均匀分配额外贡献）
  - `H3a_late_vs_early`：`kv_late18_grid_512 − kv_early18_grid_512`（L10–17 相对浅层加厚的位置特异性）
  - `H3b_late_vs_middle`：`kv_late18_grid_512 − kv_mid18_grid_512`（L10–17 相对中段加厚的位置特异性）
- **次级诊断检验族（`m = 7`，独立 Holm 校正）**：`D1_late_vs_post18`、`D2_late_vs_trunc16`、`D3_uni18_vs_trunc16`、`D4_total_late_vs_uni28`、`D5_mid_vs_early`、`D6_mid_vs_uni18`、`D7_early_vs_uni18`。
- **客观判定规则**（支持某假设须同时满足：`delta > 0`、`ci95[0] > 0`、`holm_p_primary < 0.05` 且 `leave_one_video_out_min_delta > 0`）：
  - 若 `H1` 成立而 `H2 / H3a / H3b` 不成立：降低对带通机制的判断，认定主要收益来自深层截断与重分配。
  - 若 `H2`、`H3a`、`H3b` 均通过且 `D1`（`late18 > post18`）方向为正：才考虑进入 C75 跨模型验证。
  - 允许阴性结果；`dev32` 上任何阳性结果仍仅属探索性发现，不宣称发现相变机制或顶会创新性。

## 5. 计时与显存边界声明

- **`measured_shared`（实测共享）**：视觉编码 `encode_s`、单遍全量 28 层写入 `shared_full_write_ms`（及逐层 `layer_write_ms[28]`）、全量显著性打分 `shared_score_ms`（及逐层 `layer_score_ms[28]`）、编码与写打分阶段峰值显存。
- **`measured_per_arm`（实测单臂）**：`select_ms`、`slice_ms`、`evict_ms = select_ms + slice_ms`、`read_ms` 以及各臂切片/读取阶段峰值显存（**均为多臂共享驻留 harness 口径，不得解释为独立部署显存**）。
- **`estimated_per_arm`（明确估算）**：`estimated_post_write_lm_1q_ms`、`estimated_post_write_lm_3q_ms`、`estimated_active_layers_write_ms`、`estimated_active_layers_score_ms`（均不含共享视觉编码、调度与真实写期早退开销，严禁当成端到端实测性能）。

## 6. 运行与离线审计命令

```bash
# AutoDL 云端一键运行（复用 /root/autodl-tmp/rely-ar-vlm 与 dev32 512f 缓存）
bash scripts/run_c74_autodl.sh

# 指定 C73 归档执行离线审计与 4 臂对齐检查
python -B -m research.visual_memory.c74 <c74_out_dir> --audit \
  --compare-c73 research/results/baselines_2026/c73_blind_kv_phase_512_b65f8d4d420f.tar.gz
```
