# 正式资源匹配协议与少量开发视频校准方案（2026-12-08）

> **目的**：落实 [研究方向](../../研究方向.md) 与 [纠错记录](../../纠错记录.md)（第 89 进展、第 93、94 进展、第 95 项）对三大 CCF-A 基线（`STC`、`Video-MemComp`、`FluxMem`）的正式资源对齐要求：先在不看准确率的前提下，用预先固定的少量开发视频校准原生参数，再按预注册判据判定各基线是否进入同资源上限比较组。

---

## 1. 固定可比前提与计时边界

1. **统一输入与推理环境**：
   - 模型：`Qwen2.5-VL-7B-Instruct`（`bfloat16`），校准与资源匹配阶段统一使用 `attn_implementation=sdpa`（保证 `Video-MemComp` / `merge_with_logw` 等 4D 加性掩码路径可用；最终冻结前单独完成 `FlashAttention-2` 实测验收）。
   - 输入入口：原生 `videos` 接口、相同有序抽帧清单、相同 ChatML 模板与 MCQA 选项 logits 评分（`extract_option_choice`），每组独立进程运行。
2. **统一审计与计时边界（#89 进展）**：
   - `eval_native_videos.py` 已将 `_compute_input_sha256_16`、`_compute_kept_indices_sha256_16` 与 `kept_indices` 序列化移至 `forward_ms` 与 `wall_ms` 计时区间之外，并在 `summary.json` 中显式记录 `audit_timing_scope="outside_wall_and_forward"`、`compute_audit_hashes`、`save_kept_indices`、`torch_version` 与 `transformers_version`。
   - **禁止事后估算扣时**；带 profiler 的模块分解运行与无 profiler 的正式交错重复测时严格分置。

---

## 2. 资源计量口径（#93 & #95）

1. **区分名义比例、逐题数量与跨题均值（#95）**：
   - 必须同时报告名义参数（`budget_ratio` / `token_cap`）、逐题实际保留视觉 token 数 `kept_vis_tokens`（及 `total_vis_tokens`）与跨题均值 `mean_kept_vis_tokens`。
   - 例：`128f @ 0.25` 下，`total_vis_tokens` 在 90 题为 `3840`（留 `960`）、在 6 题为 `3200`（留 `800`），跨题均值才是 `950.0`。
2. **区分“最终 KV 上限”与“全过程瞬时峰值”（#93）**：
   - **最终总 KV 占用（`final_kv_mib`）**：预填充结束后 `past_key_values` 全部 28 层的实际字节数。在 `Qwen2.5-VL-7B-Instruct`（`bfloat16`，28 层、4 KV heads、`head_dim=128`）上，单 token 全层 KV 固定占 `28 × 2 × 4 × 128 × 2 = 57,344 B = 56 KiB ≈ 0.0546875 MiB`。
   - **最终最长层与过程峰值分别记录**：现有 `max_layer_kv_len` 是预填充结束后各层KV长度的最大值，不是运行过程峰值；`peak_gpu_mib` 是allocator整体峰值。过程KV总字节及最长层高水位尚未采集，需在块追加/压缩前后另行记录。本协议当前匹配最终总KV，不声称全过程峰值匹配。
3. **为何 `110.04 MiB` 不能直接当作逐题硬上限**：
   - 候选 `StreamingZeroProbe_spatial2x2_merge_only` 在 `512f cap1900` 上每题严格保留 `1900` 视觉 token，但因各题文本提示长度不同，`final_kv_mib` 分布在 **`[108.06, 115.99] MiB`**，均值为 **`110.04 MiB`**。因此资源上限必须按**同题目逐题配对参照**（逐题 `Δkv_mib = arm_kv_mib - ref_kv_mib` 与跨题均值 `mean_kv_mib`）定义。

---

## 3. 候选参照档位与正式匹配判据

### 3.1 候选参照档位（基于当前保留主候选 `StreamingZeroProbe_spatial2x2_merge_only`）

| 档位 | 目标用途 | `total_vis_tokens` 分布 | 候选 `kept_vis_tokens` | 候选 `final_kv_mib`（min / mean / max） |
|---|---|---|---|---|
| **`512f cap1900`** | **主档位（优先完成）** | `12800`（6q）/ `15360`（90q） | `1900`（逐题固定） | `108.06 / 110.04 / 115.99 MiB` |
| **`128f @ 0.25`** | 补充对照（低预算） | `3200`（6q）/ `3840`（90q） | `800` / `960`（均值 `950.0`） | `48.45 / 58.09 / 64.59 MiB` |
| **`128f @ 0.50`** | 补充对照（中预算） | `3200`（6q）/ `3840`（90q） | `1600` / `1920`（均值 `1900.0`） | `92.20 / 110.04 / 117.09 MiB` |

### 3.2 预注册匹配分级判据（与 `calibrate_resource_protocol.py` 完全一致）

在相同 `(video_id, question_id)` 集合上，设容差参数为 `kv_tol_mib = 2.0 MiB`（约合 `36.6` 个全层 token 文本/余量缓冲）、相对带宽 `band_pct = 5%`（`0.05`）：

- **`strict_matched`（满足预注册逐题容差与均值规则；不是零容差硬上限）**：
  `arm_mean_kv_mib <= ref_mean_kv_mib` **且** `max_i (arm_kv_mib[i] - ref_kv_mib[i]) <= +2.0 MiB` **且** `arm_mean_kv_mib >= ref_mean_kv_mib × (1 - 0.05)`。
- **`under_budget`（低于候选预算）**：
  `arm_mean_kv_mib < ref_mean_kv_mib × (1 - 0.05)` **且** `max_i (arm_kv_mib[i] - ref_kv_mib[i]) <= +2.0 MiB`（若某基线实际更省资源，可保留为严格省预算对照，但汇报时注明实际更低资源占用）。
- **`band_matched`（±5% 带宽近似匹配）**：
  未满足前两项（例如局部单题超出 `+2.0 MiB` 或均值略高于参照 `<= 5%`），但 `|arm_mean_kv_mib - ref_mean_kv_mib| / ref_mean_kv_mib <= 0.05`。进入对比表时必须显式标注 `Δkv_mib` 与 `Δkept_vis`。
- **`unmatched_over_budget`（未匹配 / 超预算对照）**：
  上述三类均未满足时的兜底标签，包括均值高于+5%，以及均值低于−5%但某题差值高于+2MiB。标签沿用已有产物，报告时解释具体违反项，不将其一概称为均值超预算。**严禁通过未经说明的额外硬截断冒充原方法凑进上限**；应保留原算法机制，将其明确列为**资源不匹配原生对照（Unmatched Native Control）**，在三维 Pareto 曲线中如实汇报资源与准确率取舍，且不得宣称“已完成同上限超越”。

> **现有 Stage 2 摸底归类预览（96 题，待校准网格补跑）**：
> - `STC (gaussian, token_cap=1900, 512f)`：`kept=1900.0`，`kv=110.04 MiB` → 预计 `strict_matched`。
> - `VideoMemComp (kv_budget_per_layer=1900, 512f)`：`kept=2007.4`，`kv=115.91 MiB`（相对 `110.04 MiB` 偏高 `+5.34%`）→ 属于 `unmatched_over_budget`，需下调 `kv_budget_per_layer` 校准。
> - `FluxMem (compact 4/12/0.50, 512f)`：`kept=4855.3`，`kv=271.66 MiB`（`+146.87%`）→ `unmatched_over_budget`，需测试原生更紧凑参数组合是否能进入目标范围。

---

## 4. 预注册 4 视频开发校准子集与原生参数网格

### 4.1 固定 4 视频校准集（共 12 题）

从已有 32 个开发视频中，**仅依据视觉输入形状（`total_vis_tokens`）与提示文本长度（`txt_chars`）覆盖边界**，事先固定以下 4 个视频（**严禁按准确率挑选视频或参数**）：

| `video_id` | 覆盖类型 | `512f total_vis`（`128f`） | 提示文本字符数范围 | 候选 `512f` 参考 `kv_mib` |
|---|---|---:|---:|---:|
| `7tLtu3QT2OI` | 较小视觉网格 + 中长文本 | `12800`（`3200`） | `84..402` | `108.66..112.16 MiB` |
| `1wzgMHrkrys` | 标准视觉网格 + 最短文本（KV 下界） | `15360`（`3840`） | `118..139` | `108.77..109.05 MiB` |
| `1O1TfTrEnss` | 标准视觉网格 + 中位文本 | `15360`（`3840`） | `159..335` | `109.48..111.02 MiB` |
| `2LDriAWltwM` | 标准视觉网格 + 最长文本（KV 上界） | `15360`（`3840`） | `193..739` | `109.59..115.99 MiB` |

### 4.2 各基线原生校准参数网格

校准脚本 `research/visual_memory/calibrate_resource_protocol.py` **屏蔽全部准确率与预测字段**（`correct` / `acc` / `pred` 不进入输出与选型逻辑），仅输出资源指标与匹配分级：

1. **`STC`**：保留已验证的 `--token-cap 1900`（`512f`）、`--budget-ratio 0.25`（`128f`）与 `--budget-ratio 0.50`（`128f`）；在 4 视频子集上仅做计时边界核对。
2. **`Video-MemComp`**（固定原生 `drop_threshold=0.5, in_frame_threshold=0.75, budget_strategy=tri_hybrid`）：
   - `512f cap1900` 校准：`--kv-budget-per-layer ∈ {1650, 1750, 1800, 1850}`（因尾部文本与块边界追加约 `~100` token，预计 `1750–1800` 附近可使最终 `kv_mib` 落入 `<= 110.04 MiB`）。
   - `128f @ 0.25` 校准：`--kv-budget-per-layer ∈ {750, 800, 850, 900}`。
   - `128f @ 0.50` 校准：`--kv-budget-per-layer ∈ {1700, 1750, 1800, 1850}`。
3. **`FluxMem`**（仅使用官方 `FluxMem` 类的原生参数 `short_frames`、`medium_frames` 与 `pair_sim_threshold`，注：`eval_fluxmem.py` 中 `pair_distance_threshold = 1.0 - pair_sim_threshold`，因此**调低 `pair_sim_threshold` 会增大允许合并距离、增强压缩**）：
   - 原生校准网格：`(short=2, medium=6, pair_sim=0.35)`、`(short=2, medium=4, pair_sim=0.25)`、`(short=1, medium=2, pair_sim=0.15)`。
   - 同时保留官方默认 `(8, 32, Otsu)` 与已跑紧凑 `(4, 12, 0.50)` 作为原生曲线点。若上述最紧原生组合仍超过 `+5%`（`> 115.54 MiB`），则直接认定 `FluxMem` 在该预算下属 `unmatched_over_budget` 原生对照，不额外强行裁剪其源码。

### 4.3 校准选型与后续执行顺序

1. 优先在云端运行 `scripts/run_resource_calibration_autodl.sh`（默认先跑 `512f` 4 视频 12 题网格，耗时极短；如需同步校准 `128f`，可设 `RUN_128F_CAL=1`）。
2. 从 `CALIBRATION_REPORT.md` 中按以下纯资源优先级选出各基线的正式配置：
   `strict_matched`（均值最接近 `ref_mean_kv_mib`） > `band_matched`（`|Δkv_mib|` 最小） > `under_budget`（均值最接近 `ref_mean_kv_mib`） > 声明为 `unmatched_over_budget`（保留原生曲线）。
3. 选定配置写回实验日志后，再按顺序补跑缺失的 96 题完整对照（先 `512f cap1900` 缺项，再 `128f @ 0.25 / 0.50` 缺项），随后进入模块级 Profile 与有条件合并向量化。

---

## 5. Run 28 实机校准进展（2026-12-08）

在 4 视频 / 12 题开发子集 `dev4_512f.jsonl` 上完成首次无准确率盲校准（归档于 [CALIBRATION_REPORT.md](../../research/results/baselines_2026/resource_calibration_dev4/cal_512f/summary/CALIBRATION_REPORT.md)）：

- **`STC`（`512f cap1900`）**：`stc_gaussian_cap1900` 保持 `1900.0` / `110.46 MiB`（`ΔKV=+0.00/+0.00`），确认 **`strict_matched`**。
- **`Video-MemComp`（`512f cap1900`）**：已冻结 **`--kv-budget-per-layer 1750`**（`kept 1834/1874.8/1926`，`kv 105.98/109.08/112.38 MiB`，`ΔKV mean=-1.38 / max=+1.42 MiB`，`max_layer_kv_len=4194`，**`strict_matched`**），进入 96 题全量对照（`--kv-budget-per-layer 1800` 为 `band_matched`，`ΔKV max=+4.16 MiB`）。
- **`FluxMem`（`512f` 夹逼细化中）**：`(2, 6, 0.35)` 为 `2322.8` / `133.58 MiB`（`+20.93%`，`unmatched_over_budget`），`(2, 4, 0.25)` 为 `1020.2` / `62.35 MiB`（`-43.56%`，`under_budget`），目标预算已被夹逼在 `pair_sim ∈ [0.25, 0.35]` 之间。下一轮通过 `scripts/run_matched_512f_and_flux_cal_autodl.sh` 补跑 `(2,4,0.30)`、`(2,4,0.32)`、`(2,6,0.30)`、`(2,6,0.32)` 与 `128f` 校准网格。



## 6. Run29后验收状态（历史）（2026-12-08）

VMC512f kv1750已在96题通过既定最终KV带容差协议，9题高于参照但均未超过+2MiB。FluxMem512f(2,4,0.32)仅在12题均值band匹配，9题超过逐题+2MiB；需固定参数跑96题重新判级。128f VMC800/1850仅为band校准配置，待全量验收；FluxMem128f两档仍待有限次数校准。前文Run28之后的“下一轮”保留历史意义，当前以研究方向末尾为准。所有已跑参数的匹配阈值和选择规则保持原样，不据准确率回改。

---

## 7. Run 30 96 题验收与 `FluxMem 128f` 预登记一维网格（2026-12-08）

1. **Run 30 全量 96 题复核结论**：
   - `FluxMem 512f (2,4,0.32)` 在 96 题实测 `138.55 MiB`（`+25.91%`，`71/96` 题 / `24/32` 视频超 `+2 MiB`），判级为 **`unmatched_over_budget`**。停止继续调参，以原生曲线（`official 416.11` / `compact 271.66` / `tight 138.55 MiB`）入表。
   - `VideoMemComp 128f@0.25 (kv800)`（`57.04 MiB`, `-1.80%`, `6/96` 题超容差）与 `128f@0.50 (kv1850)`（`109.07 MiB`, `-0.89%`, `57/96` 题超容差）在 96 题上均保持 **`band_matched`**（非严格逐题上限）。
2. **`FluxMem 128f` 预登记有限一维校准网格**（按 #101 固定 `short_frames`/`medium_frames`，仅改变 `pair_sim_threshold`，最多一轮于原 4 视频子集运行后一次性上 96 题，无合格档则保留原生曲线）：
   - **`128f @ 0.25`**：固定 `short_frames=2, medium_frames=4`，预登记 `pair_sim_threshold ∈ {0.33, 0.36, 0.40}`（与已归档 `(2,4,0.25)`、`(2,4,0.30)` 同轴汇总）。
   - **`128f @ 0.50`**：固定 `short_frames=4, medium_frames=8`，预登记 `pair_sim_threshold ∈ {0.35, 0.40, 0.45}`。
3. **Run 31 校准选定配置（4 视频 12 题，下一步一次跑 96 题不回调）**：
   - **`128f @ 0.25`**：选定 **`(short=2, medium=4, pair_sim=0.36)`**（`59.00 MiB`, `+3.75%`, `4/12` 题超 `+2 MiB`, `band_matched`）。
   - **`128f @ 0.50`**：选定 **`(short=4, medium=8, pair_sim=0.45)`**（`102.44 MiB`, `-4.42%`, `4/12` 题超 `+2 MiB`, `band_matched`）。
4. **Run 32 96 题收官判级（优先级 2 结束）**：
   - `FluxMem 128f@0.25 (2,4,0.36)`：96 题实测 `64.46 MiB`（`+10.97%`, `62/96` 题 / `22/32` 视频超 `+2 MiB`）→ **`unmatched_over_budget`**（按协议停调并入原生对照）。
   - `FluxMem 128f@0.50 (4,8,0.45)`：96 题实测 `111.35 MiB`（`+1.19%`, `52/96` 题 / `20/32` 视频超 `+2 MiB`）→ **`band_matched`**。
   - 至此三档 × 三核心基线在开发集上的资源校准及全量对照已收齐（不等于全部配平），后续进入优先级 3（过程 KV 高水位、模块级 Profile、有条件合并向量化与统一测时）。




## 8. Run 32 后最终开发集状态（2026-12-08审计）

| 档位 | STC | Video-MemComp | FluxMem |
| --- | --- | --- | --- |
| 512f cap1900 | strict_matched | kv1750，strict_matched | (2,4,0.32)，unmatched_over_budget |
| 128f @0.25 | strict_matched | kv800，band_matched | (2,4,0.36)，unmatched_over_budget |
| 128f @0.50 | strict_matched | kv1850，band_matched | (4,8,0.45)，band_matched |

三档已完成96题，关闭历史“下一步补全量”的任务，不再按全量结果调整参数。保留原分级规则：strict允许逐题+2MiB容差，band仅为均值带宽；不将任一类别解释为全过程KV硬约束。主档VMC平均107.71MiB低于候选110.04MiB，因此不能把候选对所有基线概括为预算更严。原生默认与其他已跑曲线点继续保留。

下一轮测量过程KV和模块成本，边界观测高水位与allocator峰值分开；无此数据则标缺失。独立视频确认时使用已冻结参数重新计算资源类别，失配须报告，不允许依据确认集调参。执行细节以研究方向文末Run30–32计划为准。
