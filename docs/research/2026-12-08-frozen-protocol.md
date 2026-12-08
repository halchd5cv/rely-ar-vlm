# 正式冻结协议（Frozen Evaluation & Timing Protocol, 2026-12-08）

> 在完成 Run 35 根因定位、Run 36 `dev4_512f` 确定性严格门禁（`PASS`）、Run 37 主档 `512f` 96 题确定性补测及 `FlashAttention-2` 实机探测后，正式冻结以下实验配置、测量口径与独立确认方案，后续 Run 38（交错重复测时）与 Run 39（独立长视频一次性盲测）严格按本协议执行，不再更改选择器、合并阈值或预算参数。

---

## 1. 冻结软件与硬件环境

- **基础模型与精度**：`Qwen2.5-VL-7B-Instruct`（`bfloat16`，`AutoProcessor` 原生视频输入路径）
- **注意力后端**：**`sdpa`**（Run 37 实机探测确认 `RTX 5090 / PyTorch 2.12.1+cu130 / CUDA 13.0` 环境未安装 `flash_attn`，`sdpa` 为全部四方法共同可用且语义一致的唯一冻结后端）
- **基线代码版本**：
  - `STC`：本地适配实现 `research/visual_memory/eval_stc.py`
  - `Video-MemComp`：本地适配 `research/visual_memory/eval_videomemcomp.py`（对应 `hhnk666/VideoMemComp@754fcc4`）
  - `FluxMem`：官方算法加载 `research/visual_memory/eval_fluxmem.py`（对应 `ShareLab-SII/FluxMem@6fdbf65`）
- **优化取舍**：逐网格合并向量化正式**跳过**（Run 33 Profile 实测合并仅占候选前向 `4.0%` / `84.9 ms`，不构成主瓶颈）。

---

## 2. 唯一冻结候选与三固定对照（主档 `512f`）

| 角色 | 方法标识 | 冻结参数 |
|---|---|---|
| **唯一候选** | `StreamingZeroProbe_spatial2x2_merge_only` | `--method StreamingZeroProbe --budget-ratio 0.125 --token-cap 1900 --spatial-block-size 2 --merge-mode merge_only --merge-threshold 0.5` |
| **基线 1** | `STC` | `--method STC --budget-ratio 0.125 --token-cap 1900 --cacher-strategy selective --cache-interval 2 --update-token-ratio 0.25 --selector-metric cosine --prune-strategy gaussian --channel-keep-ratio 0.5 --encode-chunk-size 1` |
| **基线 2** | `VideoMemComp` | `--method VideoMemComp --budget-ratio 0.125 --drop-threshold 0.5 --in-frame-threshold 0.75 --kv-budget-per-layer 1750 --budget-strategy tri_hybrid --deterministic` |
| **基线 3** | `FluxMem` | `--method FluxMem --budget-ratio 0.125 --short-frames 2 --medium-frames 4 --pair-sim-threshold 0.32 --seed 42 --reset-seed-per-item --fresh-algo-per-item --deterministic` |

---

## 3. 确定性与可复现协议

- 所有正式评测与测时统一导出 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。
- `FluxMem` 与 `Video-MemComp` 必须显式启用 `--deterministic`（对应 `torch.use_deterministic_algorithms(True, warn_only=True)`），已由 Run 36 在 `dev4_512f` 12 题上通过 `summarize_profile --require-refs --strict-gate --max-pred-flips 0 --max-logit-diff 0.0` 验证（`EXIT_CODE=0`, `Overall Gate: PASS`）。
- 若需对外部方法补充随机性报告，必须按预登记固定参数与种子运行，禁止挑选单次最高分。

---

## 4. 资源与显存汇报口径

- **主预算匹配分类**：继续沿用 [2026-12-08-resource-matching-protocol.md](2026-12-08-resource-matching-protocol.md) 定义的最终主缓存 `kv_mib` 匹配等级（`strict` / `band` / `unmatched`）。
- **过程峰值分离报告**：对流式重压缩 KV 的 `Video-MemComp`，除最终主缓存 `kv_mib` 外，单独报告经 Run 34 实测的去重同时存活 KV 存储峰值（`dev4_512f` 均值/最大 `309.61 / 316.42 MiB`，`at_cache_rebuild_handoff` 阶段）与 PyTorch allocator 峰值显存（`peak_gpu_mib`），不替换、不混淆最终主缓存配对协议。

---

## 5. 无诊断交错重复测时协议（Run 38）

- **测试集**：`dev4_512f.jsonl`（4 个代表性开发视频 / 12 题，覆盖视觉网格与文本长度边界）。
- **计时洁净条件**：全程关闭 `--collect-profile`（`collect_profile=False`），保持审计字段在计时外，统一 `--warmup-items 1`。
- **3 轮交错（未完全位置平衡）顺序**：
  - Round 1：`Candidate -> STC -> VideoMemComp -> FluxMem`
  - Round 2：`FluxMem -> VideoMemComp -> STC -> Candidate`
  - Round 3：`STC -> FluxMem -> Candidate -> VideoMemComp`
- **报告指标**：每臂汇报跨 3 轮的 `forward_ms` 与 `wall_ms` 中位数、IQR（P75–P25）、min–max 范围、均值、`peak_gpu_mib`、最终 `kv_mib` 及轮间预测翻转数。

---

## 6. 独立长视频一次性盲测协议（Run 39）

- **严格防泄漏排除集**：从全量 `Video-MME` 长视频集中排除 [excluded_history_videos.jsonl](../../research/data/manifests/excluded_history_videos.jsonl) 记录的全部 **116 个历史试点、开发与诊断视频 ID**（涵盖 `visual_memory_pilot_archive` 与 `baselines_2026` 全部 32 个开发视频），并在运行时叠加排除云端 `videomme_unseen_long32_512f.jsonl` 中的全部视频 ID 后执行交集为空的硬断言。
- **主检验族（预登记）**：主档 **`512f`** 下唯一候选对三大基线（`STC`、`Video-MemComp`、`FluxMem`）的 **3 项**按视频簇配对检验：
  - 配对准确率差（Mean ΔAcc）、按视频整簇 Bootstrap 95% CI（`n_boot=2000`）、双向置换检验 `p` 值、Holm-Bonferroni 校正 `p` 值与 McNemar 检验。
- **盲测纪律**：在独立集上按实测最终 KV 重新计算资源匹配等级（`strict` / `band` / `unmatched`）并报告准确率—延时—显存三维 Pareto 取舍；盲测结果一经产出即如实归档，**严禁根据盲测结果回调任何阈值、选择器或预算参数**。

---

## 7. 结项记录（Run 39 一次性盲测结果）

- 本冻结协议已于 Run 39（提交 `c735419`）完成一次性独立长视频盲测（`60 videos / 180 questions`，与所列116个历史视频ID无交集）。
- 实测结果：`Candidate 53.3% (96/180)` vs `STC 54.4% (98/180, Holm p=1.0000)`、`VideoMemComp 56.7% (102/180, Holm p=1.0000)`、`FluxMem 53.9% (97/180, Holm p=1.0000)`；**未确认准确率超越，严格遵守纪律未回调任何参数，本冻结协议及 Cycle 1 正式归档封存**（详表见 [BLIND_SUMMARY.md](../../research/results/baselines_2026/blind_long_512f_run39/summary/BLIND_SUMMARY.md)）。

### Run35–39审核口径补充（2026-12-08）

独立确认未支持准确率超越，不能解释为已证明劣于或等效。Run38统计先逐题取三轮中位数再跨题汇总，IQR不是轮间测量噪声区间；速度比限定为冻结确定性配置与4开发视频。约310MiB VMC过程KV是开发子集诊断值，不是60视频盲测实测。Run39本地ID排除复核通过，原始manifest尚需从云端补档重算SHA。“未安装FA2”不是FA2性能验收。后续Cycle2以研究方向文末为准，问题108–110已记入纠错记录。
