# C12 · 历史异构条件下的跨方法基线比较与共同缺陷分析（离线汇总）

2026-12-15，基于已核验本地 `dev32`（`512f`，32 视频 / 96 题，原始选项顺序 `shift=0`）与 `dev4_512f`（4 视频 / 12 题，`SDPA`）归档的离线统一口径核查。

## 结论

- 全量 orig 为 45/96，pos58 为 62/96。压缩方法相对前者有 7–16 题由错转对，相对后者为 1–3 题。两种参照的位置不同，跨位置翻转无法单独归因于压缩。
- pos58 正确的 62 题中，候选、STC、VideoMemComp 和 FluxMem 共同答错 8 题，至少三家答错 12 题。原因需逐题核查。此处单序的 8 题与后续 T33 四排列统计分别计算。
- 准确率和耗时分别来自 dev32 与 dev4，硬件、实际缓存和计时范围有差异。降级为历史描述，后续见[同机复核](../c12-paired/README.md)。

## 历史主表（`dev32` 96 题单序 + `dev4` 实测资源/耗时）

| 方法 | 额外外存 (MiB) | 主缓存 KV 均值 (MiB) | 过程 KV 峰值 (MiB) | 写入中位耗时 (ms) | 预填充中位耗时 (ms) | 干净前向中位 (ms) | 96 题准确率 | 破坏数/率 (vs `orig` 45) | 纠错数/率 (vs `orig` 51) | 破坏数/率 (vs `pos58` 62) | 纠错数/率 (vs `pos58` 34) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_orig` | 0.0 | 837.38 | — | — | — | — | 46.88% | — | — | 22 (35.48%) | 5 (14.71%) |
| `full_pos58` | 0.0 | — | — | — | — | — | 64.58% | 5 (11.11%) | 22 (43.14%) | — | — |
| `cand_raw` | 0.0 | 110.04 | — | — | — | — | 51.04% | 10 (22.22%) | 14 (27.45%) | 15 (24.19%) | 2 (5.88%) |
| `cand_merge` | 0.0 | 110.04 | 115.99 | 1913.3 | 210.3 | 2208.8 | 54.17% | 9 (20.00%) | 16 (31.37%) | 12 (19.35%) | 2 (5.88%) |
| `uniform` | 0.0 | 110.04 | — | — | — | — | 50.00% | 11 (24.44%) | 14 (27.45%) | 15 (24.19%) | 1 (2.94%) |
| `stc` | 0.0 | 110.04 | 115.99 | 1084.4 | 210.7 | 1298.0 | 50.00% | 10 (22.22%) | 13 (25.49%) | 17 (27.42%) | 3 (8.82%) |
| `vmc` | 0.0 | 107.71 | 316.42 | 2961.6 | 1106.0 | 5822.8 | 41.67% | 12 (26.67%) | 7 (13.73%) | 24 (38.71%) | 2 (5.88%) |
| `flux` | 0.0 | 129.61 | 139.40 | 1706.9 | 221.7 | 2767.5 | 48.96% | 9 (20.00%) | 11 (21.57%) | 16 (25.81%) | 1 (2.94%) |

- **外存型对照（4 排列均值，RTX 6000D，不可与单序直接比准确率）**：`StreamingTOM OQM (4-bit raw 1900)` 需额外档案 `338.52 MiB`、写入 `1945.2 ms`、读取 `95.3 ms`，4 排列 `orig` 均值 `51.30%`；`Option C v2 (INT4 L26 1900)` 需额外特征档案 `38.96 MiB`、写入 `769.2 ms`、读取 `320.3 ms`，4 排列 `orig` 均值 `49.48%`。

## 口径与边界说明

- **写入耗时 vs 回答耗时**：基于 `dev4_512f` 带 profiler 的 4 方法分解（[profile_summary.json](../../../research/results/baselines_2026/profile_512f_dev4/summary/profile_summary.json)），写入耗时取 `vit_ms + select_or_compress_ms + merge_ms` 中位数，预填充耗时取 `prefill_ms` 中位数；`干净前向中位` 取关闭 profiler 后三轮交错测时（[timing_summary.json](../../../research/results/baselines_2026/interleaved_timing_dev4_run38/summary/timing_summary.json)）。
- **硬件与排列边界**：`cand_*`、`uniform`、`stc` 与 `full_pos58` 的 96 题单序成绩来自 RTX 6000D，而 Run 37 的确定性 `vmc` 与 `flux` 96 题来自 RTX 5090；以上 `96q` 主比较均为 `shift=0` 单序，后续另有四排列同机对照。详细数据见 [methods.csv](methods.csv)、[broken_overlap.csv](broken_overlap.csv) 与 [questions_96q.csv](questions_96q.csv)。

## 复现

```bash
python -B -m research.visual_memory.c12_offline_audit
python -B -m pytest -q tests/test_c12_offline_audit.py
```

[方法汇总](methods.csv) · [破坏重合](broken_overlap.csv) · [逐题明细](questions_96q.csv) · [汇总 JSON](summary.json) · [输入摘要](SHA256SUMS)
