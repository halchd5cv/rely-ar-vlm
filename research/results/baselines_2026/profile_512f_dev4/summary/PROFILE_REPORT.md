# Module Profile & Observed Process-KV High-Watermark Report

> Diagnostic profile & boundary-observed KV high-watermark summary on representative dev subset. Not a replacement for formal interleaved timing without profiler overhead; boundary KV measurements do not capture transient allocator temporaries inside attention kernels.

## 1. Module Timing Breakdown (mean / median ms)

| Arm | Q / V | Warmup | Prep | ViT | Select / Comp | Merge | Prefill | Forward | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `candidate_512f_cap1900` | `12/4` | `1` | `544.9/550.2` | `1641.3/1623.1` | `206.6/205.6` | `84.9/84.6` | `213.0/210.3` | `2148.8/2136.5` | `2693.7/2698.3` |
| `stc_512f_cap1900` | `12/4` | `1` | `548.8/551.2` | `984.6/990.2` | `94.3/94.2` | `0.0/0.0` | `213.1/210.7` | `1294.9/1300.1` | `1843.8/1853.6` |
| `vmc_512f_kv1750` | `12/4` | `1` | `561.0/556.1` | `1640.5/1612.6` | `1316.2/1349.0` | `0.0/0.0` | `1080.9/1106.0` | `4045.2/4076.8` | `4606.2/4629.4` |
| `flux_512f_s2_m4_sim032` | `12/4` | `1` | `550.0/554.2` | `1631.8/1613.6` | `89.6/93.3` | `0.0/0.0` | `209.5/221.7` | `1933.8/1935.4` | `2483.7/2482.4` |

## 2. Final KV vs Boundary-Observed Process KV & GPU Peak

| Arm | Final KV mean / max (MiB) | Obs Peak KV mean / max (MiB) | Final Max-Layer | Obs Peak Layer | Peak Stage(s) | Peak GPU (MiB) |
|---|---:|---:|---:|---:|---|---:|
| `candidate_512f_cap1900` | `110.46 / 115.99` | `110.46 / 115.99` | `2121` | `2121` | `single_pass_prefill` | `19409.8` |
| `stc_512f_cap1900` | `110.46 / 115.99` | `110.46 / 115.99` | `2121` | `2121` | `single_pass_prefill` | `18858.3` |
| `vmc_512f_kv1750` | `109.08 / 112.38` | `109.10 / 112.38` | `4194` | `4194` | `after_chunk_append` | `19406.1` |
| `flux_512f_s2_m4_sim032` | `109.27 / 139.40` | `109.27 / 139.40` | `2549` | `2549` | `single_pass_prefill` | `19466.0` |

## 3. Parity Check vs Archived Predictions

| Arm | Checked Q | Non-Finite | Max |ΔLogit| | Pred Flips |
|---|---:|---:|---:|---:|
| `candidate_512f_cap1900` | `12` | `0` | `0.000000` | `0` |
| `stc_512f_cap1900` | `12` | `0` | `0.000000` | `0` |
| `vmc_512f_kv1750` | `12` | `0` | `0.250000` | `0` |
| `flux_512f_s2_m4_sim032` | `12` | `0` | `1.875000` | `5` |
