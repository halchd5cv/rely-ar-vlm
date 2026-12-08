# Resource Calibration Summary (Accuracy-Blind)

> Accuracy/prediction fields excluded; selection uses resource alignment only.
> Reference: `/root/autodl-tmp/rely-ar-vlm/research/results/baselines_2026/stage1_diagnostics_128f/spatial2x2_merge_only_050/predictions.jsonl` | `kv_tol_mib=2.00` | `band_pct=5.0%`

| Arm | Q / V | Kept Vis (min / mean / max) | Ref Vis Mean | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Over-tol Q / V | Rel KV | Final Max-Layer KV | Peak GPU (MiB) | Fwd / Wall (ms) | Status |
|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `flux_128f050_s4_m8_sim045` | `96/32` | `1238 / 1924.0 / 2423` | `1900.0` | `73.28 / 111.35 / 137.98` | `+1.31 / +27.51` | `52 / 20` | `+1.19%` | `-` | `19831.2` | `604.3 / 725.6` | `band_matched` |
| `vmc` | `96/32` | `1293 / 1882.2 / 2027` | `1900.0` | `76.29 / 109.07 / 119.68` | `-0.97 / +19.28` | `57 / 19` | `-0.89%` | `2798` | `19296.5` | `875.9 / 1004.7` | `band_matched` |
| `stc` | `96/32` | `1600 / 1900.0 / 1920` | `1900.0` | `92.20 / 110.04 / 117.09` | `+0.00 / +0.00` | `0 / 0` | `+0.00%` | `-` | `22523.5` | `455.2 / 614.9` | `strict_matched` |

- Best resource-aligned arm: `stc`
