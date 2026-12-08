# Resource Calibration Summary (Accuracy-Blind)

> Accuracy/prediction fields excluded; selection uses resource alignment only.
> Reference: `/root/autodl-tmp/rely-ar-vlm/research/results/baselines_2026/stage1_diagnostics_128f/spatial2x2_merge_only_050/predictions.jsonl` | `kv_tol_mib=2.00` | `band_pct=5.0%`

| Arm | Q / V | Kept Vis (min / mean / max) | Ref Vis Mean | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Rel KV | Max Layer KV | Peak GPU (MiB) | Fwd / Wall (ms) | Status |
|---|---:|---|---:|---|---|---:|---:|---:|---:|---|
| `vmc_kv1700` | `12/4` | `1293 / 1703.5 / 1860` | `1840.0` | `76.29 / 99.72 / 112.72` | `-7.46 / +12.07` | `-6.96%` | `2551` | `17597.4` | `912.3 / 1039.3` | `unmatched_over_budget` |
| `vmc_kv1750` | `12/4` | `1293 / 1740.8 / 1912` | `1840.0` | `76.29 / 101.76 / 115.73` | `-5.42 / +14.41` | `-5.06%` | `2551` | `17608.8` | `912.2 / 1039.8` | `unmatched_over_budget` |
| `vmc_kv1800` | `12/4` | `1293 / 1777.2 / 1967` | `1840.0` | `76.29 / 103.74 / 117.75` | `-3.44 / +17.31` | `-3.21%` | `2551` | `17636.6` | `895.8 / 1022.3` | `band_matched` |
| `vmc_kv1850` | `12/4` | `1293 / 1806.0 / 2011` | `1840.0` | `76.29 / 105.31 / 119.68` | `-1.86 / +19.28` | `-1.74%` | `2551` | `17643.0` | `941.8 / 1084.9` | `band_matched` |

- Best resource-aligned arm: `vmc_kv1850`
