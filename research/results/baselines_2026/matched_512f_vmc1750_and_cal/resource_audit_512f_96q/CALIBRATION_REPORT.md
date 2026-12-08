# Resource Calibration Summary (Accuracy-Blind)

> Accuracy/prediction fields excluded; selection uses resource alignment only.
> Reference: `/root/autodl-tmp/rely-ar-vlm/research/results/baselines_2026/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl` | `kv_tol_mib=2.00` | `band_pct=5.0%`

| Arm | Q / V | Kept Vis (min / mean / max) | Ref Vis Mean | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Rel KV | Max Layer KV | Peak GPU (MiB) | Fwd / Wall (ms) | Status |
|---|---:|---|---:|---|---|---:|---:|---:|---:|---|
| `vmc_kv1750_96q` | `96/32` | `1770 / 1857.4 / 1932` | `1900.0` | `101.45 / 107.71 / 114.46` | `-2.33 / +1.75` | `-2.12%` | `4232` | `19407.4` | `4160.2 / 4716.1` | `strict_matched` |
| `stc_gaussian_cap1900_96q` | `96/32` | `1900 / 1900.0 / 1900` | `1900.0` | `108.06 / 110.04 / 115.99` | `+0.00 / +0.00` | `+0.00%` | `-` | `19415.0` | `1351.8 / 1941.9` | `strict_matched` |

- Best resource-aligned arm: `stc_gaussian_cap1900_96q`
