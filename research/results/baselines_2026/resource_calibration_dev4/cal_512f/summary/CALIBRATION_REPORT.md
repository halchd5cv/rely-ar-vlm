# Resource Calibration Summary (Accuracy-Blind)

> Accuracy/prediction fields excluded; selection uses resource alignment only.
> Reference: `/root/autodl-tmp/rely-ar-vlm/research/results/baselines_2026/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl` | `kv_tol_mib=2.00` | `band_pct=5.0%`

| Arm | Q / V | Kept Vis (min / mean / max) | Ref Vis Mean | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Rel KV | Max Layer KV | Peak GPU (MiB) | Fwd / Wall (ms) | Status |
|---|---:|---|---:|---|---|---:|---:|---:|---:|---|
| `candidate_cap1900_sanity` | `12/4` | `1900 / 1900.0 / 1900` | `1900.0` | `108.66 / 110.46 / 115.99` | `+0.00 / +0.00` | `+0.00%` | `-` | `19400.5` | `2177.7 / 2728.1` | `strict_matched` |
| `stc_gaussian_cap1900` | `12/4` | `1900 / 1900.0 / 1900` | `1900.0` | `108.66 / 110.46 / 115.99` | `+0.00 / +0.00` | `+0.00%` | `-` | `19302.7` | `1338.1 / 1875.0` | `strict_matched` |
| `vmc_kv1650` | `12/4` | `1734 / 1774.8 / 1826` | `1900.0` | `100.52 / 103.61 / 106.91` | `-6.85 / -4.05` | `-6.20%` | `3972` | `19384.3` | `4028.5 / 4584.7` | `under_budget` |
| `vmc_kv1750` | `12/4` | `1834 / 1874.8 / 1926` | `1900.0` | `105.98 / 109.08 / 112.38` | `-1.38 / +1.42` | `-1.25%` | `4194` | `19405.5` | `3986.4 / 4553.3` | `strict_matched` |
| `vmc_kv1800` | `12/4` | `1884 / 1924.8 / 1976` | `1900.0` | `108.72 / 111.81 / 115.12` | `+1.35 / +4.16` | `+1.23%` | `4305` | `19418.1` | `3997.2 / 4559.6` | `band_matched` |
| `vmc_kv1850` | `12/4` | `1934 / 1974.5 / 2026` | `1900.0` | `111.45 / 114.54 / 117.85` | `+4.08 / +6.89` | `+3.69%` | `4416` | `19423.6` | `3996.4 / 4546.8` | `band_matched` |
| `flux_s2_m6_sim035` | `12/4` | `1352 / 2322.8 / 3087` | `1900.0` | `81.05 / 133.58 / 173.96` | `+23.12 / +64.91` | `+20.93%` | `-` | `19567.2` | `2025.3 / 2570.3` | `unmatched_over_budget` |
| `flux_s2_m4_sim025` | `12/4` | `593 / 1020.2 / 1421` | `1900.0` | `39.54 / 62.35 / 82.85` | `-48.11 / -26.20` | `-43.56%` | `-` | `19244.9` | `1905.8 / 2477.1` | `under_budget` |

- Best resource-aligned arm: `candidate_cap1900_sanity`
