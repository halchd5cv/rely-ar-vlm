# Resource Calibration Summary (Accuracy-Blind)

> Accuracy/prediction fields excluded; selection uses resource alignment only.
> Reference: `/root/autodl-tmp/rely-ar-vlm/research/results/baselines_2026/spatial2x2_merge_step4/128f_025_merge_only/predictions.jsonl` | `kv_tol_mib=2.00` | `band_pct=5.0%`

| Arm | Q / V | Kept Vis (min / mean / max) | Ref Vis Mean | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Over-tol Q / V | Rel KV | Final Max-Layer KV | Peak GPU (MiB) | Fwd / Wall (ms) | Status |
|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `flux_s2_m4_sim025_run29` | `12/4` | `408 / 487.0 / 525` | `920.0` | `28.27 / 33.19 / 39.38` | `-23.68 / -15.37` | `0 / 0` | `-41.64%` | `-` | `16930.7` | `507.9 / 638.4` | `under_budget` |
| `flux_s2_m4_sim030_run29` | `12/4` | `553 / 709.8 / 838` | `920.0` | `35.82 / 45.37 / 50.80` | `-11.49 / +2.08` | `1 / 1` | `-20.21%` | `-` | `17036.9` | `529.8 / 654.6` | `unmatched_over_budget` |
| `flux_s2_m4_sim033` | `12/4` | `670 / 826.9 / 961` | `920.0` | `43.26 / 51.78 / 58.62` | `-5.09 / +8.80` | `3 / 1` | `-8.95%` | `-` | `17096.0` | `538.7 / 666.3` | `unmatched_over_budget` |
| `flux_s2_m4_sim036` | `12/4` | `775 / 959.0 / 1100` | `920.0` | `47.96 / 59.00 / 68.25` | `+2.13 / +16.41` | `4 / 2` | `+3.75%` | `-` | `17179.7` | `552.8 / 681.7` | `band_matched` |
| `flux_s2_m4_sim040` | `12/4` | `891 / 1093.7 / 1281` | `920.0` | `54.30 / 66.36 / 78.31` | `+9.50 / +26.30` | `9 / 3` | `+16.70%` | `-` | `17251.2` | `562.5 / 688.0` | `unmatched_over_budget` |

- Best resource-aligned arm: `flux_s2_m4_sim036`
