# Resource Calibration Summary (Accuracy-Blind)

> Accuracy/prediction fields excluded; selection uses resource alignment only.
> Reference: `/root/autodl-tmp/rely-ar-vlm/research/results/baselines_2026/spatial2x2_merge_step4/128f_025_merge_only/predictions.jsonl` | `kv_tol_mib=2.00` | `band_pct=5.0%`

| Arm | Q / V | Kept Vis (min / mean / max) | Ref Vis Mean | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Rel KV | Max Layer KV | Peak GPU (MiB) | Fwd / Wall (ms) | Status |
|---|---:|---|---:|---|---|---:|---:|---:|---:|---|
| `vmc_kv750` | `12/4` | `844 / 889.0 / 923` | `920.0` | `51.73 / 55.17 / 61.63` | `-1.70 / +4.54` | `-2.98%` | `2041` | `17156.6` | `1024.8 / 1155.8` | `band_matched` |
| `vmc_kv800` | `12/4` | `894 / 939.0 / 973` | `920.0` | `54.46 / 57.90 / 64.37` | `+1.04 / +7.27` | `+1.82%` | `2152` | `17188.1` | `1008.2 / 1137.4` | `band_matched` |
| `vmc_kv850` | `12/4` | `941 / 988.2 / 1023` | `920.0` | `57.03 / 60.60 / 67.10` | `+3.73 / +10.01` | `+6.56%` | `2263` | `17215.8` | `1065.2 / 1207.6` | `unmatched_over_budget` |
| `vmc_kv900` | `12/4` | `986 / 1037.0 / 1073` | `920.0` | `59.52 / 63.27 / 69.84` | `+6.40 / +12.74` | `+11.26%` | `2375` | `17184.5` | `1063.7 / 1208.3` | `unmatched_over_budget` |
| `flux_s2_m6_sim035` | `12/4` | `782 / 998.0 / 1196` | `920.0` | `48.34 / 61.13 / 73.66` | `+4.27 / +21.66` | `+7.50%` | `-` | `17192.0` | `551.9 / 668.8` | `unmatched_over_budget` |
| `flux_s2_m4_sim030` | `12/4` | `553 / 709.8 / 838` | `920.0` | `35.82 / 45.37 / 50.80` | `-11.49 / +2.08` | `-20.21%` | `-` | `17036.9` | `529.8 / 654.6` | `unmatched_over_budget` |
| `flux_s2_m4_sim025` | `12/4` | `408 / 487.0 / 525` | `920.0` | `28.27 / 33.19 / 39.38` | `-23.68 / -15.37` | `-41.64%` | `-` | `16930.7` | `507.9 / 638.4` | `under_budget` |

- Best resource-aligned arm: `vmc_kv800`
