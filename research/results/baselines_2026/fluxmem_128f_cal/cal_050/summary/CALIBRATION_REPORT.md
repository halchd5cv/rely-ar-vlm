# Resource Calibration Summary (Accuracy-Blind)

> Accuracy/prediction fields excluded; selection uses resource alignment only.
> Reference: `/root/autodl-tmp/rely-ar-vlm/research/results/baselines_2026/stage1_diagnostics_128f/spatial2x2_merge_only_050/predictions.jsonl` | `kv_tol_mib=2.00` | `band_pct=5.0%`

| Arm | Q / V | Kept Vis (min / mean / max) | Ref Vis Mean | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Over-tol Q / V | Rel KV | Final Max-Layer KV | Peak GPU (MiB) | Fwd / Wall (ms) | Status |
|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `flux_s4_m8_sim035` | `12/4` | `928 / 1309.4 / 1513` | `1840.0` | `57.86 / 78.16 / 91.00` | `-29.02 / -4.76` | `0 / 0` | `-27.07%` | `-` | `17359.3` | `583.0 / 712.8` | `under_budget` |
| `flux_s4_m8_sim040` | `12/4` | `1089 / 1576.9 / 1773` | `1840.0` | `65.52 / 92.79 / 106.64` | `-14.39 / +9.46` | `3 / 1` | `-13.42%` | `-` | `17494.7` | `603.6 / 726.0` | `unmatched_over_budget` |
| `flux_s4_m8_sim045` | `12/4` | `1257 / 1753.3 / 2062` | `1840.0` | `74.70 / 102.44 / 121.30` | `-4.74 / +16.41` | `4 / 2` | `-4.42%` | `-` | `17589.8` | `641.1 / 781.8` | `band_matched` |

- Best resource-aligned arm: `flux_s4_m8_sim045`
