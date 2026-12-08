# Resource Calibration Summary (Accuracy-Blind)

> Accuracy/prediction fields excluded; selection uses resource alignment only.
> Reference: `/root/autodl-tmp/rely-ar-vlm/research/results/baselines_2026/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl` | `kv_tol_mib=2.00` | `band_pct=5.0%`

| Arm | Q / V | Kept Vis (min / mean / max) | Ref Vis Mean | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Rel KV | Max Layer KV | Peak GPU (MiB) | Fwd / Wall (ms) | Status |
|---|---:|---|---:|---|---|---:|---:|---:|---:|---|
| `flux_s2_m6_sim035_run28` | `12/4` | `1352 / 2322.8 / 3087` | `1900.0` | `81.05 / 133.58 / 173.96` | `+23.12 / +64.91` | `+20.93%` | `-` | `19567.2` | `2025.3 / 2570.3` | `unmatched_over_budget` |
| `flux_s2_m4_sim025_run28` | `12/4` | `593 / 1020.2 / 1421` | `1900.0` | `39.54 / 62.35 / 82.85` | `-48.11 / -26.20` | `-43.56%` | `-` | `19244.9` | `1905.8 / 2477.1` | `under_budget` |
| `flux_s2_m4_sim030` | `12/4` | `846 / 1619.2 / 2166` | `1900.0` | `52.23 / 95.11 / 123.32` | `-15.35 / +14.55` | `-13.90%` | `-` | `19406.4` | `2001.8 / 2578.8` | `unmatched_over_budget` |
| `flux_s2_m4_sim032` | `12/4` | `980 / 1897.5 / 2404` | `1900.0` | `59.55 / 110.32 / 136.34` | `-0.14 / +27.56` | `-0.12%` | `-` | `19476.2` | `2007.2 / 2569.7` | `band_matched` |
| `flux_s2_m6_sim030` | `12/4` | `919 / 1686.9 / 2197` | `1900.0` | `56.22 / 98.81 / 125.29` | `-11.65 / +16.24` | `-10.55%` | `-` | `19414.5` | `1979.7 / 2543.0` | `unmatched_over_budget` |
| `flux_s2_m6_sim032` | `12/4` | `1035 / 2011.9 / 2686` | `1900.0` | `62.56 / 116.58 / 152.03` | `+6.12 / +42.98` | `+5.54%` | `-` | `19503.1` | `1996.1 / 2535.8` | `unmatched_over_budget` |

- Best resource-aligned arm: `flux_s2_m4_sim032`
