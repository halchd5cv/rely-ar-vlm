# Resource Calibration Summary (Accuracy-Blind)

> Accuracy/prediction fields excluded; selection uses resource alignment only.
> Reference: `/root/autodl-tmp/rely-ar-vlm/research/results/baselines_2026/spatial2x2_merge_step4/128f_025_merge_only/predictions.jsonl` | `kv_tol_mib=2.00` | `band_pct=5.0%`

| Arm | Q / V | Kept Vis (min / mean / max) | Ref Vis Mean | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Over-tol Q / V | Rel KV | Final Max-Layer KV | Peak GPU (MiB) | Fwd / Wall (ms) | Status |
|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `vmc_128f025_kv800` | `96/32` | `863 / 930.9 / 984` | `950.0` | `52.66 / 57.04 / 64.37` | `-1.05 / +7.27` | `6 / 2` | `-1.80%` | `2152` | `18023.6` | `993.2 / 1118.6` | `band_matched` |

- Best resource-aligned arm: `vmc_128f025_kv800`
