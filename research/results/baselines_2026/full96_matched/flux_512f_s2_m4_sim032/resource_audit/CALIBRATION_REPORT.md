# Resource Calibration Summary (Accuracy-Blind)

> Accuracy/prediction fields excluded; selection uses resource alignment only.
> Reference: `/root/autodl-tmp/rely-ar-vlm/research/results/baselines_2026/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl` | `kv_tol_mib=2.00` | `band_pct=5.0%`

| Arm | Q / V | Kept Vis (min / mean / max) | Ref Vis Mean | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Over-tol Q / V | Rel KV | Final Max-Layer KV | Peak GPU (MiB) | Fwd / Wall (ms) | Status |
|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `flux_512f_s2_m4_sim032` | `96/32` | `965 / 2421.4 / 4303` | `1900.0` | `58.73 / 138.55 / 241.77` | `+28.51 / +131.41` | `71 / 24` | `+25.91%` | `-` | `19700.2` | `2003.0 / 2543.4` | `unmatched_over_budget` |

- Best resource-aligned arm: `flux_512f_s2_m4_sim032`
