# Probe 1: High-Frame Strict-Causal StreamingZeroProbe vs Uniform & FastV

| Budget | Method | Correct / Total | Acc | Mean Post-ViT (ms) | Kept Vis. Tokens | KV (MiB) |
|---:|---|---:|---:|---:|---:|---:|
| 12.5% | `FastV` | 45 / 96 | 0.469 | 220.74 | 950.0 | 64.26 |
| 12.5% | `StreamingZeroProbe` | 43 / 96 | 0.448 | 709.93 | 950.0 | 71.98 |
| 12.5% | `UniformTemporalPruner` | 40 / 96 | 0.417 | 138.48 | 950.0 | 71.98 |
| 25.0% | `FastV` | 50 / 96 | 0.521 | 309.54 | 1900.0 | 110.65 |
| 25.0% | `StreamingZeroProbe` | 45 / 96 | 0.469 | 1092.06 | 1900.0 | 123.93 |
| 25.0% | `UniformTemporalPruner` | 46 / 96 | 0.479 | 238.05 | 1900.0 | 123.93 |

## Paired Comparisons (`StreamingZeroProbe` vs Baselines)

| Budget | Comparison | Mean ΔAcc | 95% Bootstrap CI | Perm. p | McNemar (`n10/n01`, p) |
|---:|---|---:|---|---:|---:|
| 12.5% | `StreamingZeroProbe_vs_UniformTemporalPruner` | +0.031 | [-0.021, +0.083] | 0.4507 | 6 / 3, p=0.5078 |
| 12.5% | `StreamingZeroProbe_vs_FastV` | -0.021 | [-0.104, +0.052] | 0.7977 | 6 / 8, p=0.7905 |
| 25.0% | `StreamingZeroProbe_vs_UniformTemporalPruner` | -0.010 | [-0.073, +0.052] | 1.0000 | 4 / 5, p=1.0000 |
| 25.0% | `StreamingZeroProbe_vs_FastV` | -0.052 | [-0.135, +0.021] | 0.3030 | 4 / 9, p=0.2668 |
