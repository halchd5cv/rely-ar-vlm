# Probe 1: High-Frame Strict-Causal StreamingZeroProbe vs Uniform & FastV

| Budget | Method | Correct / Total | Acc | Mean Post-ViT (ms) | Kept Vis. Tokens | KV (MiB) |
|---:|---|---:|---:|---:|---:|---:|
| 12.5% | `FastV` | 45 / 96 | 0.469 | 221.31 | 950.0 | 64.26 |
| 12.5% | `StreamingZeroProbe` | 43 / 96 | 0.448 | 242.01 | 950.0 | 71.98 |
| 12.5% | `UniformTemporalPruner` | 40 / 96 | 0.417 | 138.25 | 950.0 | 71.98 |
| 25.0% | `FastV` | 50 / 96 | 0.521 | 308.35 | 1900.0 | 110.65 |
| 25.0% | `StreamingZeroProbe` | 51 / 96 | 0.531 | 358.50 | 1900.0 | 123.93 |
| 25.0% | `UniformTemporalPruner` | 46 / 96 | 0.479 | 237.34 | 1900.0 | 123.93 |

## Paired Comparisons (`StreamingZeroProbe` vs Baselines)

| Budget | Comparison | Mean ΔAcc | 95% Bootstrap CI | Perm. p | McNemar (`n10/n01`, p) |
|---:|---|---:|---|---:|---:|
| 12.5% | `StreamingZeroProbe_vs_UniformTemporalPruner` | +0.031 | [-0.031, +0.094] | 0.5511 | 9 / 6, p=0.6072 |
| 12.5% | `StreamingZeroProbe_vs_FastV` | -0.021 | [-0.094, +0.052] | 0.7849 | 7 / 9, p=0.8036 |
| 25.0% | `StreamingZeroProbe_vs_UniformTemporalPruner` | +0.052 | [-0.031, +0.135] | 0.3336 | 11 / 6, p=0.3323 |
| 25.0% | `StreamingZeroProbe_vs_FastV` | +0.010 | [-0.052, +0.083] | 1.0000 | 6 / 5, p=1.0000 |
