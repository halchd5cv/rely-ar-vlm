# Probe 1: High-Frame Strict-Causal StreamingZeroProbe vs Uniform & FastV

| Budget | Method | Correct / Total | Acc | Mean Post-ViT (ms) | Kept Vis. Tokens | KV (MiB) |
|---:|---|---:|---:|---:|---:|---:|
| 12.5% | `UniformTemporalPruner` | 40 / 96 | 0.417 | 138.78 | 950.0 | 71.98 |
| 12.5% | `StreamingZeroProbe` | 44 / 96 | 0.458 | 232.85 | 950.0 | 71.98 |
| 12.5% | `FastV` | 45 / 96 | 0.469 | 220.82 | 950.0 | 64.26 |
| 12.5% | `Streaming_Decay098` | 43 / 96 | 0.448 | 232.66 | 950.0 | 71.98 |
| 12.5% | `Streaming_wo_Anchor` | 45 / 96 | 0.469 | 219.45 | 950.0 | 71.98 |
| 12.5% | `Streaming_wo_IntraDedup` | 44 / 96 | 0.458 | 209.77 | 950.0 | 71.98 |
| 12.5% | `Streaming_wo_NeutralF0` | 43 / 96 | 0.448 | 231.27 | 950.0 | 71.98 |
| 12.5% | `FullMemoryBaseline` | 49 / 96 | 0.510 | 867.90 | 7600.0 | 435.65 |
| 25.0% | `UniformTemporalPruner` | 46 / 96 | 0.479 | 237.79 | 1900.0 | 123.93 |
| 25.0% | `StreamingZeroProbe` | 50 / 96 | 0.521 | 325.87 | 1900.0 | 123.93 |
| 25.0% | `FastV` | 50 / 96 | 0.521 | 309.16 | 1900.0 | 110.65 |
| 25.0% | `Streaming_Decay098` | 51 / 96 | 0.531 | 327.06 | 1900.0 | 123.93 |
| 25.0% | `Streaming_wo_Anchor` | 49 / 96 | 0.510 | 315.62 | 1900.0 | 123.93 |
| 25.0% | `Streaming_wo_IntraDedup` | 45 / 96 | 0.469 | 304.55 | 1900.0 | 123.93 |
| 25.0% | `Streaming_wo_NeutralF0` | 48 / 96 | 0.500 | 325.62 | 1900.0 | 123.93 |
| 25.0% | `FullMemoryBaseline` | 49 / 96 | 0.510 | 867.90 | 7600.0 | 435.65 |

## Paired Comparisons (`StreamingZeroProbe` vs Baselines)

| Budget | Comparison | Mean ΔAcc | 95% Bootstrap CI | Perm. p | McNemar (`n10/n01`, p) |
|---:|---|---:|---|---:|---:|
| 12.5% | `StreamingZeroProbe_vs_UniformTemporalPruner` | +0.042 | [-0.010, +0.104] | 0.2863 | 6 / 2, p=0.2891 |
| 12.5% | `StreamingZeroProbe_vs_FastV` | -0.010 | [-0.094, +0.073] | 1.0000 | 8 / 9, p=1.0000 |
| 12.5% | `StreamingZeroProbe_vs_Streaming_Decay098` | +0.010 | [-0.052, +0.073] | 1.0000 | 7 / 6, p=1.0000 |
| 12.5% | `StreamingZeroProbe_vs_Streaming_wo_Anchor` | -0.010 | [-0.062, +0.031] | 1.0000 | 2 / 3, p=1.0000 |
| 12.5% | `StreamingZeroProbe_vs_Streaming_wo_IntraDedup` | +0.000 | [-0.062, +0.062] | 1.0000 | 6 / 6, p=1.0000 |
| 12.5% | `StreamingZeroProbe_vs_Streaming_wo_NeutralF0` | +0.010 | [-0.021, +0.042] | 1.0000 | 2 / 1, p=1.0000 |
| 12.5% | `StreamingZeroProbe_vs_FullMemoryBaseline` | -0.052 | [-0.135, +0.031] | 0.3607 | 5 / 10, p=0.3018 |
| 25.0% | `StreamingZeroProbe_vs_UniformTemporalPruner` | +0.042 | [-0.021, +0.104] | 0.3429 | 8 / 4, p=0.3877 |
| 25.0% | `StreamingZeroProbe_vs_FastV` | +0.000 | [-0.062, +0.052] | 1.0000 | 5 / 5, p=1.0000 |
| 25.0% | `StreamingZeroProbe_vs_Streaming_Decay098` | -0.010 | [-0.083, +0.062] | 1.0000 | 7 / 8, p=1.0000 |
| 25.0% | `StreamingZeroProbe_vs_Streaming_wo_Anchor` | +0.010 | [+0.000, +0.031] | 1.0000 | 1 / 0, p=1.0000 |
| 25.0% | `StreamingZeroProbe_vs_Streaming_wo_IntraDedup` | +0.052 | [-0.010, +0.115] | 0.1792 | 7 / 2, p=0.1797 |
| 25.0% | `StreamingZeroProbe_vs_Streaming_wo_NeutralF0` | +0.021 | [+0.000, +0.052] | 0.5136 | 2 / 0, p=0.5000 |
| 25.0% | `StreamingZeroProbe_vs_FullMemoryBaseline` | +0.010 | [-0.073, +0.094] | 1.0000 | 8 / 7, p=1.0000 |
