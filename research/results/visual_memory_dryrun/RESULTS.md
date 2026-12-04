# Visual Memory Compression Dry-Run Benchmark Report

Historical output. The archived JSON and table predate the grouped sign-flip test and the Full AUABC correction. Full AUABC is inapplicable. Recomputed two-sided p-values are 0.001953125 against Uniform and 0.00006103515625 against Attention.

- Episodes: `30` (grouped across `15` trajectories)
- Primary Budget Ratio: `20%`
- Multi-Budget AUABC Grid: `[0.1, 0.2, 0.3, 0.5]`

## 1. Main Comparison & Ablations (Primary Budget)

| Method | Success Rate ↑ | Evidence Recall ↑ | Token Comp. ↑ | FLOPs Red. ↑ | Est. Speedup ↑ | AUABC ↑ | Pareto |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `FullMemoryBaseline` | 1.000 | 1.000 | 0.0% | 0.0% | 1.00x | 1.000 | - |
| `UniformTemporalPruner` | 0.633 | 0.183 | 80.2% | 96.1% | 2.51x | 0.825 | - |
| `AttentionTopKPruner` | 0.000 | 0.000 | 80.2% | 96.1% | 2.51x | 0.083 | - |
| `SimilarityMergePruner` | 1.000 | 1.000 | 80.2% | 96.1% | 2.51x | 1.000 | - |
| `DeconfoundedMemoryCompressor` | 1.000 | 1.000 | 84.9% | 97.7% | 2.75x | 1.000 | YES |
| `Ablation_wo_QueryRel` | 1.000 | 0.583 | 80.2% | 96.1% | 2.51x | 1.000 | - |
| `Ablation_wo_Redundancy` | 1.000 | 1.000 | 84.7% | 97.7% | 2.74x | 1.000 | - |
| `Ablation_wo_ActionPrior` | 1.000 | 0.983 | 84.9% | 97.7% | 2.75x | 1.000 | YES |
| `Ablation_wo_UncRecall` | 1.000 | 1.000 | 80.2% | 96.1% | 2.51x | 1.000 | - |

## 2. Trajectory-Grouped Paired Significance (vs Baselines)

| Comparison | Mean ΔSR | 95% Bootstrap CI | McNemar p-value |
|---|---:|---|---:|
| `Deconfounded_vs_FullMemoryBaseline` | +0.000 | [+0.000, +0.000] | 1.0000 |
| `Deconfounded_vs_UniformTemporalPruner` | +0.367 | [+0.233, +0.500] | 0.0010 |
| `Deconfounded_vs_AttentionTopKPruner` | +1.000 | [+1.000, +1.000] | 0.0000 |
| `Deconfounded_vs_SimilarityMergePruner` | +0.000 | [+0.000, +0.000] | 1.0000 |
