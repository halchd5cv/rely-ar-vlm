# Video-MME Cloud GPU Evaluation Report

- Model: `/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct` (`bfloat16`), `probe_layer=2`, `in_flight_prune=True`
- Questions: `60` across `20` independent videos (`manifest_sha256=89d945f744de`)
- Primary Budget Ratio: `20%` (AUABC grid: `[0.2]`)

The stage sum includes frame-file I/O and processor, visual encoding and Post-ViT timing. Request wall time and cache-hit latency were not measured. AUABC is undefined for this single budget.

## 1. Main Comparison (3D Pareto: Accuracy × Vis. Del. × Post-ViT Speedup)

| Method | Acc ↑ | Vis. Del. ↑ | Sequence length reduction ↑ | KV (MiB) ↓ | Dec. (ms) ↓ | Post-ViT (ms) ↓ | Post-ViT Spd ↑ | Timed stage sum (ms) ↓ | Stage sum speedup ↑ | Stage peak allocated (MiB) ↓ | Recall % | AUABC ↑ | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `FullMemoryBaseline` | 0.533 | 0.0% | 0.0% | 220.75 | 427.99 | 428.15 | 1.00x | 894.55 | 1.00x | 16788.6 | 0.0% | - | - |
| `UniformTemporalPruner` | 0.533 | 80.0% | 75.5% | 54.15 | 103.11 | 103.44 | 4.14x | 569.84 | 1.57x | 16725.0 | 0.0% | - | YES |
| `DeconfoundedMemoryCompressor` | 0.533 | 83.2% | 78.5% | 42.28 | 108.51 | 165.85 | 2.58x | 632.26 | 1.41x | 16725.0 | 35.0% | - | - |
| `Deconfounded_AppendRecall` | 0.567 | 83.2% | 78.5% | 42.28 | 86.50 | 143.75 | 2.98x | 610.16 | 1.47x | 16725.0 | 35.0% | - | YES |
| `Deconfounded_ZeroProbe_SinglePass` | 0.550 | 80.0% | 75.5% | 54.15 | 102.63 | 112.02 | 3.82x | 578.43 | 1.55x | 16725.0 | 0.0% | - | YES |

## 2. Video-Grouped Paired Significance (vs Baselines)

| Comparison | Mean ΔAcc | 95% Bootstrap CI | Perm. p-value | McNemar p-value |
|---|---:|---|---:|---:|
| `Deconfounded_vs_FullMemoryBaseline` | +0.000 | [-0.067, +0.067] | 1.0000 | 1.0000 |
| `Deconfounded_vs_UniformTemporalPruner` | +0.000 | [-0.067, +0.067] | 1.0000 | 1.0000 |
| `Deconfounded_vs_Deconfounded_AppendRecall` | -0.033 | [-0.083, +0.000] | 0.5036 | 0.5000 |
| `Deconfounded_vs_Deconfounded_ZeroProbe_SinglePass` | -0.017 | [-0.100, +0.067] | 1.0000 | 1.0000 |

## 3. Accuracy by Video Duration (Primary Budget)

| Method | long (n=12) | medium (n=27) | short (n=21) |
|---|---:|---:|---:|
| `FullMemoryBaseline` | 0.583 | 0.444 | 0.619 |
| `UniformTemporalPruner` | 0.583 | 0.519 | 0.524 |
| `DeconfoundedMemoryCompressor` | 0.583 | 0.519 | 0.524 |
| `Deconfounded_AppendRecall` | 0.583 | 0.519 | 0.619 |
| `Deconfounded_ZeroProbe_SinglePass` | 0.583 | 0.444 | 0.667 |
