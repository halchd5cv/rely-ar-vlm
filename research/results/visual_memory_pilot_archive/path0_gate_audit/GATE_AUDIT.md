# Path 0 Gate & Recall Calibration Audit (#20 / #22)

- Dataset: `288` questions across `96` videos (`budget_ratio=0.2`)
- `DeconfoundedMemoryCompressor` (strict): `151/288` (0.524) -> `153/288` (0.531), triggered `96`, `W->R=5`, `R->W=3`, `net=+2`
- `Deconfounded_AppendRecall`: `151/288` -> `154/288`, triggered `96`, `W->R=4`, `R->W=1`, `net=+3`
- `Ablation_Fixed15`: `151/288` (0.524) | `Ablation_wo_UncRecall`: `153/288` (0.531)
- Archived `Ablation_RandomRecall` (triggered `119`): `151/288` -> `153/288`, `W->R=4`, `R->W=2`, `net=+2`
- Matched-K (`K=96`, `20` seeds) random proxy: mean acc `0.5250` ± `0.0039` (range `[0.5174, 0.5312]`), mean net `+0.20`, gate diff `+0.62` pp

## Entropy-Binned Pass-1 Error Rate & Pass-2 Recall Gain (`DeconfoundedMemoryCompressor`)

| Pass-1 Entropy Bin | Questions | Triggered | Pass-1 Acc | Pass-1 Err | Pass-2 Acc | W->R | R->W | Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[0.00, 0.50)` | 118 | 0 | 0.805 | 0.195 | 0.805 | 0 | 0 | +0 |
| `[0.50, 0.78)` | 74 | 0 | 0.432 | 0.568 | 0.432 | 0 | 0 | +0 |
| `[0.78, 0.90)` | 50 | 50 | 0.340 | 0.660 | 0.340 | 2 | 2 | +0 |
| `[0.90, 1.00]` | 46 | 46 | 0.152 | 0.848 | 0.196 | 3 | 1 | +2 |
