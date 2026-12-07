# Evidence Restoration & Matched Spatial/Cache Interventions

- Mode: `cloud` | QIDs: `850-1` | Seeds: `[42, 101, 202, 303, 404]`
- Cases evaluated: `1` | Method specs: `StreamingZeroProbe@0.25, StreamingZeroProbe@0.50, STC@0.25, STC_PrunerOnly@0.25`

## Aggregate Intervention Summary

| Method Spec | Intervention | Correct / N | Flips (+ / -, strict) | Ties | Margin Improved / Worsened | Mean Δ GT Margin |
|---|---|---:|---:|---:|---:|---:|
| `StreamingZeroProbe@0.25` | `baseline` | 0/1 | 0 / 0 (0) | 0 | — | 0.000 |
| `StreamingZeroProbe@0.25` | `restore_additive` | 0/1 | +0 / -0 (+0) | 0 | 0 / 0 | +0.000 |
| `StreamingZeroProbe@0.25` | `restore_equal_budget` | 0/1 | +0 / -0 (+0) | 0 | 0 / 0 | +0.000 |
| `StreamingZeroProbe@0.50` | `baseline` | 1/1 | 0 / 0 (0) | 0 | — | 0.000 |
| `StreamingZeroProbe@0.50` | `restore_additive` | 1/1 | +0 / -0 (+0) | 1 | 0 / 0 | +0.000 |
| `StreamingZeroProbe@0.50` | `restore_equal_budget` | 0/1 | +0 / -1 (+0) | 0 | 0 / 1 | -0.125 |
| `STC@0.25` | `baseline` | 1/1 | 0 / 0 (0) | 0 | — | 0.000 |
| `STC@0.25` | `restore_additive` | 1/1 | +0 / -0 (+0) | 0 | 1 / 0 | +0.125 |
| `STC@0.25` | `restore_equal_budget` | 1/1 | +0 / -0 (+0) | 0 | 1 / 0 | +0.250 |
| `STC@0.25` | `stc_cache_off_fixed_prune` | 1/1 | +0 / -0 (+0) | 0 | 1 / 0 | +0.250 |
| `STC@0.25` | `stc_cache_off_restored_equal_budget` | 1/1 | +0 / -0 (+0) | 0 | 1 / 0 | +0.375 |
| `STC@0.25` | `stc_cache_off_restored_additive` | 1/1 | +0 / -0 (+0) | 0 | 1 / 0 | +0.375 |
| `STC_PrunerOnly@0.25` | `baseline` | 1/1 | 0 / 0 (0) | 0 | — | 0.000 |
| `STC_PrunerOnly@0.25` | `restore_additive` | 1/1 | +0 / -0 (+0) | 0 | 1 / 0 | +0.125 |
| `STC_PrunerOnly@0.25` | `restore_equal_budget` | 1/1 | +0 / -0 (+0) | 0 | 1 / 0 | +0.125 |

## Multi-Seed Matched Control Summary

| Method Spec | Control | Target Ref | Valid / Infeasible | Skipped Mismatch | Mean Correct | Mean Δ GT Margin | Target − Control (WinMean / WinAll) |
|---|---|---|---:|---:|---:|---:|---|
| `StreamingZeroProbe@0.25` | `restore_random_additive` | `restore_additive` | 1 / 0 | 0 | 0.00/1 | +0.025 | -0.025 (0/1 | all:0/1) |
| `StreamingZeroProbe@0.25` | `restore_random_equal_budget` | `restore_equal_budget` | 1 / 0 | 0 | 0.00/1 | -0.025 | +0.025 (1/1 | all:0/1) |
| `StreamingZeroProbe@0.25` | `restore_same_tgrid_nontarget_equal_budget` | `restore_equal_budget` | 1 / 0 | 0 | 0.00/1 | +0.025 | -0.025 (0/1 | all:0/1) |
| `StreamingZeroProbe@0.50` | `restore_random_additive` | `restore_additive` | 1 / 0 | 0 | 0.60/1 | -0.050 | +0.050 (1/1 | all:0/1) |
| `StreamingZeroProbe@0.50` | `restore_random_equal_budget` | `restore_equal_budget` | 1 / 0 | 0 | 0.20/1 | -0.100 | -0.025 (0/1 | all:0/1) |
| `StreamingZeroProbe@0.50` | `restore_same_tgrid_nontarget_equal_budget` | `restore_equal_budget` | 1 / 0 | 0 | 0.40/1 | -0.050 | -0.075 (0/1 | all:0/1) |
| `STC@0.25` | `restore_random_additive` | `restore_additive` | 1 / 0 | 0 | 1.00/1 | +0.100 | +0.025 (1/1 | all:0/1) |
| `STC@0.25` | `restore_random_equal_budget` | `restore_equal_budget` | 1 / 0 | 0 | 1.00/1 | +0.100 | +0.150 (1/1 | all:1/1) |
| `STC@0.25` | `restore_same_tgrid_nontarget_equal_budget` | `restore_equal_budget` | 1 / 0 | 0 | 1.00/1 | +0.350 | -0.100 (0/1 | all:0/1) |
| `STC_PrunerOnly@0.25` | `restore_random_additive` | `restore_additive` | 1 / 0 | 0 | 1.00/1 | +0.050 | +0.075 (1/1 | all:0/1) |
| `STC_PrunerOnly@0.25` | `restore_random_equal_budget` | `restore_equal_budget` | 1 / 0 | 0 | 1.00/1 | -0.050 | +0.175 (1/1 | all:1/1) |
| `STC_PrunerOnly@0.25` | `restore_same_tgrid_nontarget_equal_budget` | `restore_equal_budget` | 1 / 0 | 0 | 1.00/1 | +0.200 | -0.075 (0/1 | all:0/1) |

## Per-Case Breakdown

| QID | Method | Ev Kept / Total | Baseline | Additive | Eq-Budget | Rand-EqB (mean±std) | SameTG-NonTgt (mean±std) | STC Cache-Off (base / eq) |
|---|---|---:|---|---|---|---|---|---|
| `850-1` | `StreamingZeroProbe@0.25` | 10/18 | B✗ (-0.62) | B✗ (-0.62) | B✗ (-0.62) | 0.00 (-0.65±0.05) | 0.00 (-0.60±0.05) | — |
| `850-1` | `StreamingZeroProbe@0.50` | 15/18 | A✓[TIE] (+0.00) | A✓[TIE] (+0.00) | B✗ (-0.12) | 0.20 (-0.10±0.05) | 0.40 (-0.05±0.10) | — |
| `850-1` | `STC@0.25` | 7/18 | A✓[TIE] (+0.00) | A✓ (+0.12) | A✓ (+0.25) | 1.00 (+0.10±0.05) | 1.00 (+0.35±0.05) | A✓ (+0.25) / A✓ (+0.38) |
| `850-1` | `STC_PrunerOnly@0.25` | 8/18 | A✓ (+0.38) | A✓ (+0.50) | A✓ (+0.50) | 1.00 (+0.33±0.06) | 1.00 (+0.57±0.10) | — |
