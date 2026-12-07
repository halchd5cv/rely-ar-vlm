# Evidence Restoration & Fixed-Prune Cache Intervention

- Mode: `cloud` | QIDs: `850-1, 845-3, 856-1, 850-3, 646-2, 621-2, 857-1`
- Cases evaluated: `7` | Method specs: `StreamingZeroProbe@0.25, StreamingZeroProbe@0.50, STC@0.25, STC_PrunerOnly@0.25`

## Aggregate Intervention Summary

| Method Spec | Intervention | Correct / N | Flips (+ / -) | Margin Improved / Worsened | Mean Δ GT Margin |
|---|---|---:|---:|---:|---:|
| `StreamingZeroProbe@0.25` | `baseline` | 3/7 | 0 / 0 | — | 0.000 |
| `StreamingZeroProbe@0.25` | `restore_additive` | 4/7 | +1 / -0 | 5 / 2 | +0.732 |
| `StreamingZeroProbe@0.25` | `restore_equal_budget` | 3/7 | +0 / -0 | 4 / 1 | +0.839 |
| `StreamingZeroProbe@0.25` | `restore_random_control` | 3/7 | +0 / -0 | 3 / 3 | +0.036 |
| `StreamingZeroProbe@0.50` | `baseline` | 5/7 | 0 / 0 | — | 0.000 |
| `StreamingZeroProbe@0.50` | `restore_additive` | 5/7 | +1 / -1 | 5 / 1 | +0.321 |
| `StreamingZeroProbe@0.50` | `restore_equal_budget` | 5/7 | +0 / -0 | 5 / 0 | +0.339 |
| `StreamingZeroProbe@0.50` | `restore_random_control` | 5/7 | +0 / -0 | 3 / 0 | +0.107 |
| `STC@0.25` | `baseline` | 1/7 | 0 / 0 | — | 0.000 |
| `STC@0.25` | `restore_additive` | 3/7 | +2 / -0 | 7 / 0 | +1.000 |
| `STC@0.25` | `restore_equal_budget` | 3/7 | +2 / -0 | 6 / 0 | +0.982 |
| `STC@0.25` | `restore_random_control` | 2/7 | +1 / -0 | 5 / 0 | +0.571 |
| `STC@0.25` | `stc_cache_off_fixed_prune` | 1/7 | +0 / -0 | 6 / 1 | +0.339 |
| `STC_PrunerOnly@0.25` | `baseline` | 2/7 | 0 / 0 | — | 0.000 |
| `STC_PrunerOnly@0.25` | `restore_additive` | 4/7 | +2 / -0 | 7 / 0 | +0.911 |
| `STC_PrunerOnly@0.25` | `restore_equal_budget` | 3/7 | +1 / -0 | 6 / 0 | +1.036 |
| `STC_PrunerOnly@0.25` | `restore_random_control` | 3/7 | +1 / -0 | 2 / 1 | +0.214 |

## Per-Case Breakdown

| QID | Method | Ev Kept / Total | Baseline | Additive | Equal-Budget | Random-Ctrl | STC Cache-Off |
|---|---|---:|---|---|---|---|---|
| `850-1` | `StreamingZeroProbe@0.25` | 42/120 | B✗ (-0.62) | B✗ (-0.38) | B✗ (-0.25) | B✗ (-0.25) | — |
| `850-1` | `StreamingZeroProbe@0.50` | 66/120 | A✓ (+0.00) | A✓ (+0.12) | A✓ (+0.38) | A✓ (+0.00) | — |
| `850-1` | `STC@0.25` | 30/120 | A✓ (+0.00) | A✓ (+0.50) | A✓ (+0.38) | A✓ (+0.00) | A✓ (+0.25) |
| `850-1` | `STC_PrunerOnly@0.25` | 30/120 | A✓ (+0.38) | A✓ (+0.62) | A✓ (+0.62) | A✓ (+0.38) | — |
| `845-3` | `StreamingZeroProbe@0.25` | 42/180 | D✗ (-0.62) | D✗ (-0.75) | D✗ (-0.62) | D✗ (-0.50) | — |
| `845-3` | `StreamingZeroProbe@0.50` | 98/180 | D✗ (-0.50) | D✗ (-0.38) | D✗ (-0.25) | D✗ (-0.38) | — |
| `845-3` | `STC@0.25` | 45/180 | D✗ (-0.75) | D✗ (-0.62) | D✗ (-0.62) | D✗ (-0.25) | D✗ (-0.88) |
| `845-3` | `STC_PrunerOnly@0.25` | 45/180 | D✗ (-0.62) | D✗ (-0.50) | D✗ (-0.50) | D✗ (-0.62) | — |
| `856-1` | `StreamingZeroProbe@0.25` | 23/120 | A✗ (-0.75) | A✗ (-0.12) | A✗ (-0.25) | A✗ (-0.75) | — |
| `856-1` | `StreamingZeroProbe@0.50` | 64/120 | D✓ (+0.12) | B✗ (+0.00) | D✓ (+0.12) | D✓ (+0.12) | — |
| `856-1` | `STC@0.25` | 30/120 | B✗ (-1.75) | B✗ (-1.62) | B✗ (-1.75) | B✗ (-1.50) | B✗ (-1.12) |
| `856-1` | `STC_PrunerOnly@0.25` | 30/120 | A✗ (-0.62) | B✗ (-0.12) | B✗ (-0.12) | A✗ (-0.50) | — |
| `850-3` | `StreamingZeroProbe@0.25` | 234/780 | D✗ (-0.38) | B✓ (+0.00) | D✗ (-0.38) | D✗ (-0.50) | — |
| `850-3` | `StreamingZeroProbe@0.50` | 426/780 | D✗ (-0.25) | B✓ (+0.00) | D✗ (-0.25) | D✗ (-0.12) | — |
| `850-3` | `STC@0.25` | 195/780 | D✗ (-1.12) | D✗ (-0.62) | D✗ (-0.75) | D✗ (-0.88) | D✗ (-0.38) |
| `850-3` | `STC_PrunerOnly@0.25` | 195/780 | D✗ (-0.38) | B✓ (+0.12) | D✗ (-0.38) | C✗ (-0.38) | — |
| `646-2` | `StreamingZeroProbe@0.25` | 61/120 | C✓ (+0.88) | C✓ (+0.62) | C✓ (+0.50) | C✓ (+0.50) | — |
| `646-2` | `StreamingZeroProbe@0.50` | 91/120 | C✓ (+0.50) | C✓ (+0.50) | C✓ (+0.62) | C✓ (+0.50) | — |
| `646-2` | `STC@0.25` | 30/120 | A✗ (-0.38) | A✗ (-0.25) | A✗ (-0.12) | A✗ (-0.25) | A✗ (-0.25) |
| `646-2` | `STC_PrunerOnly@0.25` | 30/120 | A✗ (-0.25) | A✗ (-0.12) | A✗ (-0.12) | A✗ (-0.25) | — |
| `621-2` | `StreamingZeroProbe@0.25` | 122/480 | B✓ (+0.75) | B✓ (+3.62) | B✓ (+4.38) | B✓ (+1.50) | — |
| `621-2` | `StreamingZeroProbe@0.50` | 261/480 | B✓ (+3.50) | B✓ (+4.25) | B✓ (+4.25) | B✓ (+3.50) | — |
| `621-2` | `STC@0.25` | 120/480 | A✗ (-1.12) | B✓ (+2.25) | B✓ (+2.25) | B✓ (+1.75) | A✗ (-0.62) |
| `621-2` | `STC_PrunerOnly@0.25` | 120/480 | A✗ (-0.38) | B✓ (+2.50) | B✓ (+3.00) | B✓ (+1.25) | — |
| `857-1` | `StreamingZeroProbe@0.25` | 94/540 | A✓ (+1.12) | A✓ (+2.50) | A✓ (+2.88) | A✓ (+0.62) | — |
| `857-1` | `StreamingZeroProbe@0.50` | 211/540 | A✓ (+1.75) | A✓ (+2.88) | A✓ (+2.62) | A✓ (+2.25) | — |
| `857-1` | `STC@0.25` | 135/540 | B✗ (-0.50) | A✓ (+1.75) | A✓ (+1.88) | B✗ (-0.50) | B✗ (-0.25) |
| `857-1` | `STC_PrunerOnly@0.25` | 135/540 | A✓ (+0.38) | A✓ (+2.38) | A✓ (+3.25) | A✓ (+0.12) | — |
