# Evidence Restoration & Matched Spatial/Cache Interventions

- Mode: `cloud` | QIDs: `850-1, 845-3, 856-1, 850-3, 646-2, 621-2, 857-1` | Seeds: `[42, 101, 202, 303, 404]`
- Cases evaluated: `7` | Method specs: `StreamingZeroProbe@0.25, StreamingZeroProbe@0.50, STC@0.25, STC_PrunerOnly@0.25`

## Aggregate Intervention Summary

| Method Spec | Intervention | Correct / N | Flips (+ / -, strict) | Ties | Margin Improved / Worsened | Mean Δ GT Margin |
|---|---|---:|---:|---:|---:|---:|
| `StreamingZeroProbe@0.25` | `baseline` | 3/7 | 0 / 0 (0) | 0 | — | 0.000 |
| `StreamingZeroProbe@0.25` | `restore_additive` | 5/7 | +2 / -0 (+2) | 0 | 5 / 1 | +0.661 |
| `StreamingZeroProbe@0.25` | `restore_equal_budget` | 3/7 | +0 / -0 (+0) | 1 | 5 / 1 | +0.625 |
| `StreamingZeroProbe@0.50` | `baseline` | 3/7 | 0 / 0 (0) | 0 | — | 0.000 |
| `StreamingZeroProbe@0.50` | `restore_additive` | 4/7 | +1 / -0 (+1) | 1 | 3 / 0 | +0.268 |
| `StreamingZeroProbe@0.50` | `restore_equal_budget` | 4/7 | +1 / -0 (+1) | 1 | 4 / 2 | +0.161 |
| `STC@0.25` | `baseline` | 1/7 | 0 / 0 (0) | 0 | — | 0.000 |
| `STC@0.25` | `restore_additive` | 3/7 | +2 / -0 (+2) | 0 | 5 / 0 | +0.429 |
| `STC@0.25` | `restore_equal_budget` | 3/7 | +2 / -0 (+2) | 0 | 5 / 0 | +0.464 |
| `STC@0.25` | `stc_cache_off_fixed_prune` | 1/7 | +0 / -0 (+0) | 0 | 5 / 0 | +0.321 |
| `STC@0.25` | `stc_cache_off_restored_equal_budget` | 3/7 | +2 / -0 (+2) | 0 | 6 / 0 | +0.893 |
| `STC@0.25` | `stc_cache_off_restored_additive` | 4/7 | +3 / -0 (+3) | 0 | 6 / 0 | +1.018 |
| `STC_PrunerOnly@0.25` | `baseline` | 3/7 | 0 / 0 (0) | 0 | — | 0.000 |
| `STC_PrunerOnly@0.25` | `restore_additive` | 4/7 | +1 / -0 (+1) | 0 | 4 / 0 | +0.554 |
| `STC_PrunerOnly@0.25` | `restore_equal_budget` | 3/7 | +0 / -0 (+0) | 0 | 5 / 2 | +0.411 |

## Multi-Seed Matched Control Summary

| Method Spec | Control | Target Ref | Evaluated | Mean Correct | Mean Δ GT Margin | Target − Control Margin (Win/N) |
|---|---|---|---:|---:|---:|---:|
| `StreamingZeroProbe@0.25` | `restore_random_equal_budget` | `restore_equal_budget` | 7 | 2.80/7 | -0.039 | +0.664 (5/7) |
| `StreamingZeroProbe@0.25` | `restore_random_additive` | `restore_additive` | 7 | 2.60/7 | -0.032 | +0.693 (5/7) |
| `StreamingZeroProbe@0.25` | `restore_same_tgrid_nontarget_equal_budget` | `restore_equal_budget` | 6 | 3.00/6 | +0.088 | +0.621 (5/6) |
| `StreamingZeroProbe@0.50` | `restore_random_equal_budget` | `restore_equal_budget` | 7 | 3.40/7 | -0.079 | +0.239 (3/7) |
| `StreamingZeroProbe@0.50` | `restore_random_additive` | `restore_additive` | 7 | 3.20/7 | -0.029 | +0.296 (4/7) |
| `StreamingZeroProbe@0.50` | `restore_same_tgrid_nontarget_equal_budget` | `restore_equal_budget` | 6 | 3.00/6 | -0.017 | +0.121 (3/6) |
| `STC@0.25` | `restore_random_equal_budget` | `restore_equal_budget` | 7 | 1.00/7 | +0.132 | +0.332 (7/7) |
| `STC@0.25` | `restore_random_additive` | `restore_additive` | 7 | 1.20/7 | +0.143 | +0.286 (6/7) |
| `STC@0.25` | `restore_same_tgrid_nontarget_equal_budget` | `restore_equal_budget` | 6 | 2.60/6 | +0.383 | +0.096 (4/6) |
| `STC_PrunerOnly@0.25` | `restore_random_equal_budget` | `restore_equal_budget` | 7 | 3.20/7 | +0.043 | +0.368 (5/7) |
| `STC_PrunerOnly@0.25` | `restore_random_additive` | `restore_additive` | 7 | 3.00/7 | +0.071 | +0.482 (7/7) |
| `STC_PrunerOnly@0.25` | `restore_same_tgrid_nontarget_equal_budget` | `restore_equal_budget` | 6 | 3.00/6 | +0.067 | +0.392 (5/6) |

## Per-Case Breakdown

| QID | Method | Ev Kept / Total | Baseline | Additive | Eq-Budget | Rand-EqB (mean±std) | SameTG-NonTgt (mean±std) | STC Cache-Off (base / eq) |
|---|---|---:|---|---|---|---|---|---|
| `850-1` | `StreamingZeroProbe@0.25` | 10/18 | B✗ (-0.62) | B✗ (-0.62) | B✗ (-0.62) | 0.00 (-0.53±0.09) | 0.00 (-0.57±0.06) | — |
| `850-1` | `StreamingZeroProbe@0.50` | 15/18 | B✗ (-0.25) | B✗ (-0.25) | B✗ (-0.38) | 0.00 (-0.25±0.00) | 0.00 (-0.20±0.06) | — |
| `850-1` | `STC@0.25` | 7/18 | A✓ (+0.12) | A✓ (+0.25) | A✓ (+0.12) | 1.00 (+0.10±0.05) | 1.00 (+0.35±0.09) | A✓ (+0.12) / A✓ (+0.38) |
| `850-1` | `STC_PrunerOnly@0.25` | 10/18 | A✓ (+0.50) | A✓ (+0.50) | A✓ (+0.38) | 1.00 (+0.42±0.06) | 1.00 (+0.42±0.17) | — |
| `845-3` | `StreamingZeroProbe@0.25` | 18/48 | D✗ (-0.88) | D✗ (-0.75) | D✗ (-0.75) | 0.00 (-0.82±0.06) | 0.00 (-0.85±0.05) | — |
| `845-3` | `StreamingZeroProbe@0.50` | 38/48 | D✗ (-0.38) | D✗ (-0.38) | D✗ (-0.25) | 0.00 (-0.25±0.08) | 0.00 (-0.30±0.06) | — |
| `845-3` | `STC@0.25` | 21/48 | D✗ (-0.88) | D✗ (-0.75) | D✗ (-0.62) | 0.00 (-0.65±0.18) | 0.00 (-0.70±0.06) | D✗ (-0.88) / D✗ (-0.75) |
| `845-3` | `STC_PrunerOnly@0.25` | 22/48 | D✗ (-0.38) | D✗ (-0.38) | D✗ (-0.50) | 0.00 (-0.55±0.06) | 0.00 (-0.55±0.06) | — |
| `856-1` | `StreamingZeroProbe@0.25` | 8/32 | A✗ (-0.62) | D✓ (+0.12) | A✗[TIE] (+0.00) | 0.00 (-0.72±0.09) | 0.00 (-0.88±0.08) | — |
| `856-1` | `StreamingZeroProbe@0.50` | 24/32 | B✗[TIE] (+0.00) | B✗[TIE] (+0.00) | B✗[TIE] (+0.00) | 0.20 (+0.03±0.05) | 0.20 (+0.03±0.05) | — |
| `856-1` | `STC@0.25` | 8/32 | B✗ (-1.75) | B✗ (-1.75) | B✗ (-1.62) | 0.00 (-1.65±0.09) | 0.00 (-1.70±0.06) | B✗ (-1.25) / A✗ (-0.62) |
| `856-1` | `STC_PrunerOnly@0.25` | 7/32 | B✗ (-0.75) | A✗ (-0.38) | A✗ (-0.25) | 0.00 (-0.72±0.12) | 0.00 (-0.97±0.09) | — |
| `850-3` | `StreamingZeroProbe@0.25` | 234/780 | D✗ (-0.25) | B✓ (+0.12) | D✗ (-0.12) | 0.20 (-0.20±0.13) | — | — |
| `850-3` | `StreamingZeroProbe@0.50` | 422/780 | D✗ (-0.12) | B✓ (+0.25) | B✓ (+0.38) | 0.20 (-0.12±0.08) | — | — |
| `850-3` | `STC@0.25` | 195/780 | D✗ (-1.00) | D✗ (-0.75) | D✗ (-0.62) | 0.00 (-1.10±0.17) | — | D✗ (-0.25) / D✗ (-0.12) |
| `850-3` | `STC_PrunerOnly@0.25` | 195/780 | D✗ (-0.38) | B✓ (+0.25) | D✗ (-0.25) | 0.20 (-0.17±0.13) | — | — |
| `646-2` | `StreamingZeroProbe@0.25` | 50/84 | C✓ (+1.00) | C✓ (+0.75) | C✓ (+0.88) | 1.00 (+0.90±0.12) | 1.00 (+0.75±0.00) | — |
| `646-2` | `StreamingZeroProbe@0.50` | 74/84 | C✓ (+0.38) | C✓ (+0.38) | C✓ (+0.12) | 1.00 (+0.12±0.00) | 0.80 (+0.12±0.08) | — |
| `646-2` | `STC@0.25` | 30/84 | A✗ (-0.38) | A✗ (-0.38) | A✗ (-0.38) | 0.00 (-0.42±0.13) | 0.00 (-0.25±0.00) | A✗ (-0.25) / A✗ (-0.38) |
| `646-2` | `STC_PrunerOnly@0.25` | 28/84 | A✗ (-0.25) | A✗ (-0.25) | A✗ (-0.12) | 0.00 (-0.30±0.13) | 0.00 (-0.25±0.00) | — |
| `621-2` | `StreamingZeroProbe@0.25` | 56/182 | B✓ (+0.50) | B✓ (+3.25) | B✓ (+3.00) | 0.60 (+0.28±0.51) | 1.00 (+0.97±0.22) | — |
| `621-2` | `StreamingZeroProbe@0.50` | 124/182 | B✓ (+3.50) | B✓ (+4.50) | B✓ (+4.12) | 1.00 (+3.27±0.05) | 1.00 (+3.60±0.05) | — |
| `621-2` | `STC@0.25` | 39/182 | A✗ (-1.12) | B✓ (+0.38) | B✓ (+0.38) | 0.00 (-0.23±0.23) | 0.60 (+0.03±0.35) | A✗ (-0.62) / B✓ (+0.88) |
| `621-2` | `STC_PrunerOnly@0.25` | 42/182 | B✓ (+0.38) | B✓ (+2.00) | B✓ (+1.38) | 1.00 (+0.72±0.46) | 1.00 (+0.70±0.27) | — |
| `857-1` | `StreamingZeroProbe@0.25` | 37/180 | A✓ (+1.12) | A✓ (+2.00) | A✓ (+2.25) | 1.00 (+1.07±0.06) | 1.00 (+1.60±0.09) | — |
| `857-1` | `StreamingZeroProbe@0.50` | 90/180 | A✓ (+1.62) | A✓ (+2.12) | A✓ (+1.88) | 1.00 (+1.40±0.27) | 1.00 (+1.52±0.09) | — |
| `857-1` | `STC@0.25` | 44/180 | B✗ (-0.50) | A✓ (+0.50) | A✓ (+0.50) | 0.00 (-0.62±0.26) | 1.00 (+0.07±0.10) | B✗ (-0.12) / A✓ (+1.38) |
| `857-1` | `STC_PrunerOnly@0.25` | 51/180 | A✓ (+0.50) | A✓ (+1.75) | A✓ (+1.88) | 1.00 (+0.53±0.15) | 1.00 (+1.05±0.06) | — |
