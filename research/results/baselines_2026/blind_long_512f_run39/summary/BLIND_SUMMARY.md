# Run 39 Independent Long-Video Blind Confirmation Summary (512f)

- Independent Blind Set: `60 videos / 180 questions` (overlap with `116` excluded historical videos: `0`)
- Manifest SHA-256: `3524de4f52479c35d334b845e07a4c526120dd61a1721a10f4c693be06b22f43`

## 1. Accuracy, Resource Re-grading & Runtime

| Method | Correct / Q (Acc) | Mean Kept Vis | Mean KV (MiB) | ΔKV vs Cand | Resource Tier | Forward (ms) | Wall (ms) | Peak GPU (MiB) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `Candidate` | `96 / 180 (53.3%)` | `1900.0` | `110.43` | `+0.00%` | `reference` | `2235.8` | `2914.4` | `19413.0` |
| `STC` | `98 / 180 (54.4%)` | `1900.0` | `110.43` | `+0.00%` | `strict_matched` | `1325.6` | `2009.4` | `19415.1` |
| `VideoMemComp` | `102 / 180 (56.7%)` | `1871.3` | `108.86` | `-1.42%` | `strict_matched` | `5890.5` | `6575.7` | `19423.8` |
| `FluxMem` | `97 / 180 (53.9%)` | `2223.1` | `128.10` | `+16.00%` | `unmatched_over_budget` | `2851.6` | `3540.0` | `19875.4` |

## 2. Pre-registered Primary Family (Holm-Bonferroni Adjusted)

| Comparison (`StreamingZeroProbe_spatial2x2_merge_only` @ 0.125) | Mean ΔAcc | 95% Bootstrap CI | Perm. p | Holm p | McNemar (`n10/n01`, p) |
|---|---:|---|---:|---:|---:|
| vs `STC` | -0.011 | [-0.072, +0.050] | 0.8608 | 1.0000 | 16 / 18, p=0.8642 |
| vs `VideoMemComp` | -0.033 | [-0.106, +0.033] | 0.4453 | 1.0000 | 18 / 24, p=0.4408 |
| vs `FluxMem` | -0.006 | [-0.067, +0.056] | 1.0000 | 1.0000 | 14 / 15, p=1.0000 |
