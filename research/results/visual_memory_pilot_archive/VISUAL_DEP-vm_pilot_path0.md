# Path 0 Visual & Temporal Dependency Controls (#27)

- Model: `/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct` (`bfloat16`), questions: `60` across `20` videos

| Condition | Correct / Total | Acc | Flip vs normal | Mean ΔAcc vs normal | 95% CI | Perm p |
|---|---:|---:|---:|---:|---|---:|
| `normal` | 32 / 60 | 0.533 | 0.0% | - | - | - |
| `text_only` | 25 / 60 | 0.417 | 38.3% | -0.117 | [-0.250, +0.017] | 0.1462 |
| `mismatched_video` | 25 / 60 | 0.417 | 50.0% | -0.117 | [-0.217, -0.017] | 0.0929 |
| `shuffled_frames` | 34 / 60 | 0.567 | 13.3% | +0.033 | [-0.033, +0.100] | 0.6295 |
