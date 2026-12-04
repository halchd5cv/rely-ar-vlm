# Path 0 Continuous Request Wall-Clock & Cache-Hit Report (#05 / #06)

- Model: `/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct` (`bfloat16`), questions: `60`, budget: `20%`

| Method | Acc | Cold mean / P50 / P95 (ms) | Cache-hit mean / P50 / P95 (ms) | Request peak allocated (MiB) |
|---|---:|---|---|---:|
| `FullMemoryBaseline` | 0.533 | 879.86 / 877.44 / 927.18 | 430.22 / 431.29 / 449.29 | 17094.9 |
| `UniformTemporalPruner` | 0.533 | 553.34 / 556.22 / 566.31 | 112.71 / 111.90 / 121.09 | 17097.6 |
| `Deconfounded_ZeroProbe_SinglePass` | 0.550 | 570.82 / 558.64 / 694.83 | 122.07 / 121.51 / 130.19 | 17097.6 |
| `DeconfoundedMemoryCompressor` | 0.533 | 619.34 / 584.92 / 679.87 | 167.74 / 140.44 / 234.93 | 17094.4 |
