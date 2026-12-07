# Stage 1 Diagnostics Summary

- Questions: `96` | Videos: `32` | Budget: `0.25`
- Diagonal match (`buf_units` check): `c00 == orig_stream`: `96/96` (`mean_jaccard=1.0000`), `c11 == sp_stream`: `0/96` (`mean_jaccard=0.9214`)

## 1. 2x2 Quota x Intra-Grid Selection + Reverse Dedup

| Arm | Correct / Total | Acc |
|---|---:|---:|
| `orig_stream` | 44 / 96 | 0.4583 |
| `sp_stream` | 46 / 96 | 0.4792 |
| `rev_stream` | 46 / 96 | 0.4792 |
| `c00_orig_q_orig_intra` | 44 / 96 | 0.4583 |
| `c01_orig_q_sp_intra` | 43 / 96 | 0.4479 |
| `c10_sp_q_orig_intra` | 44 / 96 | 0.4583 |
| `c11_sp_q_sp_intra` | 46 / 96 | 0.4792 |

## 2. Intra-Frame Dedup Order Row/Col Distributions (`orig_stream` vs `rev_stream`)
- Mean Jaccard (`orig_stream` vs `rev_stream`): `0.4138`
- `orig_stream` rows: `{0: 17286, 1: 17472, 2: 16719, 3: 15618, 4: 14451, 5: 9654}`
- `rev_stream` rows: `{0: 9225, 1: 12789, 2: 15993, 3: 17367, 4: 18381, 5: 17445}`
- `sp_stream` rows: `{0: 15174, 1: 15369, 2: 15945, 3: 14646, 4: 19353, 5: 10713}`

## 3. Source -> Anchor 2D Grid Distance (`merge_only`, `th=0.50`)

| Stream | Merge Frac | Mean 2D Grid L2 Dist | Same-2x2-Block Merge Frac |
|---|---:|---:|---:|
| `orig_stream` | 63.3% | 3.040 | 16.2% |
| `sp_stream` | 80.1% | 2.910 | 23.0% |
