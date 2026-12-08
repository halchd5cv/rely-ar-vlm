# Interleaved Timing Report (No Profiler Overhead)

Per-question metrics use across-round medians before aggregating across questions (median / IQR / min–max).

| Arm | Rounds | Q / V | Clean | Forward med (IQR) [min–max] ms | Wall med (IQR) [min–max] ms | Peak GPU (MiB) | KV mean/max (MiB) | Round Flips | Max |ΔLogit| |
|---|---:|---:|---|---|---|---|---|---:|---:|
| `Candidate` | `3` | `12/4` | `YES` | `2208.8 (179.5) [2075.1–2402.2]` | `2923.3 (207.0) [2754.0–3127.2]` | `19409.8` | `110.46 / 115.99` | `0` | `0.000000` |
| `STC` | `3` | `12/4` | `YES` | `1298.0 (34.3) [1215.4–1510.9]` | `2001.6 (87.6) [1840.7–2204.6]` | `19193.4` | `110.46 / 115.99` | `0` | `0.000000` |
| `VideoMemComp` | `3` | `12/4` | `YES` | `5822.8 (388.8) [5281.9–6141.5]` | `6505.9 (424.4) [6004.6–6844.3]` | `19409.3` | `109.08 / 112.38` | `0` | `0.000000` |
| `FluxMem` | `3` | `12/4` | `YES` | `2767.5 (201.4) [2634.1–2978.1]` | `3454.7 (168.9) [3283.4–3665.1]` | `19436.9` | `100.12 / 123.59` | `0` | `0.000000` |
