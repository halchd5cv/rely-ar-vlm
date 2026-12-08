# Module Profile & Observed Process-KV High-Watermark Report

> Diagnostic profile & boundary-observed KV high-watermark summary on representative dev subset. Not a replacement for formal interleaved timing without profiler overhead; primary KV bytes, deduplicated live KV storage bytes (explicit proxy/rebuild buffers), and PyTorch allocator peak GPU memory are reported separately.

**Overall Gate**: `PASS`

## 1. Module Timing Breakdown (mean / median ms)

| Arm | Q / V | Warmup | Prep | ViT | Select / Comp | Merge | Prefill | Forward | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FluxMem` | `12/4` | `1` | `702.0/717.3` | `2530.5/2512.2` | `157.0/155.3` | `0.0/0.0` | `127.0/131.0` | `2818.3/2832.7` | `3520.3/3556.9` |
| `VideoMemComp` | `12/4` | `1` | `697.4/697.0` | `2507.1/2485.8` | `2027.4/2121.4` | `0.0/0.0` | `1252.4/1248.5` | `5803.3/5923.6` | `6500.7/6613.9` |

## 2. Final KV vs Observed Process KV (Primary vs Live Storage) & Allocator GPU Peak

| Arm | Final KV mean/max (MiB) | Primary Peak KV mean/max (MiB) | Live Storage KV mean/max (MiB) | Final Max-Layer | Obs Peak Layer (Stage) | Peak GPU (MiB) |
|---|---:|---:|---:|---:|---|---:|
| `FluxMem` | `100.12 / 123.59` | `100.12 / 123.59` | `-` | `2260` | `2260 (single_pass_prefill)` | `19894.0` |
| `VideoMemComp` | `109.08 / 112.38` | `109.10 / 112.38` | `309.61 / 316.42` | `4194` | `4194 (after_chunk_append)` | `19409.2` |

## 3. Parity & Integrity Gate

| Arm | Checked Q | Missing Logits | Non-Finite | Max |ΔLogit| | Pred Flips | Gate |
|---|---:|---:|---:|---:|---:|---|
| `FluxMem` | `12` | `0` | `0` | `0.000000` | `0` | `PASS` |
| `VideoMemComp` | `12` | `0` | `0` | `0.000000` | `0` | `PASS` |
