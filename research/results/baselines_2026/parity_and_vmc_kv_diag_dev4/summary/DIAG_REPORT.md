# Controlled Parity & VMC Process-KV Diagnostic Report

## 1. Pairwise Controlled Comparisons

| Comparison | Q | Pred Flips | Max |ΔLogit| | Max |ΔKeptVis| | Input Hash | VisFeats Hash | KeptIdx Hash | CompEmbeds Hash |
|---|---:|---:|---:|---:|---|---|---|---|
| `flux_repeat_r1_vs_r2` | `12` | `1` | `2.250000` | `248` | `12/12` | `12/12` | `0/12` | `0/12` |
| `flux_fresh_vs_reuse` | `12` | `2` | `1.375000` | `197` | `12/12` | `12/12` | `0/12` | `0/12` |
| `flux_w0_vs_w1` | `12` | `3` | `2.000000` | `259` | `12/12` | `12/12` | `0/12` | `0/12` |
| `flux_noprof_vs_prof` | `12` | `4` | `1.500000` | `182` | `12/12` | `12/12` | `0/12` | `0/12` |
| `flux_seed42_vs_seed43` | `12` | `1` | `1.250000` | `183` | `12/12` | `12/12` | `0/12` | `0/12` |
| `vmc_noprof_vs_prof` | `12` | `0` | `0.375000` | `0` | `-` | `-` | `-` | `-` |
| `vmc_ref29_vs_noprof` | `12` | `0` | `0.250000` | `0` | `-` | `-` | `-` | `-` |
| `flux_ref30_vs_s42_r1` | `12` | `2` | `1.125000` | `316` | `-` | `-` | `-` | `-` |

## 2. VideoMemComp Process-KV Breakdown (Primary vs Deduplicated Live Storage vs Allocator)

- Final Primary KV (mean / max): `109.08 / 112.38 MiB`
- Observed Primary Peak KV (mean / max): `109.10 / 112.38 MiB`
- Observed Live KV Storage Peak (mean / max): `309.61 / 316.42 MiB` (stages: `at_cache_rebuild_handoff`)
- Final vs Observed Peak Max-Layer Len: `4194` vs `4194` (stages: `after_chunk_append`)
- PyTorch Allocator Peak GPU (max): `19409.3 MiB`

| Stage | Events | Max Primary KV (MiB) | Max Live KV Storage (MiB) | Max Layer Len |
|---|---:|---:|---:|---:|
| `after_chunk_append` | `540` | `112.38` | `112.38` | `4194` |
| `before_compress` | `516` | `110.25` | `110.25` | `4167` |
| `after_proxy_clone` | `357` | `110.25` | `220.50` | `4167` |
| `after_proxy_prefill` | `357` | `110.25` | `220.72` | `4167` |
| `at_cache_rebuild_handoff` | `357` | `95.70` | `316.42` | `3902` |
| `after_compress` | `357` | `95.70` | `95.70` | `3902` |
| `final` | `12` | `112.38` | `112.38` | `4194` |
