# GPU Logits Parity Report

- Model: `/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct` (`bfloat16`), `torch=2.12.1+cu130`, `transformers=5.24.1`, `attn=sdpa`
- Questions checked: `15`, `probe_layer=2`, `atol=0.05`

| Comparison | Samples | Max |ΔLogit| ↓ | Mean |ΔLogit| ↓ | Answer Match ↑ | Within atol ↑ |
|---|---:|---:|---:|---:|---:|
| `native_vs_custom_full` | 15 | 0.000000 | 0.000000 | 100.0% | 100.0% |
| `l0_prefix_vs_recompute` | 15 | 0.250000 | 0.104167 | 100.0% | 6.7% |
| `l2_inflight_prefix_vs_recompute` | 15 | 0.250000 | 0.077083 | 100.0% | 20.0% |
| `l2_append_vs_recompute` | 15 | 0.625000 | 0.168750 | 93.3% | 0.0% |
