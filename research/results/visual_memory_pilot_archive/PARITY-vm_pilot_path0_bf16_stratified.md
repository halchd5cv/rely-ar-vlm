# GPU Logits Parity Report

- Model: `/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct` (`bfloat16`), `torch=2.12.1+cu130`, `transformers=5.24.1`, `attn=sdpa`
- Questions checked: `15` (`stratified=True`, `durations={'short': 5, 'medium': 5, 'long': 5}`), `probe_layer=2`, `atol=0.05`

| Comparison | Checked / planned | Max absolute logit difference | Mean absolute logit difference | Answer match | Within tolerance | Status |
|---|---:|---:|---:|---:|---:|---|
| `native_vs_custom_full` | 15 / 15 | 0.000000 | 0.000000 | 100.0% | 100.0% | passed |
| `l0_prefix_vs_recompute` | 15 / 15 | 0.250000 | 0.079167 | 100.0% | 13.3% | failed |
| `l2_inflight_prefix_vs_recompute` | 15 / 15 | 0.125000 | 0.045833 | 100.0% | 40.0% | failed |
| `l2_append_vs_recompute` | 15 / 15 | 0.500000 | 0.137500 | 100.0% | 0.0% | approximation |
