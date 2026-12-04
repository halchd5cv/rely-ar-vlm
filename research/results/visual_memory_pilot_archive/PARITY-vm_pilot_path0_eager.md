# GPU Logits Parity Report

- Model: `/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct` (`bfloat16`), `torch=2.12.1+cu130`, `transformers=5.24.1`, `attn=eager`
- Questions checked: `6` (`stratified=True`, `durations={'short': 2, 'medium': 2, 'long': 2}`), `probe_layer=2`, `atol=0.05`

| Comparison | Checked / planned | Max absolute logit difference | Mean absolute logit difference | Answer match | Within tolerance | Status |
|---|---:|---:|---:|---:|---:|---|
| `native_vs_custom_full` | 6 / 6 | 0.000000 | 0.000000 | 100.0% | 100.0% | passed |
| `l0_prefix_vs_recompute` | 6 / 6 | 0.750000 | 0.229167 | 100.0% | 16.7% | failed |
| `l2_inflight_prefix_vs_recompute` | 6 / 6 | 3.625000 | 1.354167 | 50.0% | 0.0% | failed |
| `l2_append_vs_recompute` | 6 / 6 | 3.500000 | 1.276042 | 66.7% | 0.0% | approximation |
