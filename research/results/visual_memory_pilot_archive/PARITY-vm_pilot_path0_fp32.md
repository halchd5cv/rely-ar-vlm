# GPU Logits Parity Report

- Model: `/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct` (`float32`), `torch=2.12.1+cu130`, `transformers=5.24.1`, `attn=sdpa`
- Questions checked: `6` (`stratified=True`, `durations={'short': 2, 'medium': 2, 'long': 2}`), `probe_layer=2`, `atol=0.001`

| Comparison | Checked / planned | Max absolute logit difference | Mean absolute logit difference | Answer match | Within tolerance | Status |
|---|---:|---:|---:|---:|---:|---|
| `native_vs_custom_full` | 6 / 6 | 0.000044 | 0.000017 | 100.0% | 100.0% | passed |
| `l0_prefix_vs_recompute` | 6 / 6 | 0.000015 | 0.000006 | 100.0% | 100.0% | passed |
| `l2_inflight_prefix_vs_recompute` | 6 / 6 | 0.000019 | 0.000007 | 100.0% | 100.0% | passed |
| `l2_append_vs_recompute` | 6 / 6 | 0.712997 | 0.158107 | 83.3% | 0.0% | approximation |
