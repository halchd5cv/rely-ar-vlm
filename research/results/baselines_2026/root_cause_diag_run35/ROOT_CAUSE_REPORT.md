# Run 35 Root-Cause Diagnostic Report

- Mode: `cloud`
- Rely Commit: `77d1cdc`
- FluxMem Commit: `6fdbf65`

## 1. FluxMem (#104) Root-Cause Isolation

- Target Item: `2LDriAWltwM / 883-1` (seed=`42`)
- Serialized Call Bundle: `/root/autodl-tmp/outputs/root_cause_diag_run35/bundles/fluxmem_call_bundle_883-1.pt`
- GPU First Divergence: `diverged=True`, step=`3`, method=`_frame_grids`, args_match=`True`, reason=`same_args_different_output`
- GPU Deterministic First Divergence: `diverged=False`, step=`None`, method=`None`, reason=`identical`
- CPU First Divergence: `diverged=False`, step=`None`, method=`None`, reason=`identical`
- GPU `r1 vs r2` `comp_embeds`: `exact_equal=False`, `shape_match=False`, `max_abs_diff=None`, `pred_flip=True`

| Run | Device | Det | OutSeq | CompEmbeds Hash | KeptIdx Hash | Pred | Warnings |
|---|---|---|---:|---|---|---|---|
| `gpu_r1` | `cuda:0` | `False` | `1961` | `760250f584b7b0f1` | `c88c67bf693bef7b` | `D` | - |
| `gpu_r2` | `cuda:0` | `False` | `1985` | `20abc2d1ecc933cd` | `600df6a2f5890703` | `B` | - |
| `gpu_det_r1` | `cuda:0` | `True` | `1919` | `fb6ff0f74e28eaf2` | `f5676f95928cfa4e` | `-` | _histc_cuda with floating point input does not have a deterministic implementation, but you set 'torch.use_deterministic |
| `gpu_det_r2` | `cuda:0` | `True` | `1919` | `fb6ff0f74e28eaf2` | `f5676f95928cfa4e` | `-` | _histc_cuda with floating point input does not have a deterministic implementation, but you set 'torch.use_deterministic |
| `cpu_r1` | `cpu` | `False` | `1919` | `fb6ff0f74e28eaf2` | `f5676f95928cfa4e` | `-` | - |
| `cpu_r2` | `cpu` | `False` | `1919` | `fb6ff0f74e28eaf2` | `f5676f95928cfa4e` | `-` | - |

### FluxMem Upstream Static Scan (5 hits)

| File | Line | Pattern | Code |
|---|---:|---|---|
| `fluxmem.py` | `164` | `unique` | `frame_ids = torch.unique(time_ids[visual_indices], sorted=True)` |
| `fluxmem.py` | `557` | `unique` | `_, inverse = torch.unique(labels, return_inverse=True)` |
| `fluxmem.py` | `564` | `index_add_` | `cluster_sum.index_add_(0, inverse, features)` |
| `fluxmem.py` | `566` | `index_add_` | `counts.index_add_(0, inverse, torch.ones_like(inverse, dtype=features.dtype))` |
| `utils.py` | `24` | `torch.empty` | `return torch.empty((0,), dtype=torch.long, device=device)` |

## 2. Video-MemComp (#107) Stage-by-Stage Interleaved Isolation

### Item `2LDriAWltwM / 883-3`

| Comparison | First Divergence Stage | Max |ΔLogit| | Pred Flip | Stage1 Kept Diff | Stage2 Diff Call |
|---|---|---:|---|---:|---:|
| `noprof_r1_vs_r2` | `stage1_chunks` | `0.125000` | `False` | `0` | `0` |
| `noprof_r1_vs_r3` | `stage1_chunks` | `0.125000` | `False` | `0` | `0` |
| `noprof_r1_vs_prof_r1` | `stage1_chunks` | `0.125000` | `False` | `0` | `0` |
| `noprof_r3_vs_prof_r2` | `stage1_chunks` | `0.125000` | `False` | `0` | `0` |
| `prof_r1_vs_prof_r2` | `stage1_chunks` | `0.125000` | `False` | `0` | `0` |
| `det_r1_vs_det_r2` | `none` | `0.000000` | `False` | `0` | `None` |

| Run | Prof | Det | Stage1 Kept | Stage1 Embeds Hash | Stage2 Calls | Final KV Hash | Logits Hash | Pred | Warnings |
|---|---|---|---:|---|---:|---|---|---|---|
| `noprof_r1` | `False` | `False` | `5893` | `be99f1c180bcd28f` | `29` | `7c7f6f5268a662a6` | `6825be1f1330e0ad` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
| `noprof_r2` | `False` | `False` | `5893` | `cb26a3fdd73f0b48` | `29` | `346a3bdb6aed409a` | `27afa8c85b0643ae` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
| `prof_r1` | `True` | `False` | `5893` | `31fda703715199c5` | `29` | `eda1347c431992b3` | `3a518c6398e16e15` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
| `noprof_r3` | `False` | `False` | `5893` | `cdb8f0e9415f9128` | `29` | `a6eda01052828f02` | `9ac808cc192e9a3c` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
| `prof_r2` | `True` | `False` | `5893` | `2ba94894e79720a0` | `29` | `bcc0b899b71ec323` | `7c0fe89f8ca428eb` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
| `det_noprof_r1` | `False` | `True` | `5893` | `26b7f2219e1efa28` | `29` | `ef867b437b09040b` | `c7e3269e044b7b37` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
| `det_noprof_r2` | `False` | `True` | `5893` | `26b7f2219e1efa28` | `29` | `ef867b437b09040b` | `c7e3269e044b7b37` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |

### Item `1wzgMHrkrys / 779-2`

| Comparison | First Divergence Stage | Max |ΔLogit| | Pred Flip | Stage1 Kept Diff | Stage2 Diff Call |
|---|---|---:|---|---:|---:|
| `noprof_r1_vs_r2` | `stage1_chunks` | `0.500000` | `False` | `0` | `0` |
| `noprof_r1_vs_r3` | `stage1_chunks` | `0.375000` | `False` | `0` | `0` |
| `noprof_r1_vs_prof_r1` | `stage1_chunks` | `0.125000` | `False` | `0` | `0` |
| `noprof_r3_vs_prof_r2` | `stage1_chunks` | `0.250000` | `False` | `0` | `0` |
| `prof_r1_vs_prof_r2` | `stage1_chunks` | `0.000000` | `False` | `0` | `None` |
| `det_r1_vs_det_r2` | `none` | `0.000000` | `False` | `0` | `None` |

| Run | Prof | Det | Stage1 Kept | Stage1 Embeds Hash | Stage2 Calls | Final KV Hash | Logits Hash | Pred | Warnings |
|---|---|---|---:|---|---:|---|---|---|---|
| `noprof_r1` | `False` | `False` | `8324` | `8216d871212b1df8` | `35` | `9ff57b57df4fb8df` | `4dc8b02f3ce14061` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
| `noprof_r2` | `False` | `False` | `8324` | `171dea83797f5b2a` | `35` | `4ddbe510a547c487` | `140f524a4b3292d1` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
| `prof_r1` | `True` | `False` | `8324` | `82ec909245bdd0d5` | `35` | `019e08190ecf68a2` | `3fa4f9f7a96c6617` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
| `noprof_r3` | `False` | `False` | `8324` | `94b56e25defb3931` | `35` | `751e30724aff3a9f` | `7d3cbe1427f7ded0` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
| `prof_r2` | `True` | `False` | `8324` | `22bd59c4c66b3150` | `35` | `019e08190ecf68a2` | `3fa4f9f7a96c6617` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
| `det_noprof_r1` | `False` | `True` | `8324` | `cd6250388db5c6f9` | `35` | `510a44152221145e` | `ff2db956760736f2` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
| `det_noprof_r2` | `False` | `True` | `8324` | `cd6250388db5c6f9` | `35` | `510a44152221145e` | `ff2db956760736f2` | `C` | `past_key_values` is deprecated and will be removed in version 5.40.0 for `Qwen2 |
