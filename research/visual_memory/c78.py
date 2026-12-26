"""C78: Uniform-512 + Slim12 Pareto gate and standalone E2E benchmark on LongVideoBench (N=180).

Key engineering upgrades over C77:
  - Every arm executes its OWN standalone prefix write with zero shared 840 MiB full_kv pool.
  - Original Slim12 (kv_inflight16_slim_grid_512) runs O(1) transient per-layer eviction with
    true L15 wrapper-only early-exit (numerically identical to C77, true standalone peak VRAM).
  - Built-in cyclic-interleaved standalone end-to-end benchmark (ViT encode + select + write +
    score + evict + read) on 4 duration_group-stratified videos x 3 rounds with full cache flush.
  - Two matched 12 MiB uniform baselines (uniform_220_kv, u512_uni28_12m) and explicit split of
    zero-attention stride-2 vs 512-tok lightweight attention for L0-7 halving.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.visual_memory import (
    c31_benchmark as bm,
    c55,
    c70,
    c73,
    c74,
    c76,
    c76_data as data76,
    c78_design as design,
    eval_videomemcomp as vmc,
)
from research.visual_memory.a1_oracle_headroom import uniform_indices


def _save_json(path: Path, payload) -> None:
    c55._save_json(path, payload)


def _flush_cuda() -> None:
    gc.collect()
    if c74._cuda_available():
        import torch

        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _select_wrapper_and_subset_tensors(prefix_embeds, prefix_pos_t, v_start: int, v_end: int, vis_idx: np.ndarray):
    import torch

    parts = [np.arange(v_start, dtype=np.int64)]
    if len(vis_idx) > 0:
        parts.append(v_start + np.asarray(vis_idx, dtype=np.int64))
    parts.append(np.array([v_end], dtype=np.int64))
    keep_t = torch.as_tensor(np.concatenate(parts), device=prefix_embeds.device, dtype=torch.long)
    return prefix_embeds.index_select(1, keep_t), prefix_pos_t.index_select(2, keep_t)


def _run_standalone_full_kv(
    runtime,
    prefix_embeds,
    prefix_pos_t,
    v_start: int,
    v_end: int,
    n_vis: int,
) -> tuple[list[tuple], dict]:
    """Standalone 28-layer full prefix write (used only inside the E2E benchmark)."""
    import torch

    _, _, sub, _ = runtime
    lm = sub["language_model"]
    lm_cfg = getattr(lm, "config", None)
    num_layers = len(lm.layers)
    rotary_emb = getattr(lm, "rotary_emb", None)
    p_len = int(prefix_embeds.shape[1])
    p_pos_emb = rotary_emb(prefix_embeds, prefix_pos_t) if rotary_emb is not None else None
    p_cpos = torch.arange(p_len, device=prefix_embeds.device, dtype=torch.long)

    c74._reset_cuda_peaks()
    t0 = time.perf_counter()
    cache = vmc._cache_create(lm_cfg)
    h = prefix_embeds
    for layer in lm.layers:
        h = vmc.VideoMemCompEngine._call_decoder_layer(
            layer,
            h,
            attention_mask=None,
            past_key_values=cache,
            position_embeddings=p_pos_emb,
            cache_position=p_cpos,
            use_cache=True,
        )
    c74._cuda_sync()
    write_ms = (time.perf_counter() - t0) * 1000.0
    pk_w_alloc, pk_w_res = c74._read_cuda_peaks_mib()

    kv_list = []
    for l_idx in range(num_layers):
        k_l, v_l = vmc._cache_get_layer_kv(cache, l_idx)
        kv_list.append((k_l.detach().contiguous(), v_l.detach().contiguous()))
    del cache

    full_idx = np.arange(n_vis, dtype=np.int64)
    vt, vb, tb = c73._kv_stats(kv_list, v_start)
    b_meta = dict(
        mask_hash=c73._layer_mask_hash([full_idx for _ in range(num_layers)]),
        per_layer_visual_tokens=[int(n_vis)] * num_layers,
        per_layer_grids_covered=[design.NUM_GRIDS] * num_layers,
        visual_layer_tokens=int(vt),
        visual_kv_bytes=int(vb),
        total_kv_bytes=int(tb),
        select_ms=0.0,
        write_ms=float(write_ms),
        score_ms=0.0,
        slice_ms=0.0,
        evict_ms=0.0,
        peak_gpu_write_alloc_mib=float(pk_w_alloc),
        peak_gpu_write_reserved_mib=float(pk_w_res),
    )
    return kv_list, b_meta


def _run_l0_uniform_write_arm(
    runtime,
    prefix_embeds,
    prefix_pos_t,
    v_start: int,
    v_end: int,
    arm: str,
    n_vis: int,
) -> tuple[list[tuple], dict]:
    """Run any L0-uniform C78 arm standalone with immediate per-layer eviction and L15 early-exit."""
    import torch

    _, _, sub, _ = runtime
    lm = sub["language_model"]
    lm_cfg = getattr(lm, "config", None)
    num_layers = len(lm.layers)
    mrope_section = vmc._resolve_mrope_section(lm_cfg)
    rotary_emb = getattr(lm, "rotary_emb", None)
    device = prefix_embeds.device

    budgets = design.layer_budgets(arm, num_layers=num_layers, n_vis=n_vis)
    is_direct = arm in design.L0_DIRECT_ARMS
    l0_cap = budgets[0] if is_direct else design.BUDGET
    cutoff = design.cutoff_layer(arm, num_layers=num_layers, n_vis=n_vis)

    c74._reset_cuda_peaks()
    t_sel0 = time.perf_counter()
    l0_idx = np.asarray(uniform_indices(n_vis, l0_cap), dtype=np.int64)
    p_embeds, p_pos = _select_wrapper_and_subset_tensors(prefix_embeds, prefix_pos_t, v_start, v_end, l0_idx)
    p_pos_emb = rotary_emb(p_embeds, p_pos) if rotary_emb is not None else None
    p_len = int(p_embeds.shape[1])
    p_cpos = torch.arange(p_len, device=device, dtype=torch.long)
    c74._cuda_sync()
    select_ms = (time.perf_counter() - t_sel0) * 1000.0

    local_v_start = int(v_start)
    local_v_end = int(v_start) + l0_cap
    write_ms = 0.0
    score_ms = 0.0
    slice_ms = 0.0
    kv_list: list[tuple] = []
    per_layer_global_idx: list[np.ndarray] = []

    h = p_embeds
    use_wrap_tail = False
    wrap_pos_emb = None
    wrap_cpos = None
    for l_idx, layer in enumerate(lm.layers):
        b_l = int(budgets[l_idx])
        if use_wrap_tail:
            c74._cuda_sync()
            tw0 = time.perf_counter()
            w_cache = vmc._cache_create(lm_cfg)
            h = vmc.VideoMemCompEngine._call_decoder_layer(
                layer,
                h,
                attention_mask=None,
                past_key_values=w_cache,
                position_embeddings=wrap_pos_emb,
                cache_position=wrap_cpos,
                use_cache=True,
            )
            kw, vw = vmc._cache_get_layer_kv(w_cache, l_idx)
            kv_list.append((kw.detach().contiguous(), vw.detach().contiguous()))
            del w_cache
            c74._cuda_sync()
            write_ms += (time.perf_counter() - tw0) * 1000.0
            per_layer_global_idx.append(np.empty(0, dtype=np.int64))
            continue

        h_last = h[:, -1:, :].clone() if (arm == "u512_slim12_attn" and b_l < l0_cap) else None
        c74._cuda_sync()
        tw0 = time.perf_counter()
        l_cache = vmc._cache_create(lm_cfg)
        h = vmc.VideoMemCompEngine._call_decoder_layer(
            layer,
            h,
            attention_mask=None,
            past_key_values=l_cache,
            position_embeddings=p_pos_emb,
            cache_position=p_cpos,
            use_cache=True,
        )
        c74._cuda_sync()
        write_ms += (time.perf_counter() - tw0) * 1000.0

        k_l, v_l = vmc._cache_get_layer_kv(l_cache, l_idx)
        if b_l == l0_cap:
            kv_list.append((k_l.detach().contiguous(), v_l.detach().contiguous()))
            per_layer_global_idx.append(l0_idx.copy())
        elif arm == "u512_slim12_attn":
            c74._cuda_sync()
            ts0 = time.perf_counter()
            sal = c73._extract_vend_saliency(
                layer, h_last, k_l, v_l, p_pos_emb, local_v_start, local_v_end, mrope_section, lm_cfg
            )
            local_idx = design.select_grid_balanced(sal, b_l, num_grids=design.NUM_GRIDS)
            c74._cuda_sync()
            score_ms += (time.perf_counter() - ts0) * 1000.0

            c74._cuda_sync()
            tsl0 = time.perf_counter()
            kv_list.append(c73._slice_layer_kv(k_l, v_l, local_v_start, local_v_end, local_idx))
            c74._cuda_sync()
            slice_ms += (time.perf_counter() - tsl0) * 1000.0
            per_layer_global_idx.append(l0_idx[local_idx])
        else:
            c74._cuda_sync()
            tsl0 = time.perf_counter()
            local_idx = np.asarray(uniform_indices(l0_cap, b_l), dtype=np.int64)
            kv_list.append(c73._slice_layer_kv(k_l, v_l, local_v_start, local_v_end, local_idx))
            c74._cuda_sync()
            slice_ms += (time.perf_counter() - tsl0) * 1000.0
            per_layer_global_idx.append(l0_idx[local_idx])
        del l_cache, h_last

        if (not is_direct) and cutoff < num_layers - 1 and l_idx == cutoff:
            wrapper_keep_t = torch.zeros(p_len, device=device, dtype=torch.bool)
            wrapper_keep_t[:local_v_start] = True
            wrapper_keep_t[local_v_end] = True
            h = h[:, wrapper_keep_t, :].clone()
            wrap_pos_emb = c70._slice_pos_emb(p_pos_emb, wrapper_keep_t)
            wrap_cpos = torch.arange(local_v_start + 1, device=device, dtype=torch.long)
            use_wrap_tail = True

    pk_w_alloc, pk_w_res = c74._read_cuda_peaks_mib()
    grids_covered = design.verify_temporal_grid_coverage(
        per_layer_global_idx, budgets, n_vis, arm, num_grids=design.NUM_GRIDS
    )
    wrapper_tokens = int(v_start) + 1
    actual_per_layer = [int(k_l.shape[2]) - wrapper_tokens for k_l, _ in kv_list]
    vt, vb, tb = c73._kv_stats(kv_list, v_start)
    if actual_per_layer != budgets or vt != sum(budgets):
        raise RuntimeError(f"C78 budget invariant failed for {arm}: sum={vt}, expected={sum(budgets)}")

    b_meta = dict(
        mask_hash=c73._layer_mask_hash(per_layer_global_idx),
        per_layer_visual_tokens=actual_per_layer,
        per_layer_grids_covered=grids_covered,
        min_active_grids_covered=int(min(c for c, b in zip(grids_covered, budgets) if b > 0)),
        visual_layer_tokens=int(vt),
        visual_kv_bytes=int(vb),
        total_kv_bytes=int(tb),
        select_ms=float(select_ms),
        write_ms=float(write_ms),
        score_ms=float(score_ms),
        slice_ms=float(slice_ms),
        evict_ms=float(select_ms + slice_ms),
        peak_gpu_write_alloc_mib=float(pk_w_alloc),
        peak_gpu_write_reserved_mib=float(pk_w_res),
    )
    return kv_list, b_meta


def _run_standalone_orig_slim12(
    runtime,
    prefix_embeds,
    prefix_pos_t,
    v_start: int,
    v_end: int,
    n_vis: int,
) -> tuple[list[tuple], dict]:
    """Standalone O(1) per-layer-evict original Slim12 (exact numerical parity with C77)."""
    import torch

    _, _, sub, _ = runtime
    lm = sub["language_model"]
    lm_cfg = getattr(lm, "config", None)
    num_layers = len(lm.layers)
    mrope_section = vmc._resolve_mrope_section(lm_cfg)
    rotary_emb = getattr(lm, "rotary_emb", None)
    device = prefix_embeds.device
    arm = "kv_inflight16_slim_grid_512"
    budgets = design.layer_budgets(arm, num_layers=num_layers, n_vis=n_vis)
    p_len = int(prefix_embeds.shape[1])
    p_pos_emb = rotary_emb(prefix_embeds, prefix_pos_t) if rotary_emb is not None else None
    p_cpos = torch.arange(p_len, device=device, dtype=torch.long)

    c74._reset_cuda_peaks()
    write_ms = 0.0
    score_ms = 0.0
    select_ms = 0.0
    slice_ms = 0.0
    kv_list: list[tuple] = []
    per_layer_idx: list[np.ndarray] = []

    h = prefix_embeds
    use_wrap_tail = False
    wrap_pos_emb = None
    wrap_cpos = None
    for l_idx, layer in enumerate(lm.layers):
        if use_wrap_tail:
            c74._cuda_sync()
            tw0 = time.perf_counter()
            w_cache = vmc._cache_create(lm_cfg)
            h = vmc.VideoMemCompEngine._call_decoder_layer(
                layer,
                h,
                attention_mask=None,
                past_key_values=w_cache,
                position_embeddings=wrap_pos_emb,
                cache_position=wrap_cpos,
                use_cache=True,
            )
            kw, vw = vmc._cache_get_layer_kv(w_cache, l_idx)
            kv_list.append((kw.detach().contiguous(), vw.detach().contiguous()))
            del w_cache
            c74._cuda_sync()
            write_ms += (time.perf_counter() - tw0) * 1000.0
            per_layer_idx.append(np.empty(0, dtype=np.int64))
            continue

        h_last = h[:, -1:, :].clone()
        c74._cuda_sync()
        tw0 = time.perf_counter()
        l_cache = vmc._cache_create(lm_cfg)
        h = vmc.VideoMemCompEngine._call_decoder_layer(
            layer,
            h,
            attention_mask=None,
            past_key_values=l_cache,
            position_embeddings=p_pos_emb,
            cache_position=p_cpos,
            use_cache=True,
        )
        c74._cuda_sync()
        write_ms += (time.perf_counter() - tw0) * 1000.0

        c74._cuda_sync()
        ts0 = time.perf_counter()
        k_l, v_l = vmc._cache_get_layer_kv(l_cache, l_idx)
        sal = c73._extract_vend_saliency(
            layer, h_last, k_l, v_l, p_pos_emb, v_start, v_end, mrope_section, lm_cfg
        )
        c74._cuda_sync()
        score_ms += (time.perf_counter() - ts0) * 1000.0

        t_sel0 = time.perf_counter()
        idx_l = design.select_grid_balanced(sal, budgets[l_idx], num_grids=design.NUM_GRIDS)
        select_ms += (time.perf_counter() - t_sel0) * 1000.0

        c74._cuda_sync()
        tsl0 = time.perf_counter()
        kv_list.append(c73._slice_layer_kv(k_l, v_l, v_start, v_end, idx_l))
        c74._cuda_sync()
        slice_ms += (time.perf_counter() - tsl0) * 1000.0
        per_layer_idx.append(idx_l)
        del l_cache, h_last

        if l_idx == 15 and num_layers > 16:
            wrapper_keep_t = torch.zeros(p_len, device=device, dtype=torch.bool)
            wrapper_keep_t[:v_start] = True
            wrapper_keep_t[v_end] = True
            h = h[:, wrapper_keep_t, :].clone()
            wrap_pos_emb = c70._slice_pos_emb(p_pos_emb, wrapper_keep_t)
            wrap_cpos = torch.arange(v_start + 1, device=device, dtype=torch.long)
            use_wrap_tail = True

    pk_w_alloc, pk_w_res = c74._read_cuda_peaks_mib()
    grids_covered = design.verify_temporal_grid_coverage(
        per_layer_idx, budgets, n_vis, arm, num_grids=design.NUM_GRIDS
    )
    wrapper_tokens = int(v_start) + 1
    actual_per_layer = [int(k_l.shape[2]) - wrapper_tokens for k_l, _ in kv_list]
    vt, vb, tb = c73._kv_stats(kv_list, v_start)
    if actual_per_layer != budgets or vt != sum(budgets):
        raise RuntimeError(f"C78 orig slim12 budget mismatch: sum={vt}, expected={sum(budgets)}")

    b_meta = dict(
        mask_hash=c73._layer_mask_hash(per_layer_idx),
        per_layer_visual_tokens=actual_per_layer,
        per_layer_grids_covered=grids_covered,
        min_active_grids_covered=int(min(c for c, b in zip(grids_covered, budgets) if b > 0)),
        visual_layer_tokens=int(vt),
        visual_kv_bytes=int(vb),
        total_kv_bytes=int(tb),
        select_ms=float(select_ms),
        write_ms=float(write_ms),
        score_ms=float(score_ms),
        slice_ms=float(slice_ms),
        evict_ms=float(select_ms + slice_ms),
        peak_gpu_write_alloc_mib=float(pk_w_alloc),
        peak_gpu_write_reserved_mib=float(pk_w_res),
    )
    return kv_list, b_meta


def _dispatch_arm_write(runtime, prefix_embeds, prefix_pos_t, v_start: int, v_end: int, arm: str, n_vis: int):
    if arm == "full_kv":
        return _run_standalone_full_kv(runtime, prefix_embeds, prefix_pos_t, v_start, v_end, n_vis)
    if arm == "kv_inflight16_slim_grid_512":
        return _run_standalone_orig_slim12(runtime, prefix_embeds, prefix_pos_t, v_start, v_end, n_vis)
    return _run_l0_uniform_write_arm(runtime, prefix_embeds, prefix_pos_t, v_start, v_end, arm, n_vis)


def _prepare_prefix_and_suffixes(vid: str, items: list[dict], runtime, feats, grid, seconds, *, only_first_q: bool = False):
    import torch

    model, proc, sub, _ = runtime
    n = len(feats)
    width = n // design.NUM_GRIDS
    if int(grid[0, 0]) != design.NUM_GRIDS or n % design.NUM_GRIDS != 0 or width < 50:
        raise ValueError(f"Unexpected 512-frame layout: {vid} grid={grid.tolist()} n={n}")

    tid = int(model.config.video_token_id)
    canon_ids = bm.base._build_prompt_ids_from_video_meta(
        processor=proc,
        tokenizer=proc.tokenizer,
        video_tid=tid,
        prompt_text="Placeholder.",
        total_vis=n,
        device=feats.device,
    )
    canon_raw = bm.base._compute_video_rope_position_ids(
        sub["get_rope_index"],
        input_ids=canon_ids,
        attention_mask=torch.ones_like(canon_ids),
        video_grid_thw=grid,
        second_per_grid_ts=seconds,
        mm_token_type_ids=bm.base._video_type_ids(canon_ids, tid),
    ).cpu().numpy()
    canon_vis = (canon_ids[0] == tid).cpu().numpy()
    slots = np.flatnonzero(canon_vis)
    v_start, v_end = int(slots[0]), int(slots[-1]) + 1
    if v_end - v_start != n or v_end >= canon_ids.shape[1]:
        raise ValueError(f"Unexpected prefix geometry: v_start={v_start}, v_end={v_end}, n={n}")

    prefix_ids = canon_ids[:, : v_end + 1].contiguous()
    prefix_pos_np = canon_raw[:, :, : v_end + 1].copy()
    prefix_pos_t = torch.as_tensor(prefix_pos_np, device=feats.device, dtype=torch.long)
    prefix_embeds = sub["embed_tokens"](prefix_ids).clone()
    prefix_embeds[0, v_start:v_end] = feats.to(prefix_embeds.dtype)

    suffixes: list[dict] = []
    use_items = items[:1] if only_first_q else items
    for item in use_items:
        qid = str(item["question_id"])
        opts = item["options"]
        ans_idx = int(item["answer_idx"])
        qcat = str(item.get("question_category") or "")
        perms = design.build_cyclic_option_permutations_k(opts, ans_idx)
        if only_first_q:
            perms = perms[:1]
        for perm in perms:
            shift = int(perm["shift"])
            letters = str(perm["letters"])
            k_opts = int(perm["num_options"])
            ids = bm.base._build_prompt_ids_from_video_meta(
                processor=proc,
                tokenizer=proc.tokenizer,
                video_tid=tid,
                prompt_text=design.build_mcqa_prompt_k(item["question"], perm["options"]),
                total_vis=n,
                device=prefix_ids.device,
            )
            raw = bm.base._compute_video_rope_position_ids(
                sub["get_rope_index"],
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                video_grid_thw=grid,
                second_per_grid_ts=seconds,
                mm_token_type_ids=bm.base._video_type_ids(ids, tid),
            ).cpu().numpy()
            vis = (ids[0] == tid).cpu().numpy()
            pos = bm.apply_teacher_positions(raw, vis, "T33")
            if not torch.equal(ids[:, : v_end + 1], prefix_ids):
                raise RuntimeError(f"Prefix input_ids drift on {vid} {qid} s={shift}")
            if not np.array_equal(pos[:, :, : v_end + 1], prefix_pos_np):
                raise RuntimeError(f"Prefix T33 position_ids drift on {vid} {qid} s={shift}")
            suf_ids = ids[:, v_end + 1 :]
            suffixes.append(
                dict(
                    question_id=qid,
                    question_category=qcat,
                    shift=shift,
                    num_options=k_opts,
                    letters=letters,
                    answer_idx=ans_idx,
                    answer=design.ALL_LETTERS[ans_idx],
                    gt=int(perm["answer_idx"]),
                    position_hash=c55.digest(pos.tobytes()),
                    suf_embeds=sub["embed_tokens"](suf_ids).detach(),
                    suf_pos_t=torch.as_tensor(pos[:, :, v_end + 1 :], device=ids.device, dtype=torch.long),
                )
            )
    return prefix_embeds, prefix_pos_t, v_start, v_end, n, suffixes


def evaluate_video(vid: str, items: list[dict], runtime) -> dict:
    """Evaluate all 9 C78 arms standalone (no shared full_kv bank) on one 512-frame video."""
    model, proc, sub, _ = runtime
    c74._reset_cuda_peaks()
    t0 = time.perf_counter()
    feats, grid, seconds = bm.encode_video(
        [{"frame_paths": items[0]["frame_paths"]}], model, proc, sub, vision_prompt="Describe this video."
    )
    c74._cuda_sync()
    encode_s = time.perf_counter() - t0
    peak_enc_alloc, peak_enc_res = c74._read_cuda_peaks_mib()

    prefix_embeds, prefix_pos_t, v_start, v_end, n, suffixes = _prepare_prefix_and_suffixes(
        vid, items, runtime, feats, grid, seconds
    )
    del feats

    rows: list[dict] = []
    banks_meta: dict[str, dict] = {}
    for arm in design.ARMS:
        _flush_cuda()
        kv_list, b_meta = _dispatch_arm_write(runtime, prefix_embeds, prefix_pos_t, v_start, v_end, arm, n)
        banks_meta[arm] = b_meta
        for suf in suffixes:
            c74._reset_cuda_peaks()
            vals, read_ms = c76._read_suffix_from_kv_bank_k(
                runtime, kv_list, suf["suf_embeds"], suf["suf_pos_t"], suf["letters"]
            )
            peak_r_alloc, peak_r_res = c74._read_cuda_peaks_mib()
            gt = suf["gt"]
            k_opts = suf["num_options"]
            arr = np.asarray(vals, dtype=np.float64)
            tf, sc, ac = design.credit_k(vals, gt)
            mg = design.margin_k(vals, gt)
            pred_letter = suf["letters"][(int(arr.argmax()) - suf["shift"]) % k_opts]
            rows.append(
                dict(
                    video_id=vid,
                    question_id=suf["question_id"],
                    question_category=suf["question_category"],
                    shift=suf["shift"],
                    num_options=k_opts,
                    arm=arm,
                    answer=suf["answer"],
                    answer_idx=suf["answer_idx"],
                    visual_layer_tokens=int(b_meta["visual_layer_tokens"]),
                    visual_kv_bytes=int(b_meta["visual_kv_bytes"]),
                    total_kv_bytes=int(b_meta["total_kv_bytes"]),
                    mask_hash=b_meta["mask_hash"],
                    logits=vals,
                    margin=float(mg),
                    pred=pred_letter,
                    tie_fraction=float(tf),
                    strict_correct=int(sc),
                    argmax_correct=int(ac),
                    read_ms=float(read_ms),
                    peak_gpu_read_alloc_mib=float(peak_r_alloc),
                    peak_gpu_read_reserved_mib=float(peak_r_res),
                    position_hash=suf["position_hash"],
                )
            )
        del kv_list
    del prefix_embeds, suffixes
    _flush_cuda()

    return dict(
        video=vid,
        duration_group=int(items[0]["duration_group"]),
        duration=float(items[0].get("duration") or 0.0),
        topic_category=str(items[0].get("topic_category") or ""),
        n_questions=len(items),
        grid=grid.tolist(),
        n=int(n),
        v_start=int(v_start),
        v_end=int(v_end),
        measured_shared=dict(
            encode_s=float(encode_s),
            peak_gpu_encode_alloc_mib=float(peak_enc_alloc),
            peak_gpu_encode_reserved_mib=float(peak_enc_res),
        ),
        banks=banks_meta,
        rows=rows,
    )


def summarize_e2e_benchmark(records: list[dict], videos: list[str], rounds: int) -> dict:
    """Summarize cyclic-interleaved standalone end-to-end latency and peak VRAM measurements."""
    by_arm: dict[str, dict] = {}
    full_med_total = None
    full_med_lm = None

    def _stats(vals: list[float]) -> dict:
        arr = np.asarray(vals, dtype=np.float64)
        return dict(
            median=float(np.median(arr)),
            mean=float(np.mean(arr)),
            min=float(np.min(arr)),
            max=float(np.max(arr)),
            n=len(vals),
        )

    for arm in ("full_kv",) + design.ARMS:
        sub = [r for r in records if r["arm"] == arm]
        if not sub:
            continue
        tot_s = _stats([r["e2e_total_1q_ms"] for r in sub])
        lm_s = _stats([r["e2e_lm_write_total_ms"] for r in sub])
        if arm == "full_kv":
            full_med_total = tot_s["median"]
            full_med_lm = lm_s["median"]
        by_arm[arm] = dict(
            visual_kv_mib=float(np.mean([r["visual_kv_mib"] for r in sub])),
            e2e_encode_ms=_stats([r["e2e_encode_ms"] for r in sub]),
            e2e_select_ms=_stats([r["e2e_select_ms"] for r in sub]),
            e2e_write_ms=_stats([r["e2e_write_ms"] for r in sub]),
            e2e_score_ms=_stats([r["e2e_score_ms"] for r in sub]),
            e2e_slice_ms=_stats([r["e2e_slice_ms"] for r in sub]),
            e2e_lm_write_total_ms=lm_s,
            e2e_read_ms=_stats([r["e2e_read_ms"] for r in sub]),
            e2e_total_1q_ms=tot_s,
            e2e_peak_alloc_mib=_stats([r["e2e_peak_alloc_mib"] for r in sub]),
            e2e_peak_reserved_mib=_stats([r["e2e_peak_reserved_mib"] for r in sub]),
        )

    for arm, st in by_arm.items():
        st["e2e_total_speedup_vs_full"] = (
            float(full_med_total / st["e2e_total_1q_ms"]["median"])
            if (full_med_total and st["e2e_total_1q_ms"]["median"] > 0.0)
            else None
        )
        st["e2e_lm_write_speedup_vs_full"] = (
            float(full_med_lm / st["e2e_lm_write_total_ms"]["median"])
            if (full_med_lm and st["e2e_lm_write_total_ms"]["median"] > 0.0)
            else None
        )

    return dict(
        scope="standalone_cyclic_interleaved_e2e_1q",
        videos=list(videos),
        rounds=int(rounds),
        n_records=len(records),
        arms={a: by_arm[a] for a in design.E2E_BENCH_ARMS if a in by_arm},
        records=records,
    )


def run_standalone_e2e_bench(
    bench_vids: list[str],
    groups: dict[str, list[dict]],
    runtime,
    *,
    rounds: int = design.E2E_BENCH_ROUNDS,
) -> dict:
    """Measure standalone E2E (ViT encode + select + write + score + evict + read) & peak VRAM."""
    model, proc, sub, _ = runtime
    arm_list = list(design.E2E_BENCH_ARMS)
    n_arms = len(arm_list)
    mib = float(1024 * 1024)

    def _run_once(vid: str, arm: str) -> dict:
        items = groups[vid]
        _flush_cuda()
        c74._reset_cuda_peaks()
        t_all0 = time.perf_counter()

        t_e0 = time.perf_counter()
        feats, grid, seconds = bm.encode_video(
            [{"frame_paths": items[0]["frame_paths"]}], model, proc, sub, vision_prompt="Describe this video."
        )
        c74._cuda_sync()
        enc_ms = (time.perf_counter() - t_e0) * 1000.0

        prefix_embeds, prefix_pos_t, v_start, v_end, n, suffixes = _prepare_prefix_and_suffixes(
            vid, items, runtime, feats, grid, seconds, only_first_q=True
        )
        del feats
        # Measure write+score+slice+read peak strictly standalone (do not reset between encode & write
        # so e2e_peak_* captures the true single-request high-water mark from encode through read).
        kv_list, b_meta = _dispatch_arm_write_no_reset(runtime, prefix_embeds, prefix_pos_t, v_start, v_end, arm, n)
        suf = suffixes[0]
        _, read_ms = c76._read_suffix_from_kv_bank_k(
            runtime, kv_list, suf["suf_embeds"], suf["suf_pos_t"], suf["letters"]
        )
        c74._cuda_sync()
        total_ms = (time.perf_counter() - t_all0) * 1000.0
        pk_alloc, pk_res = c74._read_cuda_peaks_mib()
        del kv_list, prefix_embeds, suffixes
        _flush_cuda()

        lm_total = float(b_meta["select_ms"] + b_meta["write_ms"] + b_meta["score_ms"] + b_meta["slice_ms"])
        return dict(
            video_id=vid,
            arm=arm,
            visual_kv_mib=float(b_meta["visual_kv_bytes"] / mib),
            e2e_encode_ms=float(enc_ms),
            e2e_select_ms=float(b_meta["select_ms"]),
            e2e_write_ms=float(b_meta["write_ms"]),
            e2e_score_ms=float(b_meta["score_ms"]),
            e2e_slice_ms=float(b_meta["slice_ms"]),
            e2e_lm_write_total_ms=lm_total,
            e2e_read_ms=float(read_ms),
            e2e_total_1q_ms=float(total_ms),
            e2e_peak_alloc_mib=float(pk_alloc),
            e2e_peak_reserved_mib=float(pk_res),
        )

    # Untimed warmup on first video for full_kv and uniform_512_kv
    if bench_vids:
        print(f"E2E warmup on {bench_vids[0]} ...", flush=True)
        _run_once(bench_vids[0], "full_kv")
        _run_once(bench_vids[0], "uniform_512_kv")

    records: list[dict] = []
    for r in range(int(rounds)):
        offset = (r * 3) % n_arms
        ordered_arms = arm_list[offset:] + arm_list[:offset]
        print(f"E2E bench round {r + 1}/{rounds} (offset={offset})", flush=True)
        for vid in bench_vids:
            for arm in ordered_arms:
                rec = _run_once(vid, arm)
                rec["round"] = r
                records.append(rec)
    return summarize_e2e_benchmark(records, bench_vids, int(rounds))


def _dispatch_arm_write_no_reset(runtime, prefix_embeds, prefix_pos_t, v_start: int, v_end: int, arm: str, n_vis: int):
    """Same as _dispatch_arm_write, preserving the running CUDA peak stats from encode -> read."""
    orig_reset = c74._reset_cuda_peaks
    c74._reset_cuda_peaks = lambda: None
    try:
        return _dispatch_arm_write(runtime, prefix_embeds, prefix_pos_t, v_start, v_end, arm, n_vis)
    finally:
        c74._reset_cuda_peaks = orig_reset


def _load_c77_video_cases(c77_source: Path) -> dict[str, dict]:
    _, ref_cases = c74._load_cases_from_source(c77_source)
    return {str(c["video"]): c for c in ref_cases}


def compare_with_c77(out: Path, c77_ref: Path, *, strict_logits: bool = False) -> dict:
    """Align overlapping anchor arms (uniform_512_kv, kv_inflight16_slim_grid_512) vs C77."""
    ref_by_vid = _load_c77_video_cases(c77_ref)
    meta = json.loads((out / "run.json").read_bytes())

    report_arms = {}
    for arm in design.C77_OVERLAP_ARMS:
        n_rows = mask_match = pos_match = kv_match = flips = 0
        diffs: list[float] = []
        for vid in meta["targets"]:
            if vid not in ref_by_vid:
                raise ValueError(f"C77 reference missing target video {vid}")
            cur_case = json.loads((out / f"case_{vid}.json").read_bytes())
            ref_case = ref_by_vid[vid]
            cur_rows = {(str(r["question_id"]), int(r["shift"])): r for r in cur_case["rows"] if r["arm"] == arm}
            ref_rows = {(str(r["question_id"]), int(r["shift"])): r for r in ref_case["rows"] if r["arm"] == arm}
            if set(cur_rows.keys()) != set(ref_rows.keys()):
                raise ValueError(f"C77 alignment key mismatch for {vid} {arm}")
            for key, cr in cur_rows.items():
                rr = ref_rows[key]
                n_rows += 1
                if cr["mask_hash"] == rr["mask_hash"]:
                    mask_match += 1
                if cr["position_hash"] == rr["position_hash"]:
                    pos_match += 1
                if (
                    int(cr["visual_layer_tokens"]) == int(rr["visual_layer_tokens"])
                    and int(cr["visual_kv_bytes"]) == int(rr["visual_kv_bytes"])
                    and int(cr["total_kv_bytes"]) == int(rr["total_kv_bytes"])
                ):
                    kv_match += 1
                if int(cr["strict_correct"]) != int(rr["strict_correct"]) or cr["pred"] != rr["pred"]:
                    flips += 1
                diffs.append(
                    float(
                        np.max(
                            np.abs(np.asarray(cr["logits"], dtype=np.float64) - np.asarray(rr["logits"], dtype=np.float64))
                        )
                    )
                )

        max_d = float(np.max(diffs)) if diffs else 0.0
        mean_d = float(np.mean(diffs)) if diffs else 0.0
        if mask_match != n_rows or pos_match != n_rows or kv_match != n_rows:
            raise ValueError(
                f"C77 structural alignment failed for {arm}: mask={mask_match}/{n_rows}, "
                f"pos={pos_match}/{n_rows}, kv={kv_match}/{n_rows}"
            )
        if strict_logits and (max_d > 0.0 or flips > 0):
            raise ValueError(f"Strict C77 logit parity failed for {arm}: max_abs_diff={max_d}, flips={flips}")
        report_arms[arm] = dict(
            n_rows=n_rows,
            mask_hash_matches=mask_match,
            position_hash_matches=pos_match,
            kv_matches=kv_match,
            max_abs_logit_diff=max_d,
            mean_abs_logit_diff=mean_d,
            prediction_flips=flips,
        )

    return dict(
        c77_ref=str(c77_ref),
        n_videos=len(meta["targets"]),
        strict_logits=bool(strict_logits),
        arms=report_arms,
    )


def summarize(
    cases: list[dict],
    seed: int = design.SEED,
    *,
    e2e_benchmark: dict | None = None,
    is_smoke: bool = False,
) -> dict:
    """Aggregate 9-arm video-equal metrics, standalone timings/VRAM, gates, and optional E2E bench."""
    videos = sorted(c["video"] for c in cases)
    video_meta = {
        c["video"]: dict(
            duration_group=int(c.get("duration_group") or 0),
            topic_category=str(c.get("topic_category") or ""),
        )
        for c in cases
    }

    q_shift_tie = {a: defaultdict(list) for a in design.ARMS}
    q_shift_strict = {a: defaultdict(list) for a in design.ARMS}
    q_shift_argmax = {a: defaultdict(list) for a in design.ARMS}
    q_shift_margin = {a: defaultdict(list) for a in design.ARMS}
    q_shift0_tie = {a: {} for a in design.ARMS}
    q_meta: dict[tuple[str, str], dict] = {}

    vis_toks = {a: [] for a in design.ARMS}
    vis_kv_b = {a: [] for a in design.ARMS}
    tot_kv_b = {a: [] for a in design.ARMS}
    read_ms_l = {a: [] for a in design.ARMS}
    write_ms_l = {a: [] for a in design.ARMS}
    score_ms_l = {a: [] for a in design.ARMS}
    sel_ms_l = {a: [] for a in design.ARMS}
    sl_ms_l = {a: [] for a in design.ARMS}
    ev_ms_l = {a: [] for a in design.ARMS}
    min_active_grids_l = {a: [] for a in design.ARMS}
    pk_w_a = {a: [] for a in design.ARMS}
    pk_w_r = {a: [] for a in design.ARMS}
    pk_rd_a = {a: [] for a in design.ARMS}
    pk_rd_r = {a: [] for a in design.ARMS}
    enc_s_l, pk_enc_a, pk_enc_r = [], [], []
    per_layer_ref = {}

    for c in cases:
        vid = c["video"]
        ms = c.get("measured_shared", {})
        enc_s_l.append(float(ms.get("encode_s", 0.0)))
        pk_enc_a.append(float(ms.get("peak_gpu_encode_alloc_mib", 0.0)))
        pk_enc_r.append(float(ms.get("peak_gpu_encode_reserved_mib", 0.0)))

        for r in c["rows"]:
            arm = r["arm"]
            qid = str(r["question_id"])
            qk = (vid, qid)
            if qk not in q_meta:
                q_meta[qk] = dict(
                    duration_group=int(c.get("duration_group") or 0),
                    topic_category=str(c.get("topic_category") or ""),
                    question_category=str(r.get("question_category") or ""),
                    num_options=int(r.get("num_options") or len(r["logits"])),
                )
            tf = float(r["tie_fraction"])
            q_shift_tie[arm][qk].append(tf)
            q_shift_strict[arm][qk].append(int(r["strict_correct"]))
            q_shift_argmax[arm][qk].append(int(r["argmax_correct"]))
            q_shift_margin[arm][qk].append(float(r["margin"]))
            if int(r["shift"]) == 0:
                q_shift0_tie[arm][qk] = tf
            vis_toks[arm].append(int(r["visual_layer_tokens"]))
            vis_kv_b[arm].append(int(r["visual_kv_bytes"]))
            tot_kv_b[arm].append(int(r["total_kv_bytes"]))
            read_ms_l[arm].append(float(r["read_ms"]))
            pk_rd_a[arm].append(float(r.get("peak_gpu_read_alloc_mib", 0.0)))
            pk_rd_r[arm].append(float(r.get("peak_gpu_read_reserved_mib", 0.0)))

        banks = c.get("banks", {})
        for arm in design.ARMS:
            b = banks.get(arm, {})
            write_ms_l[arm].append(float(b.get("write_ms", 0.0)))
            score_ms_l[arm].append(float(b.get("score_ms", 0.0)))
            sel_ms_l[arm].append(float(b.get("select_ms", 0.0)))
            sl_ms_l[arm].append(float(b.get("slice_ms", 0.0)))
            ev_ms_l[arm].append(float(b.get("evict_ms", 0.0)))
            pk_w_a[arm].append(float(b.get("peak_gpu_write_alloc_mib", 0.0)))
            pk_w_r[arm].append(float(b.get("peak_gpu_write_reserved_mib", 0.0)))
            if "min_active_grids_covered" in b:
                min_active_grids_l[arm].append(int(b["min_active_grids_covered"]))
            if "per_layer_visual_tokens" in b and arm not in per_layer_ref:
                per_layer_ref[arm] = [int(x) for x in b["per_layer_visual_tokens"]]

    q_tie = {a: {qk: float(np.mean(vs)) for qk, vs in q_shift_tie[a].items()} for a in design.ARMS}
    q_strict = {a: {qk: float(np.mean(vs)) for qk, vs in q_shift_strict[a].items()} for a in design.ARMS}
    q_argmax = {a: {qk: float(np.mean(vs)) for qk, vs in q_shift_argmax[a].items()} for a in design.ARMS}
    q_margin = {a: {qk: float(np.mean(vs)) for qk, vs in q_shift_margin[a].items()} for a in design.ARMS}
    q_all_strict = {
        a: {qk: int(all(v == 1 for v in vs)) for qk, vs in q_shift_strict[a].items()}
        for a in design.ARMS
    }

    vid_qks: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for qk in sorted(q_meta.keys()):
        vid_qks[qk[0]].append(qk)

    video_tie: dict[tuple[str, str], float] = {}
    video_strict: dict[tuple[str, str], float] = {}
    video_argmax: dict[tuple[str, str], float] = {}
    video_margin: dict[tuple[str, str], float] = {}
    video_shift0: dict[tuple[str, str], float] = {}
    video_all_strict: dict[tuple[str, str], float] = {}
    for v in videos:
        qks = vid_qks[v]
        for a in design.ARMS:
            video_tie[(v, a)] = float(np.mean([q_tie[a][qk] for qk in qks]))
            video_strict[(v, a)] = float(np.mean([q_strict[a][qk] for qk in qks]))
            video_argmax[(v, a)] = float(np.mean([q_argmax[a][qk] for qk in qks]))
            video_margin[(v, a)] = float(np.mean([q_margin[a][qk] for qk in qks]))
            video_shift0[(v, a)] = float(np.mean([q_shift0_tie[a][qk] for qk in qks]))
            video_all_strict[(v, a)] = float(np.mean([q_all_strict[a][qk] for qk in qks]))

    enc_m, enc_med = c74._mean_median(enc_s_l)
    mib = float(1024 * 1024)
    n_questions = len(q_meta)
    accuracy = {}
    measured_per_arm = {}
    for a in design.ARMS:
        accuracy[a] = dict(
            video_equal_tie_fraction=float(np.mean([video_tie[(v, a)] for v in videos])) if videos else None,
            video_equal_strict=float(np.mean([video_strict[(v, a)] for v in videos])) if videos else None,
            video_equal_argmax=float(np.mean([video_argmax[(v, a)] for v in videos])) if videos else None,
            video_equal_shift0_tie=float(np.mean([video_shift0[(v, a)] for v in videos])) if videos else None,
            video_equal_all_shifts_strict=float(np.mean([video_all_strict[(v, a)] for v in videos])) if videos else None,
            video_equal_margin=float(np.mean([video_margin[(v, a)] for v in videos])) if videos else None,
            question_level_tie_fraction=float(np.mean(list(q_tie[a].values()))) if n_questions else None,
            question_level_strict=float(np.mean(list(q_strict[a].values()))) if n_questions else None,
            question_level_argmax=float(np.mean(list(q_argmax[a].values()))) if n_questions else None,
            question_level_all_shifts_strict=float(np.mean(list(q_all_strict[a].values()))) if n_questions else None,
            question_level_margin=float(np.mean(list(q_margin[a].values()))) if n_questions else None,
            n_questions=n_questions,
            n_question_shifts=len(vis_toks[a]),
            mean_visual_layer_tokens=float(np.mean(vis_toks[a])) if vis_toks[a] else None,
            mean_visual_kv_mib=float(np.mean(vis_kv_b[a]) / mib) if vis_kv_b[a] else None,
            mean_total_kv_mib=float(np.mean(tot_kv_b[a]) / mib) if tot_kv_b[a] else None,
            min_active_grids_covered=int(min(min_active_grids_l[a])) if min_active_grids_l[a] else None,
            per_layer_visual_tokens=per_layer_ref.get(a),
        )
        wm, wmed = c74._mean_median(write_ms_l[a])
        scm, scmed = c74._mean_median(score_ms_l[a])
        sm, smed = c74._mean_median(sel_ms_l[a])
        slm, slmed = c74._mean_median(sl_ms_l[a])
        evm, evmed = c74._mean_median(ev_ms_l[a])
        rm, rmed = c74._mean_median(read_ms_l[a])
        measured_per_arm[a] = dict(
            is_estimated=False,
            peak_mem_scope="standalone_per_arm_write",
            mean_select_ms=sm,
            median_select_ms=smed,
            mean_write_ms=wm,
            median_write_ms=wmed,
            mean_score_ms=scm,
            median_score_ms=scmed,
            mean_slice_ms=slm,
            median_slice_ms=slmed,
            mean_evict_ms=evm,
            median_evict_ms=evmed,
            mean_lm_write_total_ms=float((wm or 0.0) + (scm or 0.0) + (evm or 0.0)),
            mean_read_ms=rm,
            median_read_ms=rmed,
            max_peak_gpu_write_alloc_mib=float(np.max(pk_w_a[a])) if pk_w_a[a] else None,
            max_peak_gpu_write_reserved_mib=float(np.max(pk_w_r[a])) if pk_w_r[a] else None,
            max_peak_gpu_read_alloc_mib=float(np.max(pk_rd_a[a])) if pk_rd_a[a] else None,
            max_peak_gpu_read_reserved_mib=float(np.max(pk_rd_r[a])) if pk_rd_r[a] else None,
        )

    timing = dict(
        measured_shared=dict(
            is_estimated=False,
            mean_encode_s=enc_m,
            median_encode_s=enc_med,
            max_peak_gpu_encode_alloc_mib=float(np.max(pk_enc_a)) if pk_enc_a else None,
            max_peak_gpu_encode_reserved_mib=float(np.max(pk_enc_r)) if pk_enc_r else None,
        ),
        measured_per_arm=measured_per_arm,
    )

    def _run_pair_family(specs, holm_key: str | None = None) -> dict:
        out_map = {}
        pvals = {}
        for label, arm, ref in specs:
            comp = design.paired_video_arm_comparison(
                arm, ref, videos, video_tie, video_margin, q_tie, q_strict, q_margin,
                seed=seed, include_per_video=True,
            )
            out_map[label] = comp
            pvals[label] = comp["p_sign_flip"]
        if holm_key is not None:
            for label, hp in design.holm_adjust(pvals).items():
                out_map[label][holm_key] = hp
        return out_map

    gate1_non_inferiority = _run_pair_family(design.NON_INFERIORITY_SPECS)
    for comp in gate1_non_inferiority.values():
        comp["non_inferiority"] = design.evaluate_non_inferiority(comp, margin=design.NON_INFERIORITY_MARGIN)

    f1_matched_budget_vs_uniform = _run_pair_family(design.F1_MATCHED_BUDGET_VS_UNIFORM, "holm_p_f1")
    f2_mechanistic_ablations = _run_pair_family(design.F2_MECHANISTIC_ABLATIONS, "holm_p_f2")

    def _subgroup(key_fn, use_question_level: bool) -> dict:
        buckets: dict[str, list] = defaultdict(list)
        if use_question_level:
            for qk, qm in q_meta.items():
                buckets[str(key_fn(qm))].append(qk)
            return {
                g: dict(
                    n_questions=len(qks),
                    n_videos=len({qk[0] for qk in qks}),
                    slim12_uni_minus_u512=float(np.mean([q_tie["u512_slim12_uni"][qk] - q_tie["uniform_512_kv"][qk] for qk in qks])),
                    slim12_uni_minus_u220=float(np.mean([q_tie["u512_slim12_uni"][qk] - q_tie["uniform_220_kv"][qk] for qk in qks])),
                    slim12_uni_minus_orig=float(np.mean([q_tie["u512_slim12_uni"][qk] - q_tie["kv_inflight16_slim_grid_512"][qk] for qk in qks])),
                )
                for g, qks in sorted(buckets.items())
            }
        for v in videos:
            buckets[str(key_fn(video_meta[v]))].append(v)
        return {
            g: dict(
                n_videos=len(vs),
                slim12_uni_minus_u512=float(np.mean([video_tie[(v, "u512_slim12_uni")] - video_tie[(v, "uniform_512_kv")] for v in vs])),
                slim12_uni_minus_u220=float(np.mean([video_tie[(v, "u512_slim12_uni")] - video_tie[(v, "uniform_220_kv")] for v in vs])),
                slim12_uni_minus_orig=float(np.mean([video_tie[(v, "u512_slim12_uni")] - video_tie[(v, "kv_inflight16_slim_grid_512")] for v in vs])),
            )
            for g, vs in sorted(buckets.items())
        }

    exploratory_subgroups = dict(
        is_exploratory=True,
        by_duration_group=_subgroup(lambda m: m["duration_group"], use_question_level=False),
        by_question_category=_subgroup(lambda m: m["question_category"], use_question_level=True),
        by_num_options=_subgroup(lambda m: m["num_options"], use_question_level=True),
    )

    decision_diagnostics = design.evaluate_decision_route(
        is_smoke=is_smoke,
        gate1_non_inferiority=gate1_non_inferiority,
        f1_matched_budget_vs_uniform=f1_matched_budget_vs_uniform,
        f2_mechanistic_ablations=f2_mechanistic_ablations,
    )

    return dict(
        dataset="LongVideoBench_val_pure_visual_no_sub",
        n_videos=len(videos),
        n_questions=n_questions,
        non_inferiority_margin=design.NON_INFERIORITY_MARGIN,
        primary_metric="video_equal_tie_fraction",
        arms=list(design.ARMS),
        accuracy=accuracy,
        timing=timing,
        e2e_benchmark=e2e_benchmark,
        gate1_non_inferiority=gate1_non_inferiority,
        f1_matched_budget_vs_uniform=f1_matched_budget_vs_uniform,
        f2_mechanistic_ablations=f2_mechanistic_ablations,
        exploratory_subgroups=exploratory_subgroups,
        decision_diagnostics=decision_diagnostics,
    )


def audit(out: Path, *, c77_ref: Path | None = None, strict_c77_logits: bool = False) -> dict:
    """Offline integrity check on C78 artifacts, budgets, coverage, multisets, E2E, and C77 alignment."""
    meta = json.loads((out / "run.json").read_bytes())
    is_smoke = bool(meta.get("is_smoke", False))
    cases = []
    for vid in meta["targets"]:
        case_path = out / f"case_{vid}.json"
        if not case_path.is_file():
            raise ValueError(f"Missing case file for {vid}: {case_path}")
        case = json.loads(case_path.read_bytes())
        if case["video"] != vid:
            raise ValueError(f"Video ID mismatch: {case['video']} != {vid}")
        n_vis = int(case["n"])
        banks = case["banks"]
        if set(banks.keys()) != set(design.ARMS):
            raise ValueError(f"Bank arm set mismatch in {vid}: {sorted(banks.keys())}")

        for arm in design.ARMS:
            b = banks[arm]
            exp_sched = design.layer_budgets(arm, num_layers=design.NUM_LAYERS, n_vis=n_vis)
            plt = [int(x) for x in b["per_layer_visual_tokens"]]
            if plt != exp_sched:
                raise ValueError(f"Per-layer budget mismatch in {vid} {arm}")
            if int(b["visual_layer_tokens"]) != sum(exp_sched):
                raise ValueError(f"Total visual layer tokens mismatch in {vid} {arm}")
            if int(b["visual_kv_bytes"]) <= 0 or int(b["total_kv_bytes"]) <= int(b["visual_kv_bytes"]):
                raise ValueError(f"Invalid KV byte counts in {vid} {arm}")
            cov = [int(x) for x in b.get("per_layer_grids_covered", [])]
            exp_cov = design.expected_per_layer_grid_coverage(arm, num_layers=design.NUM_LAYERS, n_vis=n_vis)
            if cov != exp_cov:
                raise ValueError(f"Grid coverage mismatch in {vid} {arm}: got {cov}, expected {exp_cov}")

        slim_arm, flip_arm = design.SLIM_FLIP_PAIR
        if sorted(banks[slim_arm]["per_layer_visual_tokens"]) != sorted(banks[flip_arm]["per_layer_visual_tokens"]):
            raise ValueError(f"slim12_uni vs flip12_uni multiset mismatch in {vid}")

        seen_keys = set()
        q_k_map: dict[str, int] = {}
        for r in case["rows"]:
            arm = r["arm"]
            qid = str(r["question_id"])
            shift = int(r["shift"])
            k_opts = int(r["num_options"])
            vals = r["logits"]
            if len(vals) != k_opts or not np.all(np.isfinite(vals)):
                raise ValueError(f"Invalid logits in {vid} {qid} s={shift} {arm}")
            q_k_map.setdefault(qid, k_opts)
            if q_k_map[qid] != k_opts:
                raise ValueError(f"Inconsistent num_options in {vid} {qid}")
            gt = (int(r["answer_idx"]) + shift) % k_opts
            tf, sc, ac = design.credit_k(vals, gt)
            mg = design.margin_k(vals, gt)
            if (
                abs(tf - float(r["tie_fraction"])) > 1e-12
                or sc != int(r["strict_correct"])
                or ac != int(r["argmax_correct"])
                or abs(mg - float(r["margin"])) > 1e-12
            ):
                raise ValueError(f"Metric mismatch in {vid} {qid} s={shift} {arm}")
            b = banks[arm]
            if (
                int(r["visual_layer_tokens"]) != int(b["visual_layer_tokens"])
                or int(r["visual_kv_bytes"]) != int(b["visual_kv_bytes"])
                or int(r["total_kv_bytes"]) != int(b["total_kv_bytes"])
            ):
                raise ValueError(f"Row vs bank KV mismatch in {vid} {qid} {arm}")
            key = (qid, shift, arm)
            if key in seen_keys:
                raise ValueError(f"Duplicate row key in {vid}: {key}")
            seen_keys.add(key)

        expected_rows = sum(q_k_map.values()) * len(design.ARMS)
        if len(case["rows"]) != expected_rows:
            raise ValueError(f"Row count mismatch in {vid}: {len(case['rows'])} != {expected_rows}")
        cases.append(case)

    e2e_path = out / "e2e_benchmark.json"
    e2e_bench = None
    if e2e_path.is_file():
        saved_e2e = json.loads(e2e_path.read_bytes())
        recomp_e2e = summarize_e2e_benchmark(saved_e2e["records"], saved_e2e["videos"], saved_e2e["rounds"])
        if saved_e2e != recomp_e2e:
            raise ValueError("Audit e2e_benchmark.json mismatch")
        e2e_bench = saved_e2e

    summary = summarize(cases, e2e_benchmark=e2e_bench, is_smoke=is_smoke)
    saved = out / "summary.json"
    if saved.is_file() and json.loads(saved.read_bytes()) != summary:
        raise ValueError("Audit summary.json mismatch")

    if c77_ref is not None:
        alignment = compare_with_c77(out, c77_ref, strict_logits=strict_c77_logits)
        align_path = out / "c77_alignment.json"
        if align_path.is_file():
            saved_align = json.loads(align_path.read_bytes())
            saved_cmp = {k: v for k, v in saved_align.items() if k not in ("strict_logits", "c77_ref")}
            recomp_cmp = {k: v for k, v in alignment.items() if k not in ("strict_logits", "c77_ref")}
            if saved_cmp != recomp_cmp:
                raise ValueError("Audit c77_alignment.json mismatch")
        else:
            _save_json(align_path, alignment)
    return summary


def run(
    out: Path,
    manifest_path: Path,
    *,
    smoke_videos: int | None = None,
    e2e_videos: int = design.E2E_BENCH_VIDEOS,
    e2e_rounds: int = design.E2E_BENCH_ROUNDS,
    continue_on_error: bool = False,
    c77_ref: Path | None = None,
    strict_c77_logits: bool = False,
) -> dict:
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    groups, manifest_sha = data76.load_frozen_manifest(manifest_path, require_frames=True)
    targets = sorted(groups.keys())
    is_smoke = False
    if smoke_videos is not None and smoke_videos > 0:
        targets = targets[: int(smoke_videos)]
        is_smoke = True
    out.mkdir(parents=True, exist_ok=True)

    targets_dg = {vid: int(groups[vid][0]["duration_group"]) for vid in targets}
    bench_vids = design.select_e2e_bench_videos(targets_dg, n_videos=min(int(e2e_videos), len(targets)), seed=design.SEED)

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(design.SEED)
    model_path = os.getenv("MODEL_PATH", "/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(
        status="smoke" if is_smoke else "formal_longvideobench_c78",
        is_smoke=is_smoke,
        targets=targets,
        n_videos=len(targets),
        e2e_bench_videos=bench_vids,
        e2e_bench_rounds=int(e2e_rounds),
        manifest_path=str(manifest_path),
        manifest_sha256=manifest_sha,
        non_inferiority_margin=design.NON_INFERIORITY_MARGIN,
        arms=list(design.ARMS),
        schedules={arm: design.layer_budgets(arm) for arm in design.ARMS},
        model=model_path,
        commit=os.environ["C78_COMMIT"],
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        numpy=np.__version__,
    )
    config = out / "run.json"
    if config.is_file() and json.loads(config.read_bytes()) != meta:
        raise ValueError("Resume config changed; use a separate output directory")
    _save_json(config, meta)

    proc = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    sub = bm.base._resolve_qwen_vl_submodules(model)
    encoded_opts = {k: proc.tokenizer.encode(k, add_special_tokens=False) for k in design.ALL_LETTERS}
    if any(len(v) != 1 for v in encoded_opts.values()) or len({v[0] for v in encoded_opts.values()}) != 5:
        raise ValueError(f"Invalid single-token option IDs for A..E: {encoded_opts}")
    option_ids = {k: int(v[0]) for k, v in encoded_opts.items()}
    runtime = (model, proc, sub, option_ids)

    cases = []
    failed_path = out / "failed_eval_videos.json"
    failed_eval = json.loads(failed_path.read_bytes()) if failed_path.is_file() else {}
    t_start = time.perf_counter()

    with torch.inference_mode():
        for i, vid in enumerate(targets, 1):
            case_path = out / f"case_{vid}.json"
            if case_path.is_file():
                print(f"[{i}/{len(targets)}] resume {vid}", flush=True)
                cases.append(json.loads(case_path.read_bytes()))
                continue
            print(f"[{i}/{len(targets)}] eval {vid} (dg={groups[vid][0]['duration_group']}, q={len(groups[vid])})", flush=True)
            t_v = time.perf_counter()
            try:
                case = evaluate_video(vid, groups[vid], runtime)
                _save_json(case_path, case)
                cases.append(case)
                dt = time.perf_counter() - t_v
                elapsed = time.perf_counter() - t_start
                print(
                    f"  done {vid} in {dt:.1f}s (elapsed {elapsed/60:.1f}m, "
                    f"u512_slim_w={case['banks']['u512_slim12_uni']['write_ms']:.1f}ms, "
                    f"orig_slim_w={case['banks']['kv_inflight16_slim_grid_512']['write_ms']:.1f}ms)",
                    flush=True,
                )
            except Exception as exc:
                if not continue_on_error:
                    raise
                failed_eval[vid] = f"{type(exc).__name__}: {exc}"
                _save_json(failed_path, failed_eval)
                print(f"  [ERROR] {vid}: {type(exc).__name__}: {exc}", flush=True)

        e2e_path = out / "e2e_benchmark.json"
        if e2e_path.is_file():
            e2e_bench = json.loads(e2e_path.read_bytes())
        elif bench_vids and e2e_rounds > 0:
            e2e_bench = run_standalone_e2e_bench(bench_vids, groups, runtime, rounds=int(e2e_rounds))
            _save_json(e2e_path, e2e_bench)
        else:
            e2e_bench = None

    summary = summarize(cases, e2e_benchmark=e2e_bench, is_smoke=is_smoke)
    _save_json(out / "summary.json", summary)
    if c77_ref is not None:
        alignment = compare_with_c77(out, c77_ref, strict_logits=strict_c77_logits)
        _save_json(out / "c77_alignment.json", alignment)

    print("C78 DONE" + (" (SMOKE)" if is_smoke else ""), flush=True)
    ref_tf = summary["accuracy"]["uniform_512_kv"]["video_equal_tie_fraction"]
    for arm in design.ARMS:
        st = summary["accuracy"][arm]
        tm = summary["timing"]["measured_per_arm"][arm]
        d_pp = (st["video_equal_tie_fraction"] - ref_tf) * 100.0
        print(
            f"  {arm:28s}: ve_tie={st['video_equal_tie_fraction']:.4f} ({d_pp:+6.2f}pp) "
            f"vkv={st['mean_visual_kv_mib']:5.2f}MiB lm_w={tm['mean_lm_write_total_ms']:6.1f}ms "
            f"pk_w={tm['max_peak_gpu_write_alloc_mib']:7.0f}MiB",
            flush=True,
        )
    dd = summary["decision_diagnostics"]
    print(f"ROUTE: {dd['route']} | {dd['next_action']}", flush=True)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="C78 Uniform-512+Slim12 Pareto gate & E2E benchmark")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--smoke-videos", type=int, default=0)
    parser.add_argument("--e2e-videos", type=int, default=design.E2E_BENCH_VIDEOS)
    parser.add_argument("--e2e-rounds", type=int, default=design.E2E_BENCH_ROUNDS)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--c77-ref", type=Path, default=None)
    parser.add_argument("--strict-c77-logits", action="store_true")
    args = parser.parse_args(argv)
    if args.audit:
        audit(args.out_dir, c77_ref=args.c77_ref, strict_c77_logits=args.strict_c77_logits)
        print("C78 audit verified")
    else:
        if args.manifest is None:
            raise ValueError("--manifest is required for evaluation runs")
        run(
            args.out_dir,
            args.manifest,
            smoke_videos=args.smoke_videos if args.smoke_videos > 0 else None,
            e2e_videos=args.e2e_videos,
            e2e_rounds=args.e2e_rounds,
            continue_on_error=args.continue_on_error,
            c77_ref=args.c77_ref,
            strict_c77_logits=args.strict_c77_logits,
        )


if __name__ == "__main__":
    main()
