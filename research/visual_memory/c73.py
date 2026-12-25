"""C73: query-agnostic KV memory compression & phase-aware layer allocation (B=512 eq.)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from research.visual_memory import (
    c31_benchmark as bm,
    c31_data as data31,
    c55,
    c57,
    c64,
    c70,
    c73_design as design,
    eval_videomemcomp as vmc,
)
from research.visual_memory.cloud_vlm import _build_4d_causal_mask_torch


def _save_json(path: Path, payload) -> None:
    c55._save_json(path, payload)


def _layer_mask_hash(per_layer_indices: list[np.ndarray]) -> str:
    h = hashlib.sha256()
    for l_idx, idx in enumerate(per_layer_indices):
        arr = np.asarray(idx, dtype=np.int64)
        h.update(f"L{l_idx}:{len(arr)}:".encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def _extract_vend_saliency(
    layer,
    h_last,
    k_layer,
    v_layer,
    p_pos_emb,
    v_start: int,
    v_end: int,
    mrope_section,
    lm_cfg,
) -> np.ndarray:
    """Score visual tokens via <|vision_end|> post-mRoPE attention mass * mean ||V||_2."""
    import torch

    norm_fn = getattr(layer, "input_layernorm", None)
    hs = norm_fn(h_last) if norm_fn is not None else h_last
    attn_mod = layer.self_attn
    q_last = attn_mod.q_proj(hs)
    num_kv_heads = int(k_layer.shape[1])
    head_dim = int(k_layer.shape[3])
    num_heads = int(q_last.shape[-1]) // head_dim
    if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        raise ValueError(f"Invalid attention dims: H={num_heads}, H_kv={num_kv_heads}, D={head_dim}")

    q_h = q_last.view(1, 1, num_heads, head_dim).transpose(1, 2)
    if p_pos_emb is not None:
        cos, sin = p_pos_emb
        q_h = vmc._apply_mrope_q(q_h, cos[..., -1:, :], sin[..., -1:, :], mrope_section)
    k_rep = vmc._repeat_kv(k_layer, num_heads // num_kv_heads)
    logits = torch.matmul(q_h.float(), k_rep.float().transpose(-1, -2)) / math.sqrt(float(head_dim))
    probs = torch.softmax(logits, dim=-1)
    attn_vis = probs[0, :, 0, v_start:v_end].mean(dim=0)
    v_norm = torch.linalg.norm(v_layer[0, :, v_start:v_end, :].float(), dim=-1).mean(dim=0)
    sal = (attn_vis * v_norm).clamp(min=0.0).detach().cpu().numpy().astype(np.float64)
    return sal


def _slice_layer_kv(k_layer, v_layer, v_start: int, v_end: int, vis_idx: np.ndarray):
    """Keep wrapper tokens [0..v_start-1, v_end] and selected visual tokens [v_start + vis_idx]."""
    import torch

    idx_arr = np.asarray(vis_idx, dtype=np.int64)
    parts = [np.arange(v_start, dtype=np.int64)]
    if len(idx_arr) > 0:
        parts.append(v_start + idx_arr)
    parts.append(np.array([v_end], dtype=np.int64))
    keep_idx = np.concatenate(parts)
    keep_t = torch.as_tensor(keep_idx, device=k_layer.device, dtype=torch.long)
    return k_layer.index_select(2, keep_t).contiguous(), v_layer.index_select(2, keep_t).contiguous()


def _kv_stats(kv_list, v_start: int) -> tuple[int, int, int]:
    """Return exact (visual_layer_tokens, visual_kv_bytes, total_kv_bytes) from KV bank."""
    wrapper_tokens = int(v_start) + 1
    vis_layer_toks = 0
    vis_bytes = 0
    tot_bytes = 0
    for k_l, v_l in kv_list:
        seq_len = int(k_l.shape[2])
        vis_tok = seq_len - wrapper_tokens
        if vis_tok < 0:
            raise ValueError(f"Layer KV length {seq_len} smaller than wrapper {wrapper_tokens}")
        k_tok_bytes = int(k_l.shape[1] * k_l.shape[3] * k_l.element_size())
        v_tok_bytes = int(v_l.shape[1] * v_l.shape[3] * v_l.element_size())
        per_tok_bytes = k_tok_bytes + v_tok_bytes
        vis_layer_toks += vis_tok
        vis_bytes += vis_tok * per_tok_bytes
        tot_bytes += seq_len * per_tok_bytes
    return vis_layer_toks, vis_bytes, tot_bytes


def _write_l0_prefix_kv(
    runtime,
    prefix_embeds,
    prefix_pos_t,
    v_start: int,
    v_end: int,
    vis_idx: np.ndarray,
):
    """Run 28-layer query-agnostic prefix write over L0-selected visual tokens + wrapper tokens."""
    import torch

    _, _, sub, _ = runtime
    lm = sub["language_model"]
    lm_cfg = getattr(lm, "config", None)
    rotary_emb = getattr(lm, "rotary_emb", None)
    device = prefix_embeds.device

    parts = [np.arange(v_start, dtype=np.int64)]
    if len(vis_idx) > 0:
        parts.append(v_start + np.asarray(vis_idx, dtype=np.int64))
    parts.append(np.array([v_end], dtype=np.int64))
    keep_t = torch.as_tensor(np.concatenate(parts), device=device, dtype=torch.long)

    p_embeds = prefix_embeds.index_select(1, keep_t)
    p_pos = prefix_pos_t.index_select(2, keep_t)
    p_pos_emb = rotary_emb(p_embeds, p_pos) if rotary_emb is not None else None
    p_len = int(p_embeds.shape[1])
    p_cpos = torch.arange(p_len, device=device, dtype=torch.long)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cache = vmc._cache_create(lm_cfg)
    h = p_embeds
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
    torch.cuda.synchronize()
    write_ms = (time.perf_counter() - t0) * 1000.0

    kv_list = []
    for l_idx in range(len(lm.layers)):
        k_l, v_l = vmc._cache_get_layer_kv(cache, l_idx)
        kv_list.append((k_l.detach().contiguous(), v_l.detach().contiguous()))
    del cache
    vis_toks, vis_bytes, tot_bytes = _kv_stats(kv_list, v_start)
    return kv_list, float(write_ms), vis_toks, vis_bytes, tot_bytes


def _write_full_prefix_and_banks(
    runtime,
    prefix_embeds,
    prefix_pos_t,
    v_start: int,
    v_end: int,
    n_vis: int,
    stc_idx: np.ndarray,
    vid: str,
) -> dict[str, dict]:
    """Run one query-agnostic full prefix write + wrapper branch after L16 and slice 10 KV banks."""
    import torch

    _, _, sub, _ = runtime
    lm = sub["language_model"]
    lm_cfg = getattr(lm, "config", None)
    num_layers = len(lm.layers)
    mrope_section = vmc._resolve_mrope_section(lm_cfg)
    rotary_emb = getattr(lm, "rotary_emb", None)
    device = prefix_embeds.device

    p_len = int(prefix_embeds.shape[1])
    p_pos_emb = rotary_emb(prefix_embeds, prefix_pos_t) if rotary_emb is not None else None
    p_cpos = torch.arange(p_len, device=device, dtype=torch.long)

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    full_cache = vmc._cache_create(lm_cfg)
    saliencies: list[np.ndarray] = []
    full_write_ms = 0.0
    score_ms = 0.0
    write_l16_ms = 0.0
    wrap_l17_27_ms = 0.0
    h_wrap_after16 = None
    wrap_pos_emb = None
    wrap_cache = None

    h = prefix_embeds
    for l_idx, layer in enumerate(lm.layers):
        h_last = h[:, -1:, :].clone()
        t_layer = now()
        h = vmc.VideoMemCompEngine._call_decoder_layer(
            layer,
            h,
            attention_mask=None,
            past_key_values=full_cache,
            position_embeddings=p_pos_emb,
            cache_position=p_cpos,
            use_cache=True,
        )
        full_write_ms += (now() - t_layer) * 1000.0

        t_sc = now()
        k_l, v_l = vmc._cache_get_layer_kv(full_cache, l_idx)
        saliencies.append(
            _extract_vend_saliency(
                layer, h_last, k_l, v_l, p_pos_emb, v_start, v_end, mrope_section, lm_cfg
            )
        )
        score_ms += (now() - t_sc) * 1000.0

        if l_idx == 16 and num_layers > 17:
            write_l16_ms = full_write_ms
            wrapper_keep_t = torch.zeros(p_len, device=device, dtype=torch.bool)
            wrapper_keep_t[:v_start] = True
            wrapper_keep_t[v_end] = True
            h_wrap_after16 = h[:, wrapper_keep_t, :].clone()
            wrap_pos_emb = c70._slice_pos_emb(p_pos_emb, wrapper_keep_t)
            wrap_cpos = torch.arange(v_start + 1, device=device, dtype=torch.long)
            wrap_cache = vmc._cache_create(lm_cfg)
            tw = now()
            h_w = h_wrap_after16
            for w_idx in range(17, num_layers):
                h_w = vmc.VideoMemCompEngine._call_decoder_layer(
                    lm.layers[w_idx],
                    h_w,
                    attention_mask=None,
                    past_key_values=wrap_cache,
                    position_embeddings=wrap_pos_emb,
                    cache_position=wrap_cpos,
                    use_cache=True,
                )
            wrap_l17_27_ms = (now() - tw) * 1000.0

    # Extract detached full KV list once for slicing across banks.
    full_kv_list = []
    for l_idx in range(num_layers):
        k_l, v_l = vmc._cache_get_layer_kv(full_cache, l_idx)
        full_kv_list.append((k_l.detach().contiguous(), v_l.detach().contiguous()))
    del full_cache

    wrap_kv_tail = {}
    if wrap_cache is not None:
        for w_idx in range(17, num_layers):
            kw, vw = vmc._cache_get_layer_kv(wrap_cache, w_idx)
            wrap_kv_tail[w_idx] = (kw.detach().contiguous(), vw.detach().contiguous())
        del wrap_cache

    b_uni = design.layer_budgets("uniform", num_layers=num_layers, base_budget=design.BUDGET, n_vis=n_vis)
    b_pyr = design.layer_budgets("pyramid", num_layers=num_layers, base_budget=design.BUDGET, n_vis=n_vis)
    b_t16 = design.layer_budgets("trunc16", num_layers=num_layers, base_budget=design.BUDGET, n_vis=n_vis)
    b_band = design.layer_budgets("band", num_layers=num_layers, base_budget=design.BUDGET, n_vis=n_vis)
    empty_idx = np.empty(0, dtype=np.int64)
    full_idx = np.arange(n_vis, dtype=np.int64)

    def _build_sliced_bank(per_layer_idx: list[np.ndarray], override_tail=None):
        kv_list = []
        for l_idx in range(num_layers):
            if override_tail is not None and l_idx in override_tail:
                kv_list.append(override_tail[l_idx])
            else:
                k_l, v_l = full_kv_list[l_idx]
                if len(per_layer_idx[l_idx]) == n_vis:
                    kv_list.append((k_l, v_l))
                else:
                    kv_list.append(_slice_layer_kv(k_l, v_l, v_start, v_end, per_layer_idx[l_idx]))
        vis_toks, vis_bytes, tot_bytes = _kv_stats(kv_list, v_start)
        return kv_list, _layer_mask_hash(per_layer_idx), vis_toks, vis_bytes, tot_bytes

    t_ev = now()
    idx_blind = [empty_idx for _ in range(num_layers)]
    idx_rand = [
        design.select_random_indices(n_vis, b_uni[l], key=f"{vid}:L{l}", seed=design.SEED)
        for l in range(num_layers)
    ]
    idx_stc = [stc_idx for _ in range(num_layers)]
    idx_attn = [design.select_global_topk(saliencies[l], b_uni[l]) for l in range(num_layers)]
    idx_grid = [design.select_grid_balanced(saliencies[l], b_uni[l]) for l in range(num_layers)]
    idx_pyr = [design.select_grid_balanced(saliencies[l], b_pyr[l]) for l in range(num_layers)]
    idx_t16 = [design.select_grid_balanced(saliencies[l], b_t16[l]) for l in range(num_layers)]
    idx_band = [design.select_grid_balanced(saliencies[l], b_band[l]) for l in range(num_layers)]

    banks = {}
    full_toks, full_vbytes, full_tbytes = _kv_stats(full_kv_list, v_start)
    banks["full_kv"] = dict(
        kv_list=full_kv_list,
        mask_hash=_layer_mask_hash([full_idx for _ in range(num_layers)]),
        visual_layer_tokens=full_toks,
        visual_kv_bytes=full_vbytes,
        total_kv_bytes=full_tbytes,
        write_ms=float(full_write_ms),
        score_ms=0.0,
    )

    evict_specs = [
        ("kv_blind_B0", idx_blind, None, float(full_write_ms), 0.0),
        ("kv_uni_rand_512", idx_rand, None, float(full_write_ms), 0.0),
        ("kv_uni_stc_512", idx_stc, None, float(full_write_ms), 0.0),
        ("kv_uni_attn_512", idx_attn, None, float(full_write_ms), float(score_ms)),
        ("kv_uni_grid_512", idx_grid, None, float(full_write_ms), float(score_ms)),
        ("kv_pyramid_grid_512", idx_pyr, None, float(full_write_ms), float(score_ms)),
        ("kv_trunc16_grid_512", idx_t16, None, float(full_write_ms), float(score_ms)),
        (
            "kv_inflight16_grid_512",
            idx_t16,
            wrap_kv_tail if wrap_kv_tail else None,
            float(write_l16_ms + wrap_l17_27_ms) if wrap_kv_tail else float(full_write_ms),
            float(score_ms),
        ),
        ("kv_band_grid_512", idx_band, None, float(full_write_ms), float(score_ms)),
    ]
    for arm, idxs, override, w_ms, sc_ms in evict_specs:
        kv_list, mh, vt, vb, tb = _build_sliced_bank(idxs, override_tail=override)
        banks[arm] = dict(
            kv_list=kv_list,
            mask_hash=mh,
            visual_layer_tokens=vt,
            visual_kv_bytes=vb,
            total_kv_bytes=tb,
            write_ms=w_ms,
            score_ms=sc_ms,
        )
    evict_ms = (now() - t_ev) * 1000.0
    for arm in banks:
        banks[arm]["evict_ms"] = float(evict_ms) if arm != "full_kv" else 0.0
    return banks


def _read_suffix_from_kv_bank(runtime, kv_list, suffix_embeds, suffix_pos_t) -> tuple[list[float], float]:
    """Read question+options suffix logits against a non-mutated per-layer KV bank."""
    import torch

    _, _, sub, option_ids = runtime
    lm = sub["language_model"]
    lm_cfg = getattr(lm, "config", None)
    rotary_emb = getattr(lm, "rotary_emb", None)
    norm_fn = getattr(lm, "norm", None)
    lm_head = sub["lm_head"]
    device = suffix_embeds.device
    q_len = int(suffix_embeds.shape[1])
    opt_ids_t = torch.as_tensor([option_ids[k] for k in bm.LETTERS], device=device, dtype=torch.long)
    orig_lens = [int(k_l.shape[2]) for k_l, _ in kv_list]

    has_cuda = bool(torch.cuda.is_available())
    if has_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    pos_emb = rotary_emb(suffix_embeds, suffix_pos_t) if rotary_emb is not None else None
    h = suffix_embeds
    for l_idx, layer in enumerate(lm.layers):
        k_l, v_l = kv_list[l_idx]
        past_len = int(k_l.shape[2])
        layer_cache = vmc._cache_create(lm_cfg)
        layer_cache.update(k_l, v_l, layer_idx=l_idx)
        attn_mask = _build_4d_causal_mask_torch(q_len, past_len + q_len, h.dtype, device)
        cpos = torch.arange(past_len, past_len + q_len, device=device, dtype=torch.long)
        h = vmc.VideoMemCompEngine._call_decoder_layer(
            layer,
            h,
            attention_mask=attn_mask,
            past_key_values=layer_cache,
            position_embeddings=pos_emb,
            cache_position=cpos,
            use_cache=True,
        )
        del layer_cache

    if norm_fn is not None:
        h = norm_fn(h)
    last_logits = lm_head(h[:, -1, :]).float()[0]
    vals = [float(x) for x in last_logits.index_select(0, opt_ids_t).detach().cpu().tolist()]
    if has_cuda:
        torch.cuda.synchronize()
    read_ms = (time.perf_counter() - t0) * 1000.0

    for l_idx, (k_l, _) in enumerate(kv_list):
        if int(k_l.shape[2]) != orig_lens[l_idx]:
            raise RuntimeError(f"KV bank mutated at layer {l_idx}: {orig_lens[l_idx]} -> {int(k_l.shape[2])}")
    return vals, float(read_ms)


def evaluate_video(vid: str, items: list[dict], runtime) -> dict:
    """Evaluate all 14 C73 arms on one 512-frame Video-MME dev32 video."""
    import torch

    model, proc, sub, option_ids = runtime
    num_layers = len(sub["language_model"].layers)

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    t0 = now()
    feats, grid, seconds = bm.encode_video(
        [{"frame_paths": items[0]["frame_paths"]}], model, proc, sub, vision_prompt="Describe this video."
    )
    encode_s = now() - t0
    n = len(feats)
    width = n // design.NUM_GRIDS
    if int(grid[0, 0]) != design.NUM_GRIDS or n % design.NUM_GRIDS or width < 50:
        raise ValueError(f"Unexpected 512-frame layout: {vid} {grid} {n}")

    tp = now()
    stc_idx = bm.select(feats, grid, "stc_gaussian", design.BUDGET)
    uni_idx = bm.select(feats, grid, "uniform", design.BUDGET)
    plan_s = now() - tp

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

    # Query-agnostic L0 pre-compressed KV writes
    stc_kv_list, stc_w_ms, stc_vt, stc_vb, stc_tb = _write_l0_prefix_kv(
        runtime, prefix_embeds, prefix_pos_t, v_start, v_end, stc_idx
    )
    uni_kv_list, uni_w_ms, uni_vt, uni_vb, uni_tb = _write_l0_prefix_kv(
        runtime, prefix_embeds, prefix_pos_t, v_start, v_end, uni_idx
    )

    # Single query-agnostic full write + saliency + 9 post-write KV banks
    banks = _write_full_prefix_and_banks(
        runtime, prefix_embeds, prefix_pos_t, v_start, v_end, n, stc_idx, vid
    )
    banks["stc_512_kv"] = dict(
        kv_list=stc_kv_list,
        mask_hash=_layer_mask_hash([stc_idx for _ in range(num_layers)]),
        visual_layer_tokens=stc_vt,
        visual_kv_bytes=stc_vb,
        total_kv_bytes=stc_tb,
        write_ms=stc_w_ms,
        score_ms=0.0,
        evict_ms=0.0,
    )
    banks["uniform_512_kv"] = dict(
        kv_list=uni_kv_list,
        mask_hash=_layer_mask_hash([uni_idx for _ in range(num_layers)]),
        visual_layer_tokens=uni_vt,
        visual_kv_bytes=uni_vb,
        total_kv_bytes=uni_tb,
        write_ms=uni_w_ms,
        score_ms=0.0,
        evict_ms=0.0,
    )

    kv_arm_order = [a for a in design.ARMS if a not in ("full", "stc_512")]
    full_sp_hash = _layer_mask_hash([np.arange(n, dtype=np.int64) for _ in range(num_layers)])
    stc_sp_hash = _layer_mask_hash([stc_idx for _ in range(num_layers)])
    stc_feats = feats.index_select(0, torch.as_tensor(stc_idx, device=feats.device))

    def _make_row(
        qid, shift, arm, answer, vals, gt, vis_toks, vis_bytes, tot_bytes, mh, w_ms, sc_ms, r_ms, lm_1q, lm_3q, pos_h
    ):
        arr = np.asarray(vals, dtype=float)
        tf, sc, ac = design.credit(vals, gt)
        margin = float(arr[gt] - np.delete(arr, gt).max())
        return dict(
            video_id=vid,
            question_id=qid,
            shift=shift,
            arm=arm,
            answer=answer,
            visual_layer_tokens=int(vis_toks),
            visual_kv_bytes=int(vis_bytes),
            total_kv_bytes=int(tot_bytes),
            mask_hash=mh,
            logits=vals,
            margin=margin,
            pred=bm.LETTERS[(int(arr.argmax()) - shift) % 4],
            tie_fraction=tf,
            strict_correct=sc,
            argmax_correct=ac,
            write_ms=float(w_ms),
            score_ms=float(sc_ms),
            read_ms=float(r_ms),
            lm_1q_ms=float(lm_1q),
            lm_3q_ms=float(lm_3q),
            position_hash=pos_h,
        )

    rows = []
    for q_idx, item in enumerate(items):
        qid = str(item["question_id"])
        for perm in bm.base.build_cyclic_option_permutations(item["options"], item["answer"]):
            shift = int(perm["shift"])
            ids = bm.base._build_prompt_ids_from_video_meta(
                processor=proc,
                tokenizer=proc.tokenizer,
                video_tid=tid,
                prompt_text=bm.base.build_mcqa_prompt(item["question"], perm["options"]),
                total_vis=n,
                device=feats.device,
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

            gt = (bm.LETTERS.index(item["answer"]) + shift) % 4
            pos_hash = c55.digest(pos.tobytes())

            # Single-pass parity anchors
            logits_full, full_ms = bm.base._run_lm_prefill_with_vis_embeds(
                submods=sub,
                input_ids=ids,
                video_tid=tid,
                vis_embeds=feats,
                keep_mask=torch.ones_like(ids[0], dtype=torch.bool),
                position_ids=torch.as_tensor(pos, device=ids.device),
                compact_pos=False,
                option_token_ids=option_ids,
            )
            vals_full = [float(logits_full[k]) for k in bm.LETTERS]
            rows.append(
                _make_row(
                    qid, shift, "full", item["answer"], vals_full, gt,
                    n * num_layers, 0, 0, full_sp_hash,
                    0.0, 0.0, float(full_ms), float(full_ms), float(full_ms), pos_hash,
                )
            )

            keep_stc = ~vis
            keep_stc[np.flatnonzero(vis)[stc_idx]] = True
            packed_stc = ids[:, torch.as_tensor(keep_stc, device=ids.device)]
            packed_stc_pos = pos[:, :, keep_stc].copy()
            logits_stc, stc_ms = bm.base._run_lm_prefill_with_vis_embeds(
                submods=sub,
                input_ids=packed_stc,
                video_tid=tid,
                vis_embeds=stc_feats,
                keep_mask=torch.ones_like(packed_stc[0], dtype=torch.bool),
                position_ids=torch.as_tensor(packed_stc_pos, device=ids.device),
                compact_pos=False,
                option_token_ids=option_ids,
            )
            vals_stc = [float(logits_stc[k]) for k in bm.LETTERS]
            rows.append(
                _make_row(
                    qid, shift, "stc_512", item["answer"], vals_stc, gt,
                    len(stc_idx) * num_layers, 0, 0, stc_sp_hash,
                    0.0, 0.0, float(stc_ms), float(stc_ms), float(stc_ms),
                    c55.digest(packed_stc_pos.tobytes()),
                )
            )

            # Query-agnostic KV reads
            suf_ids = ids[:, v_end + 1 :]
            suf_embeds = sub["embed_tokens"](suf_ids)
            suf_pos_t = torch.as_tensor(pos[:, :, v_end + 1 :], device=ids.device, dtype=torch.long)

            vals_by_kv = {}
            for arm in kv_arm_order:
                bank = banks[arm]
                vals, read_ms = _read_suffix_from_kv_bank(runtime, bank["kv_list"], suf_embeds, suf_pos_t)
                vals_by_kv[arm] = vals
                w_ms = float(bank["write_ms"])
                sc_ms = float(bank["score_ms"])
                lm_1q = w_ms + sc_ms + read_ms
                lm_3q = (w_ms + sc_ms) / 3.0 + read_ms
                rows.append(
                    _make_row(
                        qid, shift, arm, item["answer"], vals, gt,
                        bank["visual_layer_tokens"], bank["visual_kv_bytes"], bank["total_kv_bytes"],
                        bank["mask_hash"], w_ms, sc_ms, read_ms, lm_1q, lm_3q, pos_hash,
                    )
                )

            # Fail-fast parity guard on first question/shift of each video
            if q_idx == 0 and shift == 0:
                df = float(np.max(np.abs(np.asarray(vals_full) - np.asarray(vals_by_kv["full_kv"]))))
                ds = float(np.max(np.abs(np.asarray(vals_stc) - np.asarray(vals_by_kv["stc_512_kv"]))))
                if df > 1.0 or ds > 1.0:
                    raise RuntimeError(
                        f"KV parity check failed on {vid}: max|full-full_kv|={df:.4f}, max|stc-stc_kv|={ds:.4f}"
                    )

    banks_meta = {
        arm: {k: v for k, v in bank.items() if k != "kv_list"}
        for arm, bank in banks.items()
    }
    banks.clear()
    return dict(
        video=vid,
        grid=grid.tolist(),
        n=n,
        v_start=v_start,
        v_end=v_end,
        encode_s=float(encode_s),
        plan_s=float(plan_s),
        banks=banks_meta,
        rows=rows,
    )


def summarize(cases: list[dict], seed: int = design.SEED) -> dict:
    """Aggregate accuracy, KV memory, amortized latency, and Holm-adjusted paired tests."""
    by_video_arm = {}
    tie_vals = {arm: [] for arm in design.ARMS}
    strict_vals = {arm: [] for arm in design.ARMS}
    argmax_vals = {arm: [] for arm in design.ARMS}
    shift0_tie = {arm: [] for arm in design.ARMS}
    margins = {arm: [] for arm in design.ARMS}
    vis_toks = {arm: [] for arm in design.ARMS}
    vis_kv_b = {arm: [] for arm in design.ARMS}
    tot_kv_b = {arm: [] for arm in design.ARMS}
    w_ms_l = {arm: [] for arm in design.ARMS}
    sc_ms_l = {arm: [] for arm in design.ARMS}
    r_ms_l = {arm: [] for arm in design.ARMS}
    lm1_l = {arm: [] for arm in design.ARMS}
    lm3_l = {arm: [] for arm in design.ARMS}
    q_tie = {arm: {} for arm in design.ARMS}
    q_strict = {arm: {} for arm in design.ARMS}
    margins_by_q = {arm: {} for arm in design.ARMS}

    enc_times = []
    plan_times = []
    for case in cases:
        vid = case["video"]
        if "encode_s" in case:
            enc_times.append(float(case["encode_s"]))
        if "plan_s" in case:
            plan_times.append(float(case["plan_s"]))
        for r in case["rows"]:
            arm = r["arm"]
            if arm not in tie_vals:
                raise ValueError(f"Unknown arm {arm}")
            tf = float(r["tie_fraction"])
            sc = int(r["strict_correct"])
            ac = int(r["argmax_correct"])
            tie_vals[arm].append(tf)
            strict_vals[arm].append(sc)
            argmax_vals[arm].append(ac)
            if int(r["shift"]) == 0:
                shift0_tie[arm].append(tf)
            margins[arm].append(float(r["margin"]))
            vis_toks[arm].append(int(r["visual_layer_tokens"]))
            vis_kv_b[arm].append(int(r["visual_kv_bytes"]))
            tot_kv_b[arm].append(int(r["total_kv_bytes"]))
            w_ms_l[arm].append(float(r["write_ms"]))
            sc_ms_l[arm].append(float(r["score_ms"]))
            r_ms_l[arm].append(float(r["read_ms"]))
            lm1_l[arm].append(float(r["lm_1q_ms"]))
            lm3_l[arm].append(float(r["lm_3q_ms"]))
            by_video_arm.setdefault((vid, arm), []).append(tf)
            qk = (vid, r["question_id"])
            q_tie[arm].setdefault(qk, []).append(tf)
            q_strict[arm].setdefault(qk, []).append(sc)
            margins_by_q[arm].setdefault(qk, []).append(float(r["margin"]))

    mib = float(1024 * 1024)
    videos = sorted({c["video"] for c in cases})
    accuracy = {}
    for arm in design.ARMS:
        t = len(tie_vals[arm])
        all4_t = len(q_strict[arm])
        all4_c = sum(1 for vals in q_strict[arm].values() if vals and all(v == 1 for v in vals))
        accuracy[arm] = dict(
            tie_fraction_sum=float(sum(tie_vals[arm])),
            strict_correct=int(sum(strict_vals[arm])),
            argmax_correct=int(sum(argmax_vals[arm])),
            total=t,
            tie_fraction=float(np.mean(tie_vals[arm])) if t else None,
            strict_accuracy=float(np.mean(strict_vals[arm])) if t else None,
            argmax_accuracy=float(np.mean(argmax_vals[arm])) if t else None,
            shift0_tie_fraction=float(np.mean(shift0_tie[arm])) if shift0_tie[arm] else None,
            all4_strict=all4_c,
            all4_total=all4_t,
            all4_strict_accuracy=all4_c / all4_t if all4_t else None,
            mean_margin=float(np.mean(margins[arm])) if margins[arm] else None,
            mean_visual_layer_tokens=float(np.mean(vis_toks[arm])) if vis_toks[arm] else None,
            mean_visual_kv_mib=float(np.mean(vis_kv_b[arm]) / mib) if vis_kv_b[arm] else None,
            mean_total_kv_mib=float(np.mean(tot_kv_b[arm]) / mib) if tot_kv_b[arm] else None,
            mean_write_ms=float(np.mean(w_ms_l[arm])) if w_ms_l[arm] else None,
            mean_score_ms=float(np.mean(sc_ms_l[arm])) if sc_ms_l[arm] else None,
            mean_read_ms=float(np.mean(r_ms_l[arm])) if r_ms_l[arm] else None,
            mean_lm_1q_ms=float(np.mean(lm1_l[arm])) if lm1_l[arm] else None,
            mean_lm_3q_ms=float(np.mean(lm3_l[arm])) if lm3_l[arm] else None,
        )

    comparisons = {}
    holm_stc = {}
    for arm in design.HOLM_VS_STC_KV_ARMS:
        key = f"{arm}-stc_512_kv"
        comparisons[key] = c64._pair_arm(arm, "stc_512_kv", videos, by_video_arm, q_tie, margins_by_q, seed=seed)
        holm_stc[key] = comparisons[key]["p_sign_flip"]
    for key, hp in c57._holm_adjust(holm_stc).items():
        comparisons[key]["holm_p_vs_stc_kv"] = hp

    holm_uni = {}
    for arm in design.HOLM_VS_UNI_GRID_ARMS:
        key = f"{arm}-kv_uni_grid_512"
        comparisons[key] = c64._pair_arm(arm, "kv_uni_grid_512", videos, by_video_arm, q_tie, margins_by_q, seed=seed)
        holm_uni[key] = comparisons[key]["p_sign_flip"]
    for key, hp in c57._holm_adjust(holm_uni).items():
        comparisons[key]["holm_p_vs_uni_grid"] = hp

    for arm in design.ARMS:
        if arm != "full":
            key = f"{arm}-full"
            if key not in comparisons:
                comparisons[key] = c64._pair_arm(arm, "full", videos, by_video_arm, q_tie, margins_by_q, seed=seed)

    diag_pairs = (
        ("stc_512_kv", "stc_512"),
        ("kv_blind_B0", "full_kv"),
        ("kv_blind_B0", "stc_512_kv"),
        ("kv_uni_stc_512", "stc_512_kv"),
        ("kv_uni_grid_512", "kv_uni_attn_512"),
        ("kv_band_grid_512", "kv_pyramid_grid_512"),
        ("kv_inflight16_grid_512", "kv_trunc16_grid_512"),
    )
    for a, b in diag_pairs:
        key = f"{a}-{b}"
        if key not in comparisons:
            comparisons[key] = c64._pair_arm(a, b, videos, by_video_arm, q_tie, margins_by_q, seed=seed)

    return dict(
        n_videos=len(videos),
        budget=design.BUDGET,
        total_layer_budget=design.TOTAL_LAYER_BUDGET,
        primary_metric="tie_fraction",
        accuracy=accuracy,
        comparisons=comparisons,
        timing=dict(
            mean_encode_s=float(np.mean(enc_times)) if enc_times else None,
            mean_plan_s=float(np.mean(plan_times)) if plan_times else None,
        ),
    )


def audit(out: Path) -> dict:
    meta = json.loads((out / "run.json").read_bytes())
    cases = []
    for vid in meta["targets"]:
        case = json.loads((out / f"case_{vid}.json").read_bytes())
        if case["video"] != vid:
            raise ValueError("Video id mismatch " + vid)
        if len(case["rows"]) != 3 * 4 * len(design.ARMS):
            raise ValueError(f"Row count mismatch for {vid}: {len(case['rows'])}")
        for r in case["rows"]:
            vals = r["logits"]
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"Non-finite logits in {vid} {r['question_id']} {r['arm']}")
            gt = (bm.LETTERS.index(r["answer"]) + int(r["shift"])) % 4
            tf, sc, ac = design.credit(vals, gt)
            if (
                abs(tf - float(r["tie_fraction"])) > 1e-12
                or sc != int(r["strict_correct"])
                or ac != int(r["argmax_correct"])
            ):
                raise ValueError(f"Credit mismatch in {vid} {r['question_id']} {r['arm']}")
            vt = int(r["visual_layer_tokens"])
            if r["arm"] == "kv_blind_B0" and vt != 0:
                raise ValueError(f"Expected 0 visual_layer_tokens for kv_blind_B0, got {vt}")
            if r["arm"] in design.BOUNDED_KV_ARMS and vt != design.TOTAL_LAYER_BUDGET:
                raise ValueError(
                    f"Budget mismatch in {vid} {r['arm']}: {vt} != {design.TOTAL_LAYER_BUDGET}"
                )
        cases.append(case)
    summary = summarize(cases)
    saved = out / "summary.json"
    if saved.exists() and json.loads(saved.read_bytes()) != summary:
        raise ValueError("Audit summary mismatch")
    return summary


def run(out: Path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    data_dir = Path(os.getenv("DATA_ROOT", "/root/autodl-tmp/datasets"))
    manifest = Path(os.getenv("MANIFEST_512F", str(data_dir / "videomme_unseen_long32_512f.jsonl")))
    if data31.digest(manifest.read_bytes()) != data31.DEV32_MANIFEST_SHA256:
        raise ValueError("C73 requires the original Video-MME dev32 512f manifest")
    dev = data31.load_dev32(manifest)
    targets = sorted(dev)
    out.mkdir(parents=True, exist_ok=True)

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(design.SEED)
    model_path = os.getenv("MODEL_PATH", "/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(
        status="dev32",
        targets=targets,
        n_videos=len(targets),
        manifest_sha256=data31.DEV32_MANIFEST_SHA256,
        budget=design.BUDGET,
        total_layer_budget=design.TOTAL_LAYER_BUDGET,
        arms=list(design.ARMS),
        model=model_path,
        commit=os.environ["C73_COMMIT"],
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        numpy=np.__version__,
    )
    config = out / "run.json"
    if config.exists() and json.loads(config.read_bytes()) != meta:
        raise ValueError("Resume config changed")
    _save_json(config, meta)

    proc = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    sub = bm.base._resolve_qwen_vl_submodules(model)
    option_ids = {x: int(proc.tokenizer.encode(x, add_special_tokens=False)[-1]) for x in bm.LETTERS}
    runtime = (model, proc, sub, option_ids)

    cases = []
    with torch.inference_mode():
        for i, vid in enumerate(targets, 1):
            case_path = out / f"case_{vid}.json"
            if case_path.exists():
                print(f"[{i}/{len(targets)}] resume {vid}", flush=True)
                case = json.loads(case_path.read_bytes())
            else:
                print(f"[{i}/{len(targets)}] eval {vid}", flush=True)
                case = evaluate_video(vid, dev[vid], runtime)
                _save_json(case_path, case)
            cases.append(case)

    summary = summarize(cases)
    _save_json(out / "summary.json", summary)
    print("C73 DONE", flush=True)
    for arm, stats in summary["accuracy"].items():
        print(
            f"  {arm:24s}: tie={stats['tie_fraction']:.4f} strict={stats['strict_accuracy']:.4f} "
            f"vtok={stats['mean_visual_layer_tokens']:.0f} vkv={stats['mean_visual_kv_mib']:.1f}MiB "
            f"read={stats['mean_read_ms']:.1f}ms lm3q={stats['mean_lm_3q_ms']:.1f}ms",
            flush=True,
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="C73 query-agnostic KV memory compression (B=512 eq.)")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args(argv)
    if args.audit:
        audit(args.out_dir)
        print("C73 audit verified")
    else:
        run(args.out_dir)


if __name__ == "__main__":
    main()
