"""C77: dual-track algorithm-gain and joint-reduction gate on LongVideoBench (N=180).

Strictly reuses the frozen C76 LongVideoBench 180-video manifest and model protocol:
  - Qwen2.5-VL-7B-Instruct, BF16, SDPA, T33 positions, strictly query-agnostic write
  - 512 frames padded to (280, 168) -> exact grid [256, 12, 20], 15,360 visual tokens
  - Native GPU L0 selection via committed STCEngine.prune_visual_tokens_torch (no dirty c31 deps)
  - Single full-prefix write + true L15 wrapper-only early-exit branch (L16..27)
  - 12 arms streamed one at a time for 24GB VRAM compatibility
  - Every active layer enforces exact 256/256 temporal-grid coverage
"""
from __future__ import annotations

import argparse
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
    c77_design as design,
    eval_stc,
    eval_videomemcomp as vmc,
)
from research.visual_memory.a1_oracle_headroom import uniform_indices


def _save_json(path: Path, payload) -> None:
    c55._save_json(path, payload)


def _select_l0_indices(feats, method: str, cap: int, num_grids: int = design.NUM_GRIDS) -> tuple[np.ndarray, float]:
    """Run GPU-native L0 token selection (no dirty c31_benchmark edits required)."""
    n_vis = int(len(feats))
    c74._cuda_sync()
    t0 = time.perf_counter()
    if method == "stc_gaussian":
        engine = eval_stc.STCEngine(token_cap=int(cap), prune_strategy="gaussian")
        idx = engine.prune_visual_tokens_torch(feats, num_grids=int(num_grids)).detach().cpu().numpy().astype(np.int64)
    elif method == "uniform":
        idx = np.asarray(uniform_indices(n_vis, int(cap)), dtype=np.int64)
    else:
        raise ValueError(f"Unknown L0 method: {method!r}")
    c74._cuda_sync()
    sel_ms = (time.perf_counter() - t0) * 1000.0
    if len(idx) != int(cap) or int(idx[0]) < 0 or int(idx[-1]) >= n_vis or np.any(np.diff(idx) <= 0):
        raise ValueError(f"Invalid L0 indices for {method} cap={cap}: len={len(idx)}")
    return idx, float(sel_ms)


def _write_l0_prefix_kv_timed(
    runtime,
    prefix_embeds,
    prefix_pos_t,
    v_start: int,
    v_end: int,
    vis_idx: np.ndarray,
) -> tuple[list[tuple], float, float, float]:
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

    c74._reset_cuda_peaks()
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
    c74._cuda_sync()
    write_ms = (time.perf_counter() - t0) * 1000.0
    pk_alloc, pk_res = c74._read_cuda_peaks_mib()

    kv_list = []
    for l_idx in range(len(lm.layers)):
        k_l, v_l = vmc._cache_get_layer_kv(cache, l_idx)
        kv_list.append((k_l.detach().contiguous(), v_l.detach().contiguous()))
    del cache
    return kv_list, float(write_ms), float(pk_alloc), float(pk_res)


def _write_full_and_inflight16_prefix(
    runtime,
    prefix_embeds,
    prefix_pos_t,
    v_start: int,
    v_end: int,
) -> tuple[list[tuple], dict[int, tuple], list[np.ndarray], dict]:
    """Run one full 28-layer query-agnostic prefix write + true L15 wrapper-only tail branch."""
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

    c74._reset_cuda_peaks()
    full_cache = vmc._cache_create(lm_cfg)
    saliencies: list[np.ndarray] = []
    layer_write_ms: list[float] = []
    layer_score_ms: list[float] = []
    wrap16_tail: dict[int, tuple] = {}
    wrap_l16_27_ms = 0.0

    h = prefix_embeds
    for l_idx, layer in enumerate(lm.layers):
        h_last = h[:, -1:, :].clone()
        c74._cuda_sync()
        tw0 = time.perf_counter()
        h = vmc.VideoMemCompEngine._call_decoder_layer(
            layer,
            h,
            attention_mask=None,
            past_key_values=full_cache,
            position_embeddings=p_pos_emb,
            cache_position=p_cpos,
            use_cache=True,
        )
        c74._cuda_sync()
        layer_write_ms.append((time.perf_counter() - tw0) * 1000.0)

        c74._cuda_sync()
        ts0 = time.perf_counter()
        k_l, v_l = vmc._cache_get_layer_kv(full_cache, l_idx)
        saliencies.append(
            c73._extract_vend_saliency(
                layer, h_last, k_l, v_l, p_pos_emb, v_start, v_end, mrope_section, lm_cfg
            )
        )
        c74._cuda_sync()
        layer_score_ms.append((time.perf_counter() - ts0) * 1000.0)

        # True in-flight early-exit branch after L15 (layers 0..15 complete -> drop visual hidden states).
        if l_idx == 15 and num_layers > 16:
            wrapper_keep_t = torch.zeros(p_len, device=device, dtype=torch.bool)
            wrapper_keep_t[:v_start] = True
            wrapper_keep_t[v_end] = True
            h_wrap = h[:, wrapper_keep_t, :].clone()
            wrap_pos_emb = c70._slice_pos_emb(p_pos_emb, wrapper_keep_t)
            wrap_cpos = torch.arange(v_start + 1, device=device, dtype=torch.long)

            c74._cuda_sync()
            tw_tail = time.perf_counter()
            for w_idx in range(16, num_layers):
                w_cache = vmc._cache_create(lm_cfg)
                h_wrap = vmc.VideoMemCompEngine._call_decoder_layer(
                    lm.layers[w_idx],
                    h_wrap,
                    attention_mask=None,
                    past_key_values=w_cache,
                    position_embeddings=wrap_pos_emb,
                    cache_position=wrap_cpos,
                    use_cache=True,
                )
                kw, vw = vmc._cache_get_layer_kv(w_cache, w_idx)
                wrap16_tail[w_idx] = (kw.detach().contiguous(), vw.detach().contiguous())
                del w_cache
            c74._cuda_sync()
            wrap_l16_27_ms = (time.perf_counter() - tw_tail) * 1000.0
            del h_wrap, wrap_pos_emb

    peak_ws_alloc, peak_ws_res = c74._read_cuda_peaks_mib()
    full_kv_list = []
    for l_idx in range(num_layers):
        k_l, v_l = vmc._cache_get_layer_kv(full_cache, l_idx)
        full_kv_list.append((k_l.detach().contiguous(), v_l.detach().contiguous()))
    del full_cache

    write_l0_15_ms = float(sum(layer_write_ms[:16]))
    score_l0_15_ms = float(sum(layer_score_ms[:16]))
    shared_meta = dict(
        shared_full_write_ms=float(sum(layer_write_ms)),
        shared_score_ms=float(sum(layer_score_ms)),
        write_l0_15_ms=write_l0_15_ms,
        score_l0_15_ms=score_l0_15_ms,
        wrap_l16_27_ms=float(wrap_l16_27_ms),
        measured_inflight16_write_ms=float(write_l0_15_ms + wrap_l16_27_ms),
        measured_inflight16_score_ms=score_l0_15_ms,
        layer_write_ms=[float(x) for x in layer_write_ms],
        layer_score_ms=[float(x) for x in layer_score_ms],
        peak_gpu_write_score_alloc_mib=float(peak_ws_alloc),
        peak_gpu_write_score_reserved_mib=float(peak_ws_res),
    )
    return full_kv_list, wrap16_tail, saliencies, shared_meta


def evaluate_video(vid: str, items: list[dict], runtime) -> dict:
    """Evaluate all 12 C77 arms on one 512-frame LongVideoBench video, streaming 1 arm at a time."""
    import torch

    model, proc, sub, _ = runtime
    num_layers = len(sub["language_model"].layers)

    c74._reset_cuda_peaks()
    t0 = time.perf_counter()
    feats, grid, seconds = bm.encode_video(
        [{"frame_paths": items[0]["frame_paths"]}], model, proc, sub, vision_prompt="Describe this video."
    )
    c74._cuda_sync()
    encode_s = time.perf_counter() - t0
    peak_enc_alloc, peak_enc_res = c74._read_cuda_peaks_mib()

    n = len(feats)
    width = n // design.NUM_GRIDS
    if int(grid[0, 0]) != design.NUM_GRIDS or n % design.NUM_GRIDS != 0 or width < 50:
        raise ValueError(f"Unexpected 512-frame layout: {vid} grid={grid.tolist()} n={n}")

    # GPU-native L0 selections before releasing feats.
    l0_selections: dict[str, tuple[np.ndarray, float]] = {}
    for arm in design.L0_ARMS:
        method, cap = design.L0_SPECS[arm]
        l0_selections[arm] = _select_l0_indices(feats, method, cap, num_grids=design.NUM_GRIDS)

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
    del feats

    # Pre-build variable-K suffixes and enforce prefix & T33 coordinate invariance.
    suffixes: list[dict] = []
    for item in items:
        qid = str(item["question_id"])
        opts = item["options"]
        ans_idx = int(item["answer_idx"])
        qcat = str(item.get("question_category") or "")
        for perm in design.build_cyclic_option_permutations_k(opts, ans_idx):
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

    rows: list[dict] = []
    banks_meta: dict[str, dict] = {}
    wrapper_tokens = int(v_start) + 1

    def _score_arm(arm: str, kv_list, b_meta: dict) -> None:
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

    # 1) Stream the 3 L0 pre-compression baselines first (before full KV is resident).
    for arm in design.L0_ARMS:
        vis_idx, l0_sel_ms = l0_selections[arm]
        budgets = design.layer_budgets(arm, num_layers=num_layers, n_vis=n)
        per_layer_idx = [vis_idx for _ in range(num_layers)]
        grids_covered = design.verify_active_temporal_grid_coverage(
            per_layer_idx, budgets, n, arm, num_grids=design.NUM_GRIDS
        )
        kv_list, l0_write_ms, pk_w_alloc, pk_w_res = _write_l0_prefix_kv_timed(
            runtime, prefix_embeds, prefix_pos_t, v_start, v_end, vis_idx
        )
        actual_per_layer = [int(k_l.shape[2]) - wrapper_tokens for k_l, _ in kv_list]
        vt, vb, tb = c73._kv_stats(kv_list, v_start)
        expected_vt = sum(budgets)
        if actual_per_layer != budgets or vt != expected_vt:
            raise RuntimeError(f"C77 L0 budget invariant failed for {arm}: sum={vt}, expected={expected_vt}")
        _score_arm(
            arm,
            kv_list,
            dict(
                mask_hash=c73._layer_mask_hash(per_layer_idx),
                per_layer_visual_tokens=actual_per_layer,
                per_layer_grids_covered=grids_covered,
                min_active_grids_covered=int(min(c for c, b in zip(grids_covered, budgets) if b > 0)),
                visual_layer_tokens=int(vt),
                visual_kv_bytes=int(vb),
                total_kv_bytes=int(tb),
                write_ms=float(l0_write_ms),
                score_ms=0.0,
                select_ms=float(l0_sel_ms),
                slice_ms=0.0,
                evict_ms=float(l0_sel_ms),
                peak_gpu_write_alloc_mib=float(pk_w_alloc),
                peak_gpu_write_reserved_mib=float(pk_w_res),
                peak_gpu_slice_alloc_mib=0.0,
                peak_gpu_slice_reserved_mib=0.0,
            ),
        )
        del kv_list

    # 2) Run one shared full 28-layer prefix write + true L15 wrapper-only early-exit tail branch.
    full_kv_list, wrap16_tail, saliencies, shared_meta = _write_full_and_inflight16_prefix(
        runtime, prefix_embeds, prefix_pos_t, v_start, v_end
    )
    del prefix_embeds
    shared_meta["encode_s"] = float(encode_s)
    shared_meta["peak_gpu_encode_alloc_mib"] = float(peak_enc_alloc)
    shared_meta["peak_gpu_encode_reserved_mib"] = float(peak_enc_res)

    # 3) Score full_kv, then stream each of the 8 post-write / early-exit arms one at a time.
    full_idx = np.arange(n, dtype=np.int64)
    full_toks, full_vbytes, full_tbytes = c73._kv_stats(full_kv_list, v_start)
    _score_arm(
        "full_kv",
        full_kv_list,
        dict(
            mask_hash=c73._layer_mask_hash([full_idx for _ in range(num_layers)]),
            per_layer_visual_tokens=[int(n)] * num_layers,
            per_layer_grids_covered=[design.NUM_GRIDS] * num_layers,
            min_active_grids_covered=design.NUM_GRIDS,
            visual_layer_tokens=int(full_toks),
            visual_kv_bytes=int(full_vbytes),
            total_kv_bytes=int(full_tbytes),
            write_ms=float(shared_meta["shared_full_write_ms"]),
            score_ms=0.0,
            select_ms=0.0,
            slice_ms=0.0,
            evict_ms=0.0,
            peak_gpu_write_alloc_mib=float(shared_meta["peak_gpu_write_score_alloc_mib"]),
            peak_gpu_write_reserved_mib=float(shared_meta["peak_gpu_write_score_reserved_mib"]),
            peak_gpu_slice_alloc_mib=0.0,
            peak_gpu_slice_reserved_mib=0.0,
        ),
    )

    for arm in design.POST_WRITE_ARMS:
        budgets = design.layer_budgets(arm, num_layers=num_layers, n_vis=n)
        is_inflight16 = arm in design.INFLIGHT16_ARMS
        t_sel0 = time.perf_counter()
        per_layer_idx = [
            design.select_grid_balanced(saliencies[l_idx], budgets[l_idx], num_grids=design.NUM_GRIDS)
            for l_idx in range(num_layers)
        ]
        grids_covered = design.verify_active_temporal_grid_coverage(
            per_layer_idx, budgets, n, arm, num_grids=design.NUM_GRIDS
        )
        select_ms = (time.perf_counter() - t_sel0) * 1000.0

        c74._reset_cuda_peaks()
        t_sl0 = time.perf_counter()
        kv_list = []
        for l_idx in range(num_layers):
            if is_inflight16 and l_idx >= 16:
                kv_list.append(wrap16_tail[l_idx])
            else:
                k_l, v_l = full_kv_list[l_idx]
                if len(per_layer_idx[l_idx]) == n:
                    kv_list.append((k_l, v_l))
                else:
                    kv_list.append(c73._slice_layer_kv(k_l, v_l, v_start, v_end, per_layer_idx[l_idx]))
        c74._cuda_sync()
        slice_ms = (time.perf_counter() - t_sl0) * 1000.0
        peak_sl_alloc, peak_sl_res = c74._read_cuda_peaks_mib()

        actual_per_layer = [int(k_l.shape[2]) - wrapper_tokens for k_l, _ in kv_list]
        vt, vb, tb = c73._kv_stats(kv_list, v_start)
        expected_vt = sum(budgets)
        if actual_per_layer != budgets or vt != expected_vt:
            raise RuntimeError(f"C77 budget invariant failed for {arm}: sum={vt}, expected={expected_vt}")

        write_ms = (
            float(shared_meta["measured_inflight16_write_ms"])
            if is_inflight16
            else float(shared_meta["shared_full_write_ms"])
        )
        score_ms = (
            float(shared_meta["measured_inflight16_score_ms"])
            if is_inflight16
            else float(shared_meta["shared_score_ms"])
        )
        _score_arm(
            arm,
            kv_list,
            dict(
                mask_hash=c73._layer_mask_hash(per_layer_idx),
                per_layer_visual_tokens=actual_per_layer,
                per_layer_grids_covered=grids_covered,
                min_active_grids_covered=int(min(c for c, b in zip(grids_covered, budgets) if b > 0)),
                visual_layer_tokens=int(vt),
                visual_kv_bytes=int(vb),
                total_kv_bytes=int(tb),
                write_ms=write_ms,
                score_ms=score_ms,
                select_ms=float(select_ms),
                slice_ms=float(slice_ms),
                evict_ms=float(select_ms + slice_ms),
                peak_gpu_write_alloc_mib=float(shared_meta["peak_gpu_write_score_alloc_mib"]),
                peak_gpu_write_reserved_mib=float(shared_meta["peak_gpu_write_score_reserved_mib"]),
                peak_gpu_slice_alloc_mib=float(peak_sl_alloc),
                peak_gpu_slice_reserved_mib=float(peak_sl_res),
            ),
        )
        del kv_list

    del full_kv_list, wrap16_tail, suffixes
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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
        measured_shared=shared_meta,
        banks=banks_meta,
        rows=rows,
    )


def _load_c76_video_maps(
    c76_source: Path,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    """Load video-equal (tie_fraction, margin) maps from a C76 directory or .tar.gz."""
    _, cases = c74._load_cases_from_source(c76_source)
    video_tie: dict[tuple[str, str], float] = {}
    video_margin: dict[tuple[str, str], float] = {}
    for c in cases:
        v = str(c["video"])
        by_arm_q_tie: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        by_arm_q_mg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in c["rows"]:
            a = str(r["arm"])
            qid = str(r["question_id"])
            by_arm_q_tie[a][qid].append(float(r["tie_fraction"]))
            by_arm_q_mg[a][qid].append(float(r["margin"]))
        for a in by_arm_q_tie:
            video_tie[(v, a)] = float(np.mean([float(np.mean(vs)) for vs in by_arm_q_tie[a].values()]))
            video_margin[(v, a)] = float(np.mean([float(np.mean(vs)) for vs in by_arm_q_mg[a].values()]))
    return video_tie, video_margin


def compare_with_c76(out: Path, c76_ref: Path, *, strict_logits: bool = False) -> dict:
    """Align overlapping anchor arms (full_kv, kv_uni28_grid_512) against archived C76."""
    _, ref_cases = c74._load_cases_from_source(c76_ref)
    ref_by_vid = {str(c["video"]): c for c in ref_cases}
    meta = json.loads((out / "run.json").read_bytes())

    report_arms = {}
    for arm in design.C76_OVERLAP_ARMS:
        n_rows = 0
        mask_match = 0
        pos_match = 0
        kv_match = 0
        flips = 0
        diffs: list[float] = []
        for vid in meta["targets"]:
            if vid not in ref_by_vid:
                raise ValueError(f"C76 reference missing target video {vid}")
            cur_case = json.loads((out / f"case_{vid}.json").read_bytes())
            ref_case = ref_by_vid[vid]
            cur_rows = {
                (str(r["question_id"]), int(r["shift"])): r
                for r in cur_case["rows"]
                if r["arm"] == arm
            }
            ref_rows = {
                (str(r["question_id"]), int(r["shift"])): r
                for r in ref_case["rows"]
                if r["arm"] == arm
            }
            if set(cur_rows.keys()) != set(ref_rows.keys()):
                raise ValueError(f"C76 alignment key mismatch for {vid} {arm}")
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
                diff = float(np.max(np.abs(np.asarray(cr["logits"], dtype=np.float64) - np.asarray(rr["logits"], dtype=np.float64))))
                diffs.append(diff)

        max_d = float(np.max(diffs)) if diffs else 0.0
        mean_d = float(np.mean(diffs)) if diffs else 0.0
        if mask_match != n_rows or pos_match != n_rows or kv_match != n_rows:
            raise ValueError(
                f"C76 structural alignment failed for {arm}: mask={mask_match}/{n_rows}, "
                f"pos={pos_match}/{n_rows}, kv={kv_match}/{n_rows}"
            )
        if strict_logits and (max_d > 0.0 or flips > 0):
            raise ValueError(
                f"Strict C76 logit parity failed for {arm}: max_abs_diff={max_d}, flips={flips}"
            )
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
        c76_ref=str(c76_ref),
        n_videos=len(meta["targets"]),
        strict_logits=bool(strict_logits),
        arms=report_arms,
    )


def summarize(
    cases: list[dict],
    seed: int = design.SEED,
    *,
    c76_ref: Path | None = None,
    is_smoke: bool = False,
) -> dict:
    """Aggregate 12-arm video-equal metrics, real write/total speedups, gates, and C76 additivity."""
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
    pk_sl_a = {a: [] for a in design.ARMS}
    pk_sl_r = {a: [] for a in design.ARMS}
    pk_rd_a = {a: [] for a in design.ARMS}
    pk_rd_r = {a: [] for a in design.ARMS}

    enc_s_l, sh_w_l, sh_sc_l = [], [], []
    w0_15_l, sc0_15_l, wrap16_l, inf16_w_l = [], [], [], []
    pk_enc_a, pk_enc_r, pk_ws_a, pk_ws_r = [], [], [], []
    per_layer_ref = {}

    for c in cases:
        vid = c["video"]
        ms = c.get("measured_shared", {})
        enc_s_l.append(float(ms.get("encode_s", 0.0)))
        sh_w_l.append(float(ms.get("shared_full_write_ms", 0.0)))
        sh_sc_l.append(float(ms.get("shared_score_ms", 0.0)))
        w0_15_l.append(float(ms.get("write_l0_15_ms", 0.0)))
        sc0_15_l.append(float(ms.get("score_l0_15_ms", 0.0)))
        wrap16_l.append(float(ms.get("wrap_l16_27_ms", 0.0)))
        inf16_w_l.append(float(ms.get("measured_inflight16_write_ms", 0.0)))
        pk_enc_a.append(float(ms.get("peak_gpu_encode_alloc_mib", 0.0)))
        pk_enc_r.append(float(ms.get("peak_gpu_encode_reserved_mib", 0.0)))
        pk_ws_a.append(float(ms.get("peak_gpu_write_score_alloc_mib", 0.0)))
        pk_ws_r.append(float(ms.get("peak_gpu_write_score_reserved_mib", 0.0)))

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
            sc = int(r["strict_correct"])
            ac = int(r["argmax_correct"])
            mg = float(r["margin"])
            q_shift_tie[arm][qk].append(tf)
            q_shift_strict[arm][qk].append(sc)
            q_shift_argmax[arm][qk].append(ac)
            q_shift_margin[arm][qk].append(mg)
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
            pk_sl_a[arm].append(float(b.get("peak_gpu_slice_alloc_mib", 0.0)))
            pk_sl_r[arm].append(float(b.get("peak_gpu_slice_reserved_mib", 0.0)))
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
    shw_m, shw_med = c74._mean_median(sh_w_l)
    shsc_m, shsc_med = c74._mean_median(sh_sc_l)
    w015_m, w015_med = c74._mean_median(w0_15_l)
    sc015_m, sc015_med = c74._mean_median(sc0_15_l)
    wrap_m, wrap_med = c74._mean_median(wrap16_l)
    inf16_m, inf16_med = c74._mean_median(inf16_w_l)

    full_enc_plus_write_ms = (enc_m or 0.0) * 1000.0 + (shw_m or 0.0)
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
        arm_write_plus_evict_ms = (wm or 0.0) + (scm or 0.0) + (evm or 0.0)
        arm_total_encode_write_ms = (enc_m or 0.0) * 1000.0 + arm_write_plus_evict_ms
        measured_per_arm[a] = dict(
            is_estimated=False,
            peak_mem_scope="streaming_single_arm_harness",
            mean_write_ms=wm,
            median_write_ms=wmed,
            mean_score_ms=scm,
            median_score_ms=scmed,
            mean_select_ms=sm,
            median_select_ms=smed,
            mean_slice_ms=slm,
            median_slice_ms=slmed,
            mean_evict_ms=evm,
            median_evict_ms=evmed,
            mean_read_ms=rm,
            median_read_ms=rmed,
            lm_write_speedup_vs_full=(float(shw_m / wm) if (shw_m and wm and wm > 0.0) else None),
            total_encode_plus_write_speedup_vs_full=(
                float(full_enc_plus_write_ms / arm_total_encode_write_ms)
                if (full_enc_plus_write_ms > 0.0 and arm_total_encode_write_ms > 0.0)
                else None
            ),
            max_peak_gpu_write_alloc_mib=float(np.max(pk_w_a[a])) if pk_w_a[a] else None,
            max_peak_gpu_write_reserved_mib=float(np.max(pk_w_r[a])) if pk_w_r[a] else None,
            max_peak_gpu_slice_alloc_mib=float(np.max(pk_sl_a[a])) if pk_sl_a[a] else None,
            max_peak_gpu_slice_reserved_mib=float(np.max(pk_sl_r[a])) if pk_sl_r[a] else None,
            max_peak_gpu_read_alloc_mib=float(np.max(pk_rd_a[a])) if pk_rd_a[a] else None,
            max_peak_gpu_read_reserved_mib=float(np.max(pk_rd_r[a])) if pk_rd_r[a] else None,
        )

    timing = dict(
        measured_shared=dict(
            is_estimated=False,
            mean_encode_s=enc_m,
            median_encode_s=enc_med,
            mean_shared_full_write_ms=shw_m,
            median_shared_full_write_ms=shw_med,
            mean_shared_score_ms=shsc_m,
            median_shared_score_ms=shsc_med,
            mean_write_l0_15_ms=w015_m,
            median_write_l0_15_ms=w015_med,
            mean_score_l0_15_ms=sc015_m,
            median_score_l0_15_ms=sc015_med,
            mean_wrap_l16_27_ms=wrap_m,
            median_wrap_l16_27_ms=wrap_med,
            mean_measured_inflight16_write_ms=inf16_m,
            median_measured_inflight16_write_ms=inf16_med,
            max_peak_gpu_encode_alloc_mib=float(np.max(pk_enc_a)) if pk_enc_a else None,
            max_peak_gpu_encode_reserved_mib=float(np.max(pk_enc_r)) if pk_enc_r else None,
            max_peak_gpu_write_score_alloc_mib=float(np.max(pk_ws_a)) if pk_ws_a else None,
            max_peak_gpu_write_score_reserved_mib=float(np.max(pk_ws_r)) if pk_ws_r else None,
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

    # Gate 1: Non-inferiority (Track B vs kv_uni28_grid_512)
    gate1_non_inferiority = _run_pair_family(design.NON_INFERIORITY_SPECS)
    for label, comp in gate1_non_inferiority.items():
        comp["non_inferiority"] = design.evaluate_non_inferiority(comp, margin=design.NON_INFERIORITY_MARGIN)

    # Gate 2: Superiority families (Holm-adjusted per family)
    f1_equal_budget_vs_uni28 = _run_pair_family(design.F1_EQUAL_BUDGET_VS_UNI28, "holm_p_f1")
    f2_kv_vs_l0_stc = _run_pair_family(design.F2_KV_VS_L0_STC, "holm_p_f2")
    f2_secondary_vs_l0 = _run_pair_family(design.F2_SECONDARY_VS_L0, "holm_p_s2")
    f3_mechanistic_diagnostics = _run_pair_family(design.F3_MECHANISTIC_DIAGNOSTICS, "holm_p_f3")

    # C76 joint additivity check (requires C76 archive)
    c76_joint_additivity = None
    if c76_ref is not None:
        c76_vt, c76_vm = _load_c76_video_maps(c76_ref)
        c76_joint_additivity = design.compute_c76_additivity_diagnostics(
            videos, video_tie, video_margin, c76_vt, c76_vm, seed=seed
        )

    # Exploratory subgroups (strictly labeled exploratory)
    def _subgroup(key_fn, use_question_level: bool) -> dict:
        buckets: dict[str, list] = defaultdict(list)
        if use_question_level:
            for qk, qm in q_meta.items():
                buckets[str(key_fn(qm))].append(qk)
            return {
                g: dict(
                    n_questions=len(qks),
                    n_videos=len({qk[0] for qk in qks}),
                    inflight16_minus_uni28=float(np.mean([q_tie["kv_inflight16_grid_512"][qk] - q_tie["kv_uni28_grid_512"][qk] for qk in qks])),
                    slim12_minus_uni28=float(np.mean([q_tie["kv_inflight16_slim_grid_512"][qk] - q_tie["kv_uni28_grid_512"][qk] for qk in qks])),
                    uni28_minus_stc512=float(np.mean([q_tie["kv_uni28_grid_512"][qk] - q_tie["stc_512_kv"][qk] for qk in qks])),
                )
                for g, qks in sorted(buckets.items())
            }
        for v in videos:
            buckets[str(key_fn(video_meta[v]))].append(v)
        return {
            g: dict(
                n_videos=len(vs),
                inflight16_minus_uni28=float(np.mean([video_tie[(v, "kv_inflight16_grid_512")] - video_tie[(v, "kv_uni28_grid_512")] for v in vs])),
                slim12_minus_uni28=float(np.mean([video_tie[(v, "kv_inflight16_slim_grid_512")] - video_tie[(v, "kv_uni28_grid_512")] for v in vs])),
                uni28_minus_stc512=float(np.mean([video_tie[(v, "kv_uni28_grid_512")] - video_tie[(v, "stc_512_kv")] for v in vs])),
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
        f1_equal_budget_vs_uni28=f1_equal_budget_vs_uni28,
        f2_kv_vs_l0_stc=f2_kv_vs_l0_stc,
    )

    return dict(
        dataset="LongVideoBench_val_pure_visual_no_sub",
        n_videos=len(videos),
        n_questions=n_questions,
        budget=design.BUDGET,
        total_equal_budget=design.TOTAL_EQUAL_BUDGET,
        non_inferiority_margin=design.NON_INFERIORITY_MARGIN,
        primary_metric="video_equal_tie_fraction",
        arms=list(design.ARMS),
        accuracy=accuracy,
        timing=timing,
        gate1_non_inferiority=gate1_non_inferiority,
        c76_joint_additivity=c76_joint_additivity,
        f1_equal_budget_vs_uni28=f1_equal_budget_vs_uni28,
        f2_kv_vs_l0_stc=f2_kv_vs_l0_stc,
        f2_secondary_vs_l0=f2_secondary_vs_l0,
        f3_mechanistic_diagnostics=f3_mechanistic_diagnostics,
        exploratory_subgroups=exploratory_subgroups,
        decision_diagnostics=decision_diagnostics,
    )


def audit(out: Path, *, c76_ref: Path | None = None, strict_c76_logits: bool = False) -> dict:
    """Offline integrity check on C77 artifacts, budgets, coverage, multisets, and C76 alignment."""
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

        for arm in design.BOUNDED_ARMS:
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
            if len(cov) != design.NUM_LAYERS:
                raise ValueError(f"Coverage vector length mismatch in {vid} {arm}: {len(cov)}")
            for l_idx, (c_val, b_val) in enumerate(zip(cov, exp_sched)):
                if b_val == 0 and c_val != 0:
                    raise ValueError(f"Zero-budget layer L{l_idx} non-zero coverage in {vid} {arm}: {c_val}")
                if b_val >= design.NUM_GRIDS and c_val != design.NUM_GRIDS:
                    raise ValueError(f"Active layer L{l_idx} coverage violation in {vid} {arm}: {c_val}")

        # Verify exact iso-multiset parity between slim12 and flip12 falsifier.
        slim_arm, flip_arm = design.SLIM_FLIP_PAIR
        if sorted(banks[slim_arm]["per_layer_visual_tokens"]) != sorted(banks[flip_arm]["per_layer_visual_tokens"]):
            raise ValueError(f"slim12 vs flip12 multiset mismatch in {vid}")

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

    summary = summarize(cases, c76_ref=c76_ref, is_smoke=is_smoke)
    saved = out / "summary.json"
    if saved.is_file() and json.loads(saved.read_bytes()) != summary:
        raise ValueError("Audit summary.json mismatch")

    if c76_ref is not None:
        alignment = compare_with_c76(out, c76_ref, strict_logits=strict_c76_logits)
        align_path = out / "c76_alignment.json"
        if align_path.is_file():
            saved_align = json.loads(align_path.read_bytes())
            saved_cmp = {k: v for k, v in saved_align.items() if k not in ("strict_logits", "c76_ref")}
            recomp_cmp = {k: v for k, v in alignment.items() if k not in ("strict_logits", "c76_ref")}
            if saved_cmp != recomp_cmp:
                raise ValueError("Audit c76_alignment.json mismatch")
        else:
            _save_json(align_path, alignment)
    return summary


def run(
    out: Path,
    manifest_path: Path,
    *,
    smoke_videos: int | None = None,
    continue_on_error: bool = False,
    c76_ref: Path | None = None,
    strict_c76_logits: bool = False,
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

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(design.SEED)
    model_path = os.getenv("MODEL_PATH", "/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(
        status="smoke" if is_smoke else "formal_longvideobench_c77",
        is_smoke=is_smoke,
        targets=targets,
        n_videos=len(targets),
        manifest_path=str(manifest_path),
        manifest_sha256=manifest_sha,
        budget=design.BUDGET,
        total_equal_budget=design.TOTAL_EQUAL_BUDGET,
        non_inferiority_margin=design.NON_INFERIORITY_MARGIN,
        arms=list(design.ARMS),
        schedules={arm: design.layer_budgets(arm) for arm in design.BOUNDED_ARMS},
        model=model_path,
        commit=os.environ["C77_COMMIT"],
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
                    f"inf16_w={case['measured_shared']['measured_inflight16_write_ms']:.0f}ms/"
                    f"full_w={case['measured_shared']['shared_full_write_ms']:.0f}ms)",
                    flush=True,
                )
            except Exception as exc:
                if not continue_on_error:
                    raise
                failed_eval[vid] = f"{type(exc).__name__}: {exc}"
                _save_json(failed_path, failed_eval)
                print(f"  [ERROR] {vid}: {type(exc).__name__}: {exc}", flush=True)

    summary = summarize(cases, c76_ref=c76_ref, is_smoke=is_smoke)
    _save_json(out / "summary.json", summary)
    if c76_ref is not None:
        alignment = compare_with_c76(out, c76_ref, strict_logits=strict_c76_logits)
        _save_json(out / "c76_alignment.json", alignment)

    print("C77 DONE" + (" (SMOKE)" if is_smoke else ""), flush=True)
    uni_tf = summary["accuracy"]["kv_uni28_grid_512"]["video_equal_tie_fraction"]
    for arm in design.ARMS:
        st = summary["accuracy"][arm]
        tm = summary["timing"]["measured_per_arm"][arm]
        d_pp = (st["video_equal_tie_fraction"] - uni_tf) * 100.0
        print(
            f"  {arm:28s}: ve_tie={st['video_equal_tie_fraction']:.4f} ({d_pp:+6.2f}pp) "
            f"vkv={st['mean_visual_kv_mib']:6.2f}MiB w={tm['mean_write_ms']:6.1f}ms "
            f"r={tm['mean_read_ms']:5.1f}ms",
            flush=True,
        )
    dd = summary["decision_diagnostics"]
    print(f"ROUTE: {dd['route']} | {dd['next_action']}", flush=True)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="C77 algorithm-gain & joint-reduction gate (LongVideoBench)")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--smoke-videos", type=int, default=0, help="Engineering smoke test only (>0 disables gates)")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--c76-ref", type=Path, default=None)
    parser.add_argument("--strict-c76-logits", action="store_true")
    args = parser.parse_args(argv)
    if args.audit:
        audit(args.out_dir, c76_ref=args.c76_ref, strict_c76_logits=args.strict_c76_logits)
        print("C77 audit verified")
    else:
        if args.manifest is None:
            raise ValueError("--manifest is required for evaluation runs")
        run(
            args.out_dir,
            args.manifest,
            smoke_videos=args.smoke_videos if args.smoke_videos > 0 else None,
            continue_on_error=args.continue_on_error,
            c76_ref=args.c76_ref,
            strict_c76_logits=args.strict_c76_logits,
        )


if __name__ == "__main__":
    main()
