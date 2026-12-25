"""C76: cross-dataset validation of layer-wise visual KV sensitivity on LongVideoBench.

Strictly reuses the C75 model & visual memory compression protocol:
  - Qwen2.5-VL-7B-Instruct, BF16, SDPA
  - 512 frames padded to (280, 168) -> exact grid [256, 12, 20], 15,360 visual tokens
  - T33 position encoding, strictly query-agnostic write truncated at <|vision_end|>
  - use_cache=True, grid-balanced selector, <|vision_end|> post-mRoPE attn * ||V||_2 saliency
  - Total visual KV budget = 14,336 layer-tokens (28.00 MiB) across all 22 bounded arms
  - 23 arms streamed one at a time after a single full-prefix write to stay 24GB-compatible
  - Variable-K cyclic option rotations (K in 2..5) and video-equal tie_fraction primary metric
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.visual_memory import (
    c31_benchmark as bm,
    c55,
    c73,
    c74,
    c76_data as data76,
    c76_design as design,
    eval_videomemcomp as vmc,
)
from research.visual_memory.cloud_vlm import _build_4d_causal_mask_torch


def _save_json(path: Path, payload) -> None:
    c55._save_json(path, payload)


def _write_full_prefix_and_saliencies(
    runtime,
    prefix_embeds,
    prefix_pos_t,
    v_start: int,
    v_end: int,
) -> tuple[list[tuple], list[np.ndarray], dict]:
    """Run one query-agnostic 28-layer full prefix write + <|vision_end|> saliency extraction."""
    _, _, sub, _ = runtime
    lm = sub["language_model"]
    lm_cfg = getattr(lm, "config", None)
    num_layers = len(lm.layers)
    mrope_section = vmc._resolve_mrope_section(lm_cfg)
    rotary_emb = getattr(lm, "rotary_emb", None)
    device = prefix_embeds.device

    import torch

    p_len = int(prefix_embeds.shape[1])
    p_pos_emb = rotary_emb(prefix_embeds, prefix_pos_t) if rotary_emb is not None else None
    p_cpos = torch.arange(p_len, device=device, dtype=torch.long)

    c74._reset_cuda_peaks()
    full_cache = vmc._cache_create(lm_cfg)
    saliencies: list[np.ndarray] = []
    layer_write_ms: list[float] = []
    layer_score_ms: list[float] = []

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

    peak_ws_alloc, peak_ws_res = c74._read_cuda_peaks_mib()
    full_kv_list = []
    for l_idx in range(num_layers):
        k_l, v_l = vmc._cache_get_layer_kv(full_cache, l_idx)
        full_kv_list.append((k_l.detach().contiguous(), v_l.detach().contiguous()))
    del full_cache

    shared_meta = dict(
        shared_full_write_ms=float(sum(layer_write_ms)),
        shared_score_ms=float(sum(layer_score_ms)),
        layer_write_ms=[float(x) for x in layer_write_ms],
        layer_score_ms=[float(x) for x in layer_score_ms],
        peak_gpu_write_score_alloc_mib=float(peak_ws_alloc),
        peak_gpu_write_score_reserved_mib=float(peak_ws_res),
    )
    return full_kv_list, saliencies, shared_meta


def _read_suffix_from_kv_bank_k(
    runtime,
    kv_list,
    suffix_embeds,
    suffix_pos_t,
    letters: str,
) -> tuple[list[float], float]:
    """Read variable-K MCQA suffix logits against a non-mutated per-layer KV bank."""
    import torch

    _, _, sub, option_ids = runtime
    lm = sub["language_model"]
    lm_cfg = getattr(lm, "config", None)
    rotary_emb = getattr(lm, "rotary_emb", None)
    norm_fn = getattr(lm, "norm", None)
    lm_head = sub["lm_head"]
    device = suffix_embeds.device
    q_len = int(suffix_embeds.shape[1])
    opt_ids_t = torch.as_tensor([option_ids[k] for k in letters], device=device, dtype=torch.long)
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
    """Evaluate all 23 C76 arms on one 512-frame LongVideoBench video, streaming 1 arm at a time."""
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

    full_kv_list, saliencies, shared_meta = _write_full_prefix_and_saliencies(
        runtime, prefix_embeds, prefix_pos_t, v_start, v_end
    )
    del prefix_embeds
    shared_meta["encode_s"] = float(encode_s)
    shared_meta["peak_gpu_encode_alloc_mib"] = float(peak_enc_alloc)
    shared_meta["peak_gpu_encode_reserved_mib"] = float(peak_enc_res)

    # Pre-build all variable-K suffixes and enforce prefix & T33 coordinate invariance.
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
            vals, read_ms = _read_suffix_from_kv_bank_k(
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

    # 1) Score full_kv first, then stream each of the 22 bounded arms one at a time.
    full_idx = np.arange(n, dtype=np.int64)
    full_toks, full_vbytes, full_tbytes = c73._kv_stats(full_kv_list, v_start)
    _score_arm(
        "full_kv",
        full_kv_list,
        dict(
            mask_hash=c73._layer_mask_hash([full_idx for _ in range(num_layers)]),
            per_layer_visual_tokens=[int(n)] * num_layers,
            per_layer_grids_covered=[design.NUM_GRIDS] * num_layers,
            min_grids_covered=design.NUM_GRIDS,
            visual_layer_tokens=int(full_toks),
            visual_kv_bytes=int(full_vbytes),
            total_kv_bytes=int(full_tbytes),
            select_ms=0.0,
            slice_ms=0.0,
            evict_ms=0.0,
            peak_gpu_slice_alloc_mib=0.0,
            peak_gpu_slice_reserved_mib=0.0,
        ),
    )

    for arm in design.BOUNDED_KV_ARMS:
        budgets = design.layer_budgets(arm, num_layers=num_layers, base_budget=design.BUDGET, n_vis=n)
        t_sel0 = time.perf_counter()
        per_layer_idx = [
            design.select_grid_balanced(saliencies[l_idx], budgets[l_idx], num_grids=design.NUM_GRIDS)
            for l_idx in range(num_layers)
        ]
        grids_covered = design.verify_temporal_grid_coverage(per_layer_idx, n, arm, num_grids=design.NUM_GRIDS)
        select_ms = (time.perf_counter() - t_sel0) * 1000.0

        c74._reset_cuda_peaks()
        t_sl0 = time.perf_counter()
        kv_list = []
        for l_idx in range(num_layers):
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
        if actual_per_layer != budgets or vt != design.TOTAL_LAYER_BUDGET:
            raise RuntimeError(
                f"C76 budget invariant failed for {arm}: sum={vt}, expected={design.TOTAL_LAYER_BUDGET}"
            )
        _score_arm(
            arm,
            kv_list,
            dict(
                mask_hash=c73._layer_mask_hash(per_layer_idx),
                per_layer_visual_tokens=actual_per_layer,
                per_layer_grids_covered=grids_covered,
                min_grids_covered=int(min(grids_covered)),
                visual_layer_tokens=int(vt),
                visual_kv_bytes=int(vb),
                total_kv_bytes=int(tb),
                select_ms=float(select_ms),
                slice_ms=float(slice_ms),
                evict_ms=float(select_ms + slice_ms),
                peak_gpu_slice_alloc_mib=float(peak_sl_alloc),
                peak_gpu_slice_reserved_mib=float(peak_sl_res),
            ),
        )
        del kv_list

    del full_kv_list, suffixes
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


def _load_c75_group_matrix(c75_source: Path, track: str) -> tuple[np.ndarray, np.ndarray]:
    """Load (32, 7) video-level delta matrices (tie, margin) vs uni28 from C75 dir or .tar.gz."""
    _, cases = c74._load_cases_from_source(c75_source)
    videos = sorted(c["video"] for c in cases)
    vid_tie: dict[tuple[str, str], float] = {}
    vid_mg: dict[tuple[str, str], float] = {}
    for c in cases:
        v = c["video"]
        bt: dict[str, list[float]] = defaultdict(list)
        bm_d: dict[str, list[float]] = defaultdict(list)
        for r in c["rows"]:
            bt[r["arm"]].append(float(r["tie_fraction"]))
            bm_d[r["arm"]].append(float(r["margin"]))
        for a in bt:
            vid_tie[(v, a)] = float(np.mean(bt[a]))
            vid_mg[(v, a)] = float(np.mean(bm_d[a]))
    arms = design.TRACK_ARMS[track]
    mt = np.array(
        [[vid_tie[(v, a)] - vid_tie[(v, "kv_uni28_grid_512")] for a in arms] for v in videos],
        dtype=np.float64,
    )
    mm = np.array(
        [[vid_mg[(v, a)] - vid_mg[(v, "kv_uni28_grid_512")] for a in arms] for v in videos],
        dtype=np.float64,
    )
    return mt, mm


def summarize(
    cases: list[dict],
    seed: int = design.SEED,
    *,
    c75_ref: Path | None = None,
    is_smoke: bool = False,
) -> dict:
    """Aggregate 23-arm video-equal primary & question-level metrics and 3-tier statistical tests."""
    videos = sorted(c["video"] for c in cases)
    video_meta = {
        c["video"]: dict(
            duration_group=int(c.get("duration_group") or 0),
            topic_category=str(c.get("topic_category") or ""),
        )
        for c in cases
    }

    # Nested aggregations: arm -> (vid, qid) -> list[metric]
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
    sel_ms_l = {a: [] for a in design.ARMS}
    sl_ms_l = {a: [] for a in design.ARMS}
    ev_ms_l = {a: [] for a in design.ARMS}
    min_grids_l = {a: [] for a in design.ARMS}
    pk_sl_a = {a: [] for a in design.ARMS}
    pk_sl_r = {a: [] for a in design.ARMS}
    pk_rd_a = {a: [] for a in design.ARMS}
    pk_rd_r = {a: [] for a in design.ARMS}
    enc_s_l, sh_w_l, sh_sc_l = [], [], []
    pk_enc_a, pk_enc_r, pk_ws_a, pk_ws_r = [], [], [], []
    per_layer_ref = {}

    for c in cases:
        vid = c["video"]
        ms = c.get("measured_shared", {})
        enc_s_l.append(float(ms.get("encode_s", 0.0)))
        sh_w_l.append(float(ms.get("shared_full_write_ms", 0.0)))
        sh_sc_l.append(float(ms.get("shared_score_ms", 0.0)))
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
            sel_ms_l[arm].append(float(b.get("select_ms", 0.0)))
            sl_ms_l[arm].append(float(b.get("slice_ms", 0.0)))
            ev_ms_l[arm].append(float(b.get("evict_ms", 0.0)))
            if "min_grids_covered" in b:
                min_grids_l[arm].append(int(b["min_grids_covered"]))
            pk_sl_a[arm].append(float(b.get("peak_gpu_slice_alloc_mib", 0.0)))
            pk_sl_r[arm].append(float(b.get("peak_gpu_slice_reserved_mib", 0.0)))
            if "per_layer_visual_tokens" in b and arm not in per_layer_ref:
                per_layer_ref[arm] = [int(x) for x in b["per_layer_visual_tokens"]]

    # Hierarchy: shift -> question mean -> video-equal mean (PRIMARY) & question-level mean.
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
            min_grids_covered=int(min(min_grids_l[a])) if min_grids_l[a] else None,
            per_layer_visual_tokens=per_layer_ref.get(a),
        )
        sm, smed = c74._mean_median(sel_ms_l[a])
        slm, slmed = c74._mean_median(sl_ms_l[a])
        evm, evmed = c74._mean_median(ev_ms_l[a])
        rm, rmed = c74._mean_median(read_ms_l[a])
        measured_per_arm[a] = dict(
            is_estimated=False,
            peak_mem_scope="streaming_single_arm_harness",
            mean_select_ms=sm,
            median_select_ms=smed,
            mean_slice_ms=slm,
            median_slice_ms=slmed,
            mean_evict_ms=evm,
            median_evict_ms=evmed,
            mean_read_ms=rm,
            median_read_ms=rmed,
            max_peak_gpu_slice_alloc_mib=float(np.max(pk_sl_a[a])) if pk_sl_a[a] else None,
            max_peak_gpu_slice_reserved_mib=float(np.max(pk_sl_r[a])) if pk_sl_r[a] else None,
            max_peak_gpu_read_alloc_mib=float(np.max(pk_rd_a[a])) if pk_rd_a[a] else None,
            max_peak_gpu_read_reserved_mib=float(np.max(pk_rd_r[a])) if pk_rd_r[a] else None,
        )

    enc_m, enc_med = c74._mean_median(enc_s_l)
    shw_m, shw_med = c74._mean_median(sh_w_l)
    shsc_m, shsc_med = c74._mean_median(sh_sc_l)
    timing = dict(
        measured_shared=dict(
            is_estimated=False,
            mean_encode_s=enc_m,
            median_encode_s=enc_med,
            mean_shared_full_write_ms=shw_m,
            median_shared_full_write_ms=shw_med,
            mean_shared_score_ms=shsc_m,
            median_shared_score_ms=shsc_med,
            max_peak_gpu_encode_alloc_mib=float(np.max(pk_enc_a)) if pk_enc_a else None,
            max_peak_gpu_encode_reserved_mib=float(np.max(pk_enc_r)) if pk_enc_r else None,
            max_peak_gpu_write_score_alloc_mib=float(np.max(pk_ws_a)) if pk_ws_a else None,
            max_peak_gpu_write_score_reserved_mib=float(np.max(pk_ws_r)) if pk_ws_r else None,
        ),
        measured_per_arm=measured_per_arm,
    )

    # Helper for Holm-adjusted zone contrast family
    def _run_zone_family(specs, holm_key: str) -> dict:
        out_map = {}
        pvals = {}
        for label, za, zb in specs:
            comp = design.paired_zone_contrast(za, zb, videos, video_tie, video_margin, seed=seed)
            out_map[label] = comp
            pvals[label] = comp["p_sign_flip"]
        for label, hp in design.holm_adjust(pvals).items():
            out_map[label][holm_key] = hp
        return out_map

    # Helper for per-group vs uni28 family (m=7)
    def _run_track_vs_uni28(track_arms, holm_key: str) -> dict:
        out_map = {}
        pvals = {}
        for arm in track_arms:
            comp = design.paired_video_arm_comparison(
                arm, "kv_uni28_grid_512", videos, video_tie, video_margin,
                q_tie, q_strict, q_margin, seed=seed, include_per_video=True,
            )
            out_map[arm] = comp
            pvals[arm] = comp["p_sign_flip"]
        for arm, hp in design.holm_adjust(pvals).items():
            out_map[arm][holm_key] = hp
        return out_map

    # Tier 1: Primary confirmatory family (m=2, att256 G3 vs L0-7 & L20-27)
    primary_confirmatory = _run_zone_family(design.PRIMARY_CONFIRMATORY_CONTRASTS, "holm_p_primary")

    # Tier 2: Secondary cross-dataset replication families
    secondary_att256_zone = _run_zone_family(design.SECONDARY_ATT256_ZONE_CONTRASTS, "holm_p_att256_zone")
    secondary_c75_zone = _run_zone_family(design.SECONDARY_C75_ZONE_CONTRASTS, "holm_p_c75_zone")
    secondary_c75_g3 = _run_zone_family(design.SECONDARY_C75_G3_CONTRASTS, "holm_p_c75_g3")
    secondary_l12_19 = _run_zone_family(design.SECONDARY_L12_19_CONTRASTS, "holm_p_l12_19")

    att256_vs_uni28 = _run_track_vs_uni28(design.ATT256_ARMS, "holm_p_att256")
    att128_vs_uni28 = _run_track_vs_uni28(design.ATT128_ARMS, "holm_p_att128")
    drop0_vs_uni28 = _run_track_vs_uni28(design.DROP0_ARMS, "holm_p_drop0")

    # Tier 3: Bootstrap most-sensitive-group stability & Spearman correlations with CIs
    stability = {
        track: design.bootstrap_most_sensitive_group_stability(
            videos, video_tie, video_margin, arms, seed=seed
        )
        for track, arms in design.TRACK_ARMS.items()
    }

    mat_tie = {
        track: np.array(
            [[video_tie[(v, a)] - video_tie[(v, "kv_uni28_grid_512")] for a in arms] for v in videos],
            dtype=np.float64,
        )
        for track, arms in design.TRACK_ARMS.items()
    }
    mat_mg = {
        track: np.array(
            [[video_margin[(v, a)] - video_margin[(v, "kv_uni28_grid_512")] for a in arms] for v in videos],
            dtype=np.float64,
        )
        for track, arms in design.TRACK_ARMS.items()
    }
    cross_track_spearman = {}
    for ta, tb in (("att256", "att128"), ("att256", "drop0"), ("att128", "drop0")):
        cross_track_spearman[f"{ta}_vs_{tb}"] = dict(
            tie=design.bootstrap_spearman_ci(mat_tie[ta], mat_tie[tb], independent=False, seed=seed),
            margin=design.bootstrap_spearman_ci(mat_mg[ta], mat_mg[tb], independent=False, seed=seed),
        )

    cross_dataset_spearman = None
    if c75_ref is not None:
        cross_dataset_spearman = {}
        for track in ("att128", "drop0"):
            c75_mt, c75_mm = _load_c75_group_matrix(c75_ref, track)
            cross_dataset_spearman[f"c76_vs_c75_{track}"] = dict(
                tie=design.bootstrap_spearman_ci(mat_tie[track], c75_mt, independent=True, seed=seed),
                margin=design.bootstrap_spearman_ci(mat_mg[track], c75_mm, independent=True, seed=seed),
            )

    # Tier 3 exploratory subgroup heterogeneity (strictly labeled exploratory)
    def _subgroup_profile(key_fn, use_question_level: bool) -> dict:
        groups_map: dict[str, list] = defaultdict(list)
        if use_question_level:
            for qk, qm in q_meta.items():
                groups_map[str(key_fn(qm))].append(qk)
            out = {}
            for gname in sorted(groups_map.keys()):
                qks = groups_map[gname]
                out[gname] = dict(
                    n_questions=len(qks),
                    n_videos=len({qk[0] for qk in qks}),
                    att256_g3_minus_uni28=float(np.mean([q_tie["kv_att256_g3_512"][qk] - q_tie["kv_uni28_grid_512"][qk] for qk in qks])),
                    att128_g3_minus_uni28=float(np.mean([q_tie["kv_att128_g3_512"][qk] - q_tie["kv_uni28_grid_512"][qk] for qk in qks])),
                    drop0_g3_minus_uni28=float(np.mean([q_tie["kv_drop0_g3_512"][qk] - q_tie["kv_uni28_grid_512"][qk] for qk in qks])),
                    att256_deltas=[
                        float(np.mean([q_tie[a][qk] - q_tie["kv_uni28_grid_512"][qk] for qk in qks]))
                        for a in design.ATT256_ARMS
                    ],
                )
            return out
        for v in videos:
            groups_map[str(key_fn(video_meta[v]))].append(v)
        out = {}
        for gname in sorted(groups_map.keys()):
            vs = groups_map[gname]
            out[gname] = dict(
                n_videos=len(vs),
                att256_g3_minus_uni28=float(np.mean([video_tie[(v, "kv_att256_g3_512")] - video_tie[(v, "kv_uni28_grid_512")] for v in vs])),
                att128_g3_minus_uni28=float(np.mean([video_tie[(v, "kv_att128_g3_512")] - video_tie[(v, "kv_uni28_grid_512")] for v in vs])),
                drop0_g3_minus_uni28=float(np.mean([video_tie[(v, "kv_drop0_g3_512")] - video_tie[(v, "kv_uni28_grid_512")] for v in vs])),
                att256_deltas=[
                    float(np.mean([video_tie[(v, a)] - video_tie[(v, "kv_uni28_grid_512")] for v in vs]))
                    for a in design.ATT256_ARMS
                ],
            )
        return out

    exploratory_subgroups = dict(
        is_exploratory=True,
        by_duration_group=_subgroup_profile(lambda m: m["duration_group"], use_question_level=False),
        by_topic_category=_subgroup_profile(lambda m: m["topic_category"], use_question_level=False),
        by_question_category=_subgroup_profile(lambda m: m["question_category"], use_question_level=True),
        by_num_options=_subgroup_profile(lambda m: m["num_options"], use_question_level=True),
    )

    def _conf_neg(comp: dict, holm_field: str) -> bool:
        lovo_max = comp.get("leave_one_video_out_max_delta")
        return bool(
            comp["delta"] < 0.0
            and comp["ci95"][1] < 0.0
            and comp[holm_field] < 0.05
            and (lovo_max is not None and lovo_max < 0.0)
        )

    p1_ok = _conf_neg(primary_confirmatory["P1_att256_G3_vs_L0_7"], "holm_p_primary")
    p2_ok = _conf_neg(primary_confirmatory["P2_att256_G3_vs_L20_27"], "holm_p_primary")
    att256_zone_ok = bool(
        _conf_neg(secondary_att256_zone["A1_att256_L8_15_vs_L0_7"], "holm_p_att256_zone")
        and _conf_neg(secondary_att256_zone["A2_att256_L8_15_vs_L20_27"], "holm_p_att256_zone")
    )
    c75_zone_drop0_ok = bool(
        _conf_neg(secondary_c75_zone["Z3_drop0_L8_15_vs_L0_7"], "holm_p_c75_zone")
        or _conf_neg(secondary_c75_zone["Z4_drop0_L8_15_vs_L20_27"], "holm_p_c75_zone")
    )
    primary_confirmed = bool((not is_smoke) and p1_ok and p2_ok)
    decision_diagnostics = dict(
        is_smoke=bool(is_smoke),
        confirmatory_allowed=bool(not is_smoke),
        p1_att256_g3_vs_shallow_confirmed=bool((not is_smoke) and p1_ok),
        p2_att256_g3_vs_deep_confirmed=bool((not is_smoke) and p2_ok),
        primary_att256_g3_confirmed=primary_confirmed,
        secondary_att256_zone_both_confirmed=bool((not is_smoke) and att256_zone_ok),
        drop0_only_warning=bool((not is_smoke) and c75_zone_drop0_ok and not (p1_ok or p2_ok)),
        ready_for_cross_model_c77=primary_confirmed,
        note=(
            "SMOKE TEST ONLY: confirmatory decisions disabled."
            if is_smoke
            else "Pre-registered LongVideoBench cross-dataset validation. Do NOT modify hypotheses or sample size post-hoc."
        ),
    )

    return dict(
        dataset="LongVideoBench_val_pure_visual_no_sub",
        n_videos=len(videos),
        n_questions=n_questions,
        budget=design.BUDGET,
        total_layer_budget=design.TOTAL_LAYER_BUDGET,
        primary_metric="video_equal_tie_fraction",
        group_labels=list(design.GROUP_LABELS),
        arms=list(design.ARMS),
        accuracy=accuracy,
        timing=timing,
        primary_confirmatory=primary_confirmatory,
        secondary_att256_zone=secondary_att256_zone,
        secondary_c75_zone=secondary_c75_zone,
        secondary_c75_g3=secondary_c75_g3,
        secondary_l12_19=secondary_l12_19,
        att256_vs_uni28=att256_vs_uni28,
        att128_vs_uni28=att128_vs_uni28,
        drop0_vs_uni28=drop0_vs_uni28,
        stability=stability,
        cross_track_spearman=cross_track_spearman,
        cross_dataset_spearman=cross_dataset_spearman,
        exploratory_subgroups=exploratory_subgroups,
        decision_diagnostics=decision_diagnostics,
    )


def audit(out: Path, *, c75_ref: Path | None = None) -> dict:
    """Offline integrity check on C76 artifacts, budget conservation, grid coverage, and summary."""
    meta = json.loads((out / "run.json").read_bytes())
    is_smoke = bool(meta.get("is_smoke", False))
    expected_ms = {
        track: design.expected_multiset(track) for track in ("att256", "att128", "drop0")
    }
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

        for arm in design.BOUNDED_KV_ARMS:
            b = banks[arm]
            exp_sched = design.layer_budgets(arm, num_layers=design.NUM_LAYERS, base_budget=design.BUDGET, n_vis=n_vis)
            plt = list(b["per_layer_visual_tokens"])
            if plt != exp_sched:
                raise ValueError(f"Per-layer budget mismatch in {vid} {arm}")
            if int(b["visual_layer_tokens"]) != design.TOTAL_LAYER_BUDGET:
                raise ValueError(f"Total visual layer tokens mismatch in {vid} {arm}")
            if int(b["visual_kv_bytes"]) <= 0 or int(b["total_kv_bytes"]) <= int(b["visual_kv_bytes"]):
                raise ValueError(f"Invalid KV byte counts in {vid} {arm}")
            if arm in design.FULL_COVERAGE_ARMS:
                cov = list(b.get("per_layer_grids_covered", []))
                if len(cov) != design.NUM_LAYERS or any(int(x) != design.NUM_GRIDS for x in cov):
                    raise ValueError(f"Temporal coverage violated in {vid} {arm}: {cov}")
            if arm in design.ATT256_ARMS and sorted(plt) != expected_ms["att256"]:
                raise ValueError(f"att256 multiset violated in {vid} {arm}")
            if arm in design.ATT128_ARMS and sorted(plt) != expected_ms["att128"]:
                raise ValueError(f"att128 multiset violated in {vid} {arm}")
            if arm in design.DROP0_ARMS and sorted(plt) != expected_ms["drop0"]:
                raise ValueError(f"drop0 multiset violated in {vid} {arm}")

        # Verify exact row counts and variable-K scores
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

    summary = summarize(cases, c75_ref=c75_ref, is_smoke=is_smoke)
    saved = out / "summary.json"
    if saved.is_file() and json.loads(saved.read_bytes()) != summary:
        raise ValueError("Audit summary.json mismatch")
    return summary


def run(
    out: Path,
    manifest_path: Path,
    *,
    smoke_videos: int | None = None,
    continue_on_error: bool = False,
    c75_ref: Path | None = None,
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
        status="smoke" if is_smoke else "formal_longvideobench",
        is_smoke=is_smoke,
        targets=targets,
        n_videos=len(targets),
        manifest_path=str(manifest_path),
        manifest_sha256=manifest_sha,
        budget=design.BUDGET,
        total_layer_budget=design.TOTAL_LAYER_BUDGET,
        group_labels=list(design.GROUP_LABELS),
        arms=list(design.ARMS),
        schedules={arm: design.layer_budgets(arm) for arm in design.BOUNDED_KV_ARMS},
        model=model_path,
        commit=os.environ["C76_COMMIT"],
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

    # Verify A..E each encode to a single distinct token ID.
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
                case = json.loads(case_path.read_bytes())
                cases.append(case)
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
                    f"peak_ws={case['measured_shared']['peak_gpu_write_score_alloc_mib']:.0f}MiB)",
                    flush=True,
                )
            except Exception as exc:
                if not continue_on_error:
                    raise
                failed_eval[vid] = f"{type(exc).__name__}: {exc}"
                _save_json(failed_path, failed_eval)
                print(f"  [ERROR] {vid}: {type(exc).__name__}: {exc}", flush=True)

    summary = summarize(cases, c75_ref=c75_ref, is_smoke=is_smoke)
    _save_json(out / "summary.json", summary)
    print("C76 DONE" + (" (SMOKE)" if is_smoke else ""), flush=True)
    uni_tf = summary["accuracy"]["kv_uni28_grid_512"]["video_equal_tie_fraction"]
    for arm, st in summary["accuracy"].items():
        d_pp = (st["video_equal_tie_fraction"] - uni_tf) * 100.0
        print(
            f"  {arm:20s}: ve_tie={st['video_equal_tie_fraction']:.4f} ({d_pp:+6.2f}pp) "
            f"q_tie={st['question_level_tie_fraction']:.4f} vkv={st['mean_visual_kv_mib']:.2f}MiB "
            f"min_g={st['min_grids_covered']}",
            flush=True,
        )
    print("PRIMARY CONFIRMATORY (att256, Holm m=2):", flush=True)
    for label, comp in summary["primary_confirmatory"].items():
        print(
            f"  {label:28s}: d={comp['delta']*100:+.2f}pp "
            f"CI=[{comp['ci95'][0]*100:+.2f},{comp['ci95'][1]*100:+.2f}] "
            f"p({comp['p_method']})={comp['p_sign_flip']:.5f} holm={comp['holm_p_primary']:.5f}",
            flush=True,
        )
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="C76 cross-dataset visual KV layer sensitivity (LongVideoBench)")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--smoke-videos", type=int, default=0, help="Engineering smoke test only (>0 disables confirmatory gate)")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--c75-ref", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.audit:
        audit(args.out_dir, c75_ref=args.c75_ref)
        print("C76 audit verified")
    else:
        if args.manifest is None:
            raise ValueError("--manifest is required for evaluation runs")
        run(
            args.out_dir,
            args.manifest,
            smoke_videos=args.smoke_videos if args.smoke_videos > 0 else None,
            continue_on_error=args.continue_on_error,
            c75_ref=args.c75_ref,
        )


if __name__ == "__main__":
    main()
