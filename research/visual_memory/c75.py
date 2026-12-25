"""C75: 7-group x 4-layer dual-track equal-budget visual KV layer sensitivity scan."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from research.visual_memory import (
    c31_benchmark as bm,
    c31_data as data31,
    c55,
    c73,
    c74,
    c75_design as design,
    eval_videomemcomp as vmc,
)


def _save_json(path: Path, payload) -> None:
    c55._save_json(path, payload)


def _write_full_prefix_and_c75_banks(
    runtime,
    prefix_embeds,
    prefix_pos_t,
    v_start: int,
    v_end: int,
    n_vis: int,
) -> tuple[dict[str, dict], dict]:
    """Run one query-agnostic 28-layer full write + saliency scoring, then slice all 15 bounded banks."""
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

    full_idx = np.arange(n_vis, dtype=np.int64)
    full_toks, full_vbytes, full_tbytes = c73._kv_stats(full_kv_list, v_start)
    banks: dict[str, dict] = {
        "full_kv": dict(
            kv_list=full_kv_list,
            mask_hash=c73._layer_mask_hash([full_idx for _ in range(num_layers)]),
            per_layer_visual_tokens=[int(n_vis)] * num_layers,
            visual_layer_tokens=int(full_toks),
            visual_kv_bytes=int(full_vbytes),
            total_kv_bytes=int(full_tbytes),
            select_ms=0.0,
            slice_ms=0.0,
            evict_ms=0.0,
            peak_gpu_slice_alloc_mib=0.0,
            peak_gpu_slice_reserved_mib=0.0,
        )
    }

    for arm in design.BOUNDED_KV_ARMS:
        budgets = design.layer_budgets(
            arm, num_layers=num_layers, base_budget=design.BUDGET, n_vis=n_vis
        )

        t_sel0 = time.perf_counter()
        per_layer_idx = [
            design.select_grid_balanced(saliencies[l_idx], budgets[l_idx])
            for l_idx in range(num_layers)
        ]
        select_ms = (time.perf_counter() - t_sel0) * 1000.0

        c74._reset_cuda_peaks()
        t_sl0 = time.perf_counter()
        kv_list = []
        for l_idx in range(num_layers):
            k_l, v_l = full_kv_list[l_idx]
            if len(per_layer_idx[l_idx]) == n_vis:
                kv_list.append((k_l, v_l))
            else:
                kv_list.append(c73._slice_layer_kv(k_l, v_l, v_start, v_end, per_layer_idx[l_idx]))
        c74._cuda_sync()
        slice_ms = (time.perf_counter() - t_sl0) * 1000.0
        peak_sl_alloc, peak_sl_res = c74._read_cuda_peaks_mib()

        wrapper_tokens = int(v_start) + 1
        actual_per_layer = [int(k_l.shape[2]) - wrapper_tokens for k_l, _ in kv_list]
        vt, vb, tb = c73._kv_stats(kv_list, v_start)
        if actual_per_layer != budgets or vt != design.TOTAL_LAYER_BUDGET:
            raise RuntimeError(
                f"C75 budget invariant failed for {arm}: sum={vt}, expected={design.TOTAL_LAYER_BUDGET}"
            )

        banks[arm] = dict(
            kv_list=kv_list,
            mask_hash=c73._layer_mask_hash(per_layer_idx),
            per_layer_visual_tokens=actual_per_layer,
            visual_layer_tokens=int(vt),
            visual_kv_bytes=int(vb),
            total_kv_bytes=int(tb),
            select_ms=float(select_ms),
            slice_ms=float(slice_ms),
            evict_ms=float(select_ms + slice_ms),
            peak_gpu_slice_alloc_mib=float(peak_sl_alloc),
            peak_gpu_slice_reserved_mib=float(peak_sl_res),
        )

    shared_meta = dict(
        shared_full_write_ms=float(sum(layer_write_ms)),
        shared_score_ms=float(sum(layer_score_ms)),
        layer_write_ms=[float(x) for x in layer_write_ms],
        layer_score_ms=[float(x) for x in layer_score_ms],
        peak_gpu_write_score_alloc_mib=float(peak_ws_alloc),
        peak_gpu_write_score_reserved_mib=float(peak_ws_res),
    )
    return banks, shared_meta


def evaluate_video(vid: str, items: list[dict], runtime) -> dict:
    """Evaluate all 16 C75 arms on one 512-frame Video-MME dev32 video."""
    import torch

    model, proc, sub, option_ids = runtime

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
    if int(grid[0, 0]) != design.NUM_GRIDS or n % design.NUM_GRIDS or width < 50:
        raise ValueError(f"Unexpected 512-frame layout: {vid} {grid} {n}")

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

    banks, shared_meta = _write_full_prefix_and_c75_banks(
        runtime, prefix_embeds, prefix_pos_t, v_start, v_end, n
    )
    shared_meta["encode_s"] = float(encode_s)
    shared_meta["peak_gpu_encode_alloc_mib"] = float(peak_enc_alloc)
    shared_meta["peak_gpu_encode_reserved_mib"] = float(peak_enc_res)

    rows = []
    for item in items:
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
            suf_ids = ids[:, v_end + 1 :]
            suf_embeds = sub["embed_tokens"](suf_ids)
            suf_pos_t = torch.as_tensor(pos[:, :, v_end + 1 :], device=ids.device, dtype=torch.long)

            for arm in design.ARMS:
                bank = banks[arm]
                c74._reset_cuda_peaks()
                vals, read_ms = c73._read_suffix_from_kv_bank(
                    runtime, bank["kv_list"], suf_embeds, suf_pos_t
                )
                peak_r_alloc, peak_r_res = c74._read_cuda_peaks_mib()
                arr = np.asarray(vals, dtype=float)
                tf, sc, ac = design.credit(vals, gt)
                margin = float(arr[gt] - np.delete(arr, gt).max())
                rows.append(
                    dict(
                        video_id=vid,
                        question_id=qid,
                        shift=shift,
                        arm=arm,
                        answer=item["answer"],
                        visual_layer_tokens=int(bank["visual_layer_tokens"]),
                        visual_kv_bytes=int(bank["visual_kv_bytes"]),
                        total_kv_bytes=int(bank["total_kv_bytes"]),
                        mask_hash=bank["mask_hash"],
                        logits=vals,
                        margin=margin,
                        pred=bm.LETTERS[(int(arr.argmax()) - shift) % 4],
                        tie_fraction=float(tf),
                        strict_correct=int(sc),
                        argmax_correct=int(ac),
                        read_ms=float(read_ms),
                        peak_gpu_read_alloc_mib=float(peak_r_alloc),
                        peak_gpu_read_reserved_mib=float(peak_r_res),
                        position_hash=pos_hash,
                    )
                )

    banks_meta = {
        arm: {k: v for k, v in bank.items() if k != "kv_list"}
        for arm, bank in banks.items()
    }
    banks.clear()
    return dict(
        video=vid,
        grid=grid.tolist(),
        n=int(n),
        v_start=int(v_start),
        v_end=int(v_end),
        measured_shared=shared_meta,
        banks=banks_meta,
        rows=rows,
    )


def summarize(cases: list[dict], seed: int = design.SEED) -> dict:
    """Aggregate 16-arm accuracy, sensitivity curves, Holm tests, cross-track consistency, and timing."""
    by_video_arm: dict[tuple[str, str], list[float]] = {}
    by_video_margin_arm: dict[tuple[str, str], list[float]] = {}
    tie_vals = {arm: [] for arm in design.ARMS}
    strict_vals = {arm: [] for arm in design.ARMS}
    argmax_vals = {arm: [] for arm in design.ARMS}
    shift0_tie = {arm: [] for arm in design.ARMS}
    margins = {arm: [] for arm in design.ARMS}
    vis_toks = {arm: [] for arm in design.ARMS}
    vis_kv_b = {arm: [] for arm in design.ARMS}
    tot_kv_b = {arm: [] for arm in design.ARMS}
    read_ms_l = {arm: [] for arm in design.ARMS}
    peak_r_alloc_l = {arm: [] for arm in design.ARMS}
    peak_r_res_l = {arm: [] for arm in design.ARMS}
    sel_ms_l = {arm: [] for arm in design.ARMS}
    sl_ms_l = {arm: [] for arm in design.ARMS}
    ev_ms_l = {arm: [] for arm in design.ARMS}
    peak_sl_alloc_l = {arm: [] for arm in design.ARMS}
    peak_sl_res_l = {arm: [] for arm in design.ARMS}
    est_1q_l = {arm: [] for arm in design.ARMS}
    est_3q_l = {arm: [] for arm in design.ARMS}
    q_tie = {arm: {} for arm in design.ARMS}
    q_strict = {arm: {} for arm in design.ARMS}
    margins_by_q = {arm: {} for arm in design.ARMS}
    per_layer_ref = {}

    enc_s_l: list[float] = []
    sh_w_l: list[float] = []
    sh_sc_l: list[float] = []
    pk_enc_a_l: list[float] = []
    pk_enc_r_l: list[float] = []
    pk_ws_a_l: list[float] = []
    pk_ws_r_l: list[float] = []
    layer_w_mat: list[list[float]] = []
    layer_sc_mat: list[list[float]] = []

    for case in cases:
        vid = case["video"]
        ms = case.get("measured_shared", {})
        enc_s_l.append(float(ms.get("encode_s", 0.0)))
        sh_w_l.append(float(ms.get("shared_full_write_ms", 0.0)))
        sh_sc_l.append(float(ms.get("shared_score_ms", 0.0)))
        pk_enc_a_l.append(float(ms.get("peak_gpu_encode_alloc_mib", 0.0)))
        pk_enc_r_l.append(float(ms.get("peak_gpu_encode_reserved_mib", 0.0)))
        pk_ws_a_l.append(float(ms.get("peak_gpu_write_score_alloc_mib", 0.0)))
        pk_ws_r_l.append(float(ms.get("peak_gpu_write_score_reserved_mib", 0.0)))
        lw = [float(x) for x in ms.get("layer_write_ms", [])]
        lsc = [float(x) for x in ms.get("layer_score_ms", [])]
        if lw:
            layer_w_mat.append(lw)
        if lsc:
            layer_sc_mat.append(lsc)

        banks = case.get("banks", {})
        row_reads_by_arm: dict[str, list[float]] = {arm: [] for arm in design.ARMS}
        for r in case["rows"]:
            arm = r["arm"]
            if arm not in tie_vals:
                raise ValueError(f"Unknown arm {arm}")
            tf = float(r["tie_fraction"])
            sc = int(r["strict_correct"])
            ac = int(r["argmax_correct"])
            mg = float(r["margin"])
            tie_vals[arm].append(tf)
            strict_vals[arm].append(sc)
            argmax_vals[arm].append(ac)
            if int(r["shift"]) == 0:
                shift0_tie[arm].append(tf)
            margins[arm].append(mg)
            vis_toks[arm].append(int(r["visual_layer_tokens"]))
            vis_kv_b[arm].append(int(r["visual_kv_bytes"]))
            tot_kv_b[arm].append(int(r["total_kv_bytes"]))
            rm = float(r["read_ms"])
            read_ms_l[arm].append(rm)
            row_reads_by_arm[arm].append(rm)
            peak_r_alloc_l[arm].append(float(r.get("peak_gpu_read_alloc_mib", 0.0)))
            peak_r_res_l[arm].append(float(r.get("peak_gpu_read_reserved_mib", 0.0)))
            by_video_arm.setdefault((vid, arm), []).append(tf)
            by_video_margin_arm.setdefault((vid, arm), []).append(mg)
            qk = (vid, r["question_id"])
            q_tie[arm].setdefault(qk, []).append(tf)
            q_strict[arm].setdefault(qk, []).append(sc)
            margins_by_q[arm].setdefault(qk, []).append(mg)

        for arm in design.ARMS:
            b = banks.get(arm, {})
            sel_ms = float(b.get("select_ms", 0.0))
            sl_ms = float(b.get("slice_ms", 0.0))
            ev_ms = float(b.get("evict_ms", sel_ms + sl_ms))
            sel_ms_l[arm].append(sel_ms)
            sl_ms_l[arm].append(sl_ms)
            ev_ms_l[arm].append(ev_ms)
            peak_sl_alloc_l[arm].append(float(b.get("peak_gpu_slice_alloc_mib", 0.0)))
            peak_sl_res_l[arm].append(float(b.get("peak_gpu_slice_reserved_mib", 0.0)))
            plt = b.get("per_layer_visual_tokens")
            if plt is not None and arm not in per_layer_ref:
                per_layer_ref[arm] = [int(x) for x in plt]

            sh_w = float(ms.get("shared_full_write_ms", 0.0))
            sh_sc = 0.0 if arm == "full_kv" else float(ms.get("shared_score_ms", 0.0))
            mean_r = float(np.mean(row_reads_by_arm[arm])) if row_reads_by_arm[arm] else 0.0
            est_1q_l[arm].append(sh_w + sh_sc + ev_ms + mean_r)
            est_3q_l[arm].append((sh_w + sh_sc + ev_ms) / 3.0 + mean_r)

    mib = float(1024 * 1024)
    videos = sorted({c["video"] for c in cases})
    accuracy = {}
    measured_per_arm = {}
    estimated_per_arm = {}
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
            per_layer_visual_tokens=per_layer_ref.get(arm),
        )
        sm, smed = c74._mean_median(sel_ms_l[arm])
        slm, slmed = c74._mean_median(sl_ms_l[arm])
        evm, evmed = c74._mean_median(ev_ms_l[arm])
        rm, rmed = c74._mean_median(read_ms_l[arm])
        measured_per_arm[arm] = dict(
            is_estimated=False,
            peak_mem_scope="harness_resident_not_standalone",
            mean_select_ms=sm,
            median_select_ms=smed,
            mean_slice_ms=slm,
            median_slice_ms=slmed,
            mean_evict_ms=evm,
            median_evict_ms=evmed,
            mean_read_ms=rm,
            median_read_ms=rmed,
            mean_peak_gpu_slice_alloc_mib=float(np.mean(peak_sl_alloc_l[arm])) if peak_sl_alloc_l[arm] else None,
            max_peak_gpu_slice_alloc_mib=float(np.max(peak_sl_alloc_l[arm])) if peak_sl_alloc_l[arm] else None,
            mean_peak_gpu_slice_reserved_mib=float(np.mean(peak_sl_res_l[arm])) if peak_sl_res_l[arm] else None,
            max_peak_gpu_slice_reserved_mib=float(np.max(peak_sl_res_l[arm])) if peak_sl_res_l[arm] else None,
            mean_peak_gpu_read_alloc_mib=float(np.mean(peak_r_alloc_l[arm])) if peak_r_alloc_l[arm] else None,
            max_peak_gpu_read_alloc_mib=float(np.max(peak_r_alloc_l[arm])) if peak_r_alloc_l[arm] else None,
            mean_peak_gpu_read_reserved_mib=float(np.mean(peak_r_res_l[arm])) if peak_r_res_l[arm] else None,
            max_peak_gpu_read_reserved_mib=float(np.max(peak_r_res_l[arm])) if peak_r_res_l[arm] else None,
        )
        e1m, e1med = c74._mean_median(est_1q_l[arm])
        e3m, e3med = c74._mean_median(est_3q_l[arm])
        estimated_per_arm[arm] = dict(
            is_estimated=True,
            estimated_post_write_lm_1q_ms_mean=e1m,
            estimated_post_write_lm_1q_ms_median=e1med,
            estimated_post_write_lm_3q_ms_mean=e3m,
            estimated_post_write_lm_3q_ms_median=e3med,
        )

    enc_m, enc_med = c74._mean_median(enc_s_l)
    shw_m, shw_med = c74._mean_median(sh_w_l)
    shsc_m, shsc_med = c74._mean_median(sh_sc_l)
    timing = dict(
        measured_shared=dict(
            is_estimated=False,
            peak_mem_scope="harness_resident_not_standalone",
            mean_encode_s=enc_m,
            median_encode_s=enc_med,
            mean_shared_full_write_ms=shw_m,
            median_shared_full_write_ms=shw_med,
            mean_shared_score_ms=shsc_m,
            median_shared_score_ms=shsc_med,
            mean_layer_write_ms=[float(x) for x in np.mean(layer_w_mat, axis=0).tolist()] if layer_w_mat else None,
            mean_layer_score_ms=[float(x) for x in np.mean(layer_sc_mat, axis=0).tolist()] if layer_sc_mat else None,
            mean_peak_gpu_encode_alloc_mib=float(np.mean(pk_enc_a_l)) if pk_enc_a_l else None,
            max_peak_gpu_encode_alloc_mib=float(np.max(pk_enc_a_l)) if pk_enc_a_l else None,
            mean_peak_gpu_encode_reserved_mib=float(np.mean(pk_enc_r_l)) if pk_enc_r_l else None,
            max_peak_gpu_encode_reserved_mib=float(np.max(pk_enc_r_l)) if pk_enc_r_l else None,
            mean_peak_gpu_write_score_alloc_mib=float(np.mean(pk_ws_a_l)) if pk_ws_a_l else None,
            max_peak_gpu_write_score_alloc_mib=float(np.max(pk_ws_a_l)) if pk_ws_a_l else None,
            mean_peak_gpu_write_score_reserved_mib=float(np.mean(pk_ws_r_l)) if pk_ws_r_l else None,
            max_peak_gpu_write_score_reserved_mib=float(np.max(pk_ws_r_l)) if pk_ws_r_l else None,
        ),
        measured_per_arm=measured_per_arm,
        estimated_per_arm=estimated_per_arm,
        caveat=(
            "Shared full-prefix write/score timings and harness-resident GPU peaks are NOT standalone "
            "deployment latency or VRAM; estimated_* fields are arithmetic sums excluding visual encoding "
            "and scheduling overhead."
        ),
    )

    att128_vs_uni28 = {}
    att128_pvals = {}
    for arm in design.ATT128_ARMS:
        comp = design.paired_video_comparison(
            arm, "kv_uni28_grid_512", videos, by_video_arm, q_tie, q_strict, margins_by_q, seed=seed
        )
        att128_vs_uni28[arm] = comp
        att128_pvals[arm] = comp["p_sign_flip"]
    for arm, hp in design.holm_adjust(att128_pvals).items():
        att128_vs_uni28[arm]["holm_p_att128"] = hp

    drop0_vs_uni28 = {}
    drop0_pvals = {}
    for arm in design.DROP0_ARMS:
        comp = design.paired_video_comparison(
            arm, "kv_uni28_grid_512", videos, by_video_arm, q_tie, q_strict, margins_by_q, seed=seed
        )
        drop0_vs_uni28[arm] = comp
        drop0_pvals[arm] = comp["p_sign_flip"]
    for arm, hp in design.holm_adjust(drop0_pvals).items():
        drop0_vs_uni28[arm]["holm_p_drop0"] = hp

    primary_zone_contrasts = {}
    pz_pvals = {}
    for label, za, zb in design.PRIMARY_ZONE_CONTRASTS:
        comp = design.paired_zone_contrast(za, zb, videos, by_video_arm, by_video_margin_arm, seed=seed)
        primary_zone_contrasts[label] = comp
        pz_pvals[label] = comp["p_sign_flip"]
    for label, hp in design.holm_adjust(pz_pvals).items():
        primary_zone_contrasts[label]["holm_p_zone"] = hp

    secondary_zone_contrasts = {}
    sz_pvals = {}
    for label, za, zb in design.SECONDARY_ZONE_CONTRASTS:
        comp = design.paired_zone_contrast(za, zb, videos, by_video_arm, by_video_margin_arm, seed=seed)
        secondary_zone_contrasts[label] = comp
        sz_pvals[label] = comp["p_sign_flip"]
    for label, hp in design.holm_adjust(sz_pvals).items():
        secondary_zone_contrasts[label]["holm_p_zone_sec"] = hp

    att_d_tie = [float(att128_vs_uni28[a]["delta"]) for a in design.ATT128_ARMS]
    drp_d_tie = [float(drop0_vs_uni28[a]["delta"]) for a in design.DROP0_ARMS]
    att_d_m = [float(att128_vs_uni28[a]["mean_delta_margin"]) for a in design.ATT128_ARMS]
    drp_d_m = [float(drop0_vs_uni28[a]["mean_delta_margin"]) for a in design.DROP0_ARMS]
    sp_tie = design.spearman_rank_corr(att_d_tie, drp_d_tie)
    sp_margin = design.spearman_rank_corr(att_d_m, drp_d_m)

    cross_track_consistency = dict(
        group_labels=list(design.GROUP_LABELS),
        att128_deltas_tie=att_d_tie,
        drop0_deltas_tie=drp_d_tie,
        att128_deltas_margin=att_d_m,
        drop0_deltas_margin=drp_d_m,
        spearman_tie=sp_tie,
        spearman_margin=sp_margin,
        att128_most_sensitive_group=design.GROUP_LABELS[int(np.argmin(att_d_tie))],
        att128_least_sensitive_group=design.GROUP_LABELS[int(np.argmax(att_d_tie))],
        drop0_most_sensitive_group=design.GROUP_LABELS[int(np.argmin(drp_d_tie))],
        drop0_least_sensitive_group=design.GROUP_LABELS[int(np.argmax(drp_d_tie))],
    )

    def _has_contiguous_loo_neg_pair(arm_list: tuple[str, ...], comp_map: dict) -> bool:
        for g in range(len(arm_list) - 1):
            c0 = comp_map[arm_list[g]]
            c1 = comp_map[arm_list[g + 1]]
            l0 = c0["leave_one_video_out_max_delta"]
            l1 = c1["leave_one_video_out_max_delta"]
            if (l0 is not None and l0 < 0.0) and (l1 is not None and l1 < 0.0):
                return True
        return False

    def _zone_neg_sig(label: str) -> bool:
        c = primary_zone_contrasts[label]
        return bool(c["delta"] < 0.0 and c["ci95"][1] < 0.0 and c["holm_p_zone"] < 0.05)

    att_contig = _has_contiguous_loo_neg_pair(design.ATT128_ARMS, att128_vs_uni28)
    drp_contig = _has_contiguous_loo_neg_pair(design.DROP0_ARMS, drop0_vs_uni28)
    tracks_ok = bool(
        (sp_tie is not None and sp_tie >= 0.70)
        and (sp_margin is not None and sp_margin >= 0.70)
    )
    att_zone_sig = bool(_zone_neg_sig("Z1_att128_L8_15_vs_L0_7") or _zone_neg_sig("Z2_att128_L8_15_vs_L20_27"))
    drp_zone_sig = bool(_zone_neg_sig("Z3_drop0_L8_15_vs_L0_7") or _zone_neg_sig("Z4_drop0_L8_15_vs_L20_27"))
    gap_warning = bool(drp_zone_sig and not att_contig)
    ready_c76 = bool(tracks_ok and att_contig and (att_zone_sig or drp_zone_sig))

    decision_diagnostics = dict(
        att128_has_contiguous_loo_neg_pair=att_contig,
        drop0_has_contiguous_loo_neg_pair=drp_contig,
        tracks_consistent=tracks_ok,
        att128_zone_holm_sig=att_zone_sig,
        drop0_zone_holm_sig=drp_zone_sig,
        gap_artifact_warning=gap_warning,
        ready_for_cross_model_c76=ready_c76,
        note=(
            "Exploratory dev32 sensitivity mapping only. Do NOT hand-fit new layer schedules on dev32; "
            "if ready_for_cross_model_c76 is True, proceed to cross-model replication before unsealing "
            "held-out videos."
        ),
    )

    return dict(
        n_videos=len(videos),
        budget=design.BUDGET,
        total_layer_budget=design.TOTAL_LAYER_BUDGET,
        primary_metric="tie_fraction",
        group_labels=list(design.GROUP_LABELS),
        arms=list(design.ARMS),
        accuracy=accuracy,
        timing=timing,
        att128_vs_uni28=att128_vs_uni28,
        drop0_vs_uni28=drop0_vs_uni28,
        primary_zone_contrasts=primary_zone_contrasts,
        secondary_zone_contrasts=secondary_zone_contrasts,
        cross_track_consistency=cross_track_consistency,
        decision_diagnostics=decision_diagnostics,
    )


def compare_with_ref(
    c75_out: Path,
    ref_source: Path,
    ref_kind: str = "auto",
    strict_logits: bool = False,
) -> dict:
    """Verify exact alignment of C75's 2 anchor arms against a C74 or C73 dir/.tar.gz."""
    c75_meta, c75_cases = c74._load_cases_from_source(c75_out)
    ref_meta, ref_cases = c74._load_cases_from_source(ref_source)

    if c75_meta["targets"] != ref_meta["targets"]:
        raise ValueError("C75 vs reference target video list mismatch")

    ref_arms = set(ref_meta.get("arms", ()))
    if ref_kind == "auto":
        if "kv_uni28_grid_512" in ref_arms:
            ref_kind = "c74"
        elif "kv_uni_grid_512" in ref_arms:
            ref_kind = "c73"
        else:
            raise ValueError(f"Cannot auto-detect ref_kind from arms: {sorted(ref_arms)}")

    if ref_kind == "c74":
        overlap_map = design.C74_OVERLAP_MAP
    elif ref_kind == "c73":
        overlap_map = design.C73_OVERLAP_MAP
    else:
        raise ValueError(f"Unsupported ref_kind: {ref_kind!r}")

    arms_report = {}
    for c75_arm, ref_arm in overlap_map.items():
        r75 = c74._index_rows(c75_cases, c75_arm)
        rref = c74._index_rows(ref_cases, ref_arm)
        keys = sorted(r75.keys())
        if keys != sorted(rref.keys()):
            raise ValueError(f"Row key mismatch between {c75_arm} and {ref_arm}")

        n = len(keys)
        mh_ok = ph_ok = vt_ok = vb_ok = tb_ok = flips = 0
        max_dl = 0.0
        dl_vals: list[float] = []
        tf75, tfref = [], []
        sc75, scref = [], []
        ac75, acref = [], []
        m75, mref = [], []
        for k in keys:
            a, b = r75[k], rref[k]
            if a["mask_hash"] == b["mask_hash"]:
                mh_ok += 1
            if a["position_hash"] == b["position_hash"]:
                ph_ok += 1
            if int(a["visual_layer_tokens"]) == int(b["visual_layer_tokens"]):
                vt_ok += 1
            if int(a["visual_kv_bytes"]) == int(b["visual_kv_bytes"]):
                vb_ok += 1
            if int(a["total_kv_bytes"]) == int(b["total_kv_bytes"]):
                tb_ok += 1
            if a["pred"] != b["pred"]:
                flips += 1
            diff = np.abs(np.asarray(a["logits"], dtype=np.float64) - np.asarray(b["logits"], dtype=np.float64))
            max_dl = max(max_dl, float(diff.max()))
            dl_vals.extend(float(x) for x in diff.tolist())
            tf75.append(float(a["tie_fraction"]))
            tfref.append(float(b["tie_fraction"]))
            sc75.append(int(a["strict_correct"]))
            scref.append(int(b["strict_correct"]))
            ac75.append(int(a["argmax_correct"]))
            acref.append(int(b["argmax_correct"]))
            m75.append(float(a["margin"]))
            mref.append(float(b["margin"]))

        if mh_ok != n or ph_ok != n or vt_ok != n or vb_ok != n or tb_ok != n:
            raise ValueError(
                f"Alignment mismatch for {c75_arm} vs {ref_arm}: "
                f"mh={mh_ok}/{n}, ph={ph_ok}/{n}, vt={vt_ok}/{n}, vb={vb_ok}/{n}, tb={tb_ok}/{n}"
            )
        if strict_logits and max_dl > 0.0:
            raise ValueError(f"Strict logit check failed for {c75_arm} vs {ref_arm}: max|dlogit|={max_dl}")

        arms_report[f"{c75_arm}_vs_{ref_arm}"] = dict(
            n_rows=n,
            mask_hash_matched=mh_ok,
            position_hash_matched=ph_ok,
            visual_layer_tokens_matched=vt_ok,
            visual_kv_bytes_matched=vb_ok,
            total_kv_bytes_matched=tb_ok,
            max_abs_logit_diff=float(max_dl),
            mean_abs_logit_diff=float(np.mean(dl_vals)) if dl_vals else 0.0,
            n_pred_flips=int(flips),
            delta_tie_fraction=float(np.mean(tf75) - np.mean(tfref)),
            delta_strict_correct=int(sum(sc75) - sum(scref)),
            delta_argmax_correct=int(sum(ac75) - sum(acref)),
            delta_mean_margin=float(np.mean(m75) - np.mean(mref)),
        )

    return dict(
        ref_kind=ref_kind,
        c75_gpu=c75_meta.get("gpu"),
        ref_gpu=ref_meta.get("gpu"),
        c75_commit=c75_meta.get("commit"),
        ref_commit=ref_meta.get("commit"),
        strict_logits=bool(strict_logits),
        n_videos=len(c75_meta["targets"]),
        arms=arms_report,
    )


def audit(out: Path, ref_path: Path | None = None, strict_ref_logits: bool = False) -> dict:
    """Offline integrity check on C75 artifacts, budget multisets, summary, and optional ref parity."""
    meta = json.loads((out / "run.json").read_bytes())
    cases = []
    expected_att_ms = sorted([128] * 4 + [576] * 24)
    expected_drp_ms = sorted([0] * 4 + [597] * 16 + [598] * 8)

    for vid in meta["targets"]:
        case = json.loads((out / f"case_{vid}.json").read_bytes())
        if case["video"] != vid:
            raise ValueError(f"Video id mismatch: {vid}")
        expected_rows = 3 * 4 * len(design.ARMS)
        if len(case["rows"]) != expected_rows:
            raise ValueError(f"Row count mismatch for {vid}: {len(case['rows'])} != {expected_rows}")

        banks = case["banks"]
        n_vis = int(case["n"])
        for arm in design.BOUNDED_KV_ARMS:
            if arm not in banks:
                raise ValueError(f"Missing bank metadata for {vid} {arm}")
            b_meta = banks[arm]
            expected_sched = design.layer_budgets(arm, num_layers=design.NUM_LAYERS, base_budget=design.BUDGET, n_vis=n_vis)
            plt = list(b_meta["per_layer_visual_tokens"])
            if plt != expected_sched:
                raise ValueError(f"Per-layer budget mismatch in {vid} {arm}")
            if int(b_meta["visual_layer_tokens"]) != design.TOTAL_LAYER_BUDGET:
                raise ValueError(f"Total layer tokens mismatch in {vid} {arm}")
            if int(b_meta["visual_kv_bytes"]) <= 0:
                raise ValueError(f"Non-positive visual_kv_bytes in {vid} {arm}")
            if int(b_meta["total_kv_bytes"]) <= int(b_meta["visual_kv_bytes"]):
                raise ValueError(f"total_kv_bytes <= visual_kv_bytes in {vid} {arm}")
            if arm in design.ATT128_ARMS and (sorted(plt) != expected_att_ms or any(x <= 0 for x in plt)):
                raise ValueError(f"att128 multiset/contiguity violated in {vid} {arm}")
            if arm in design.DROP0_ARMS and sorted(plt) != expected_drp_ms:
                raise ValueError(f"drop0 multiset violated in {vid} {arm}")

        seen_arms = set()
        for r in case["rows"]:
            arm = r["arm"]
            seen_arms.add(arm)
            vals = r["logits"]
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"Non-finite logits in {vid} {r['question_id']} {arm}")
            gt = (bm.LETTERS.index(r["answer"]) + int(r["shift"])) % 4
            tf, sc, ac = design.credit(vals, gt)
            arr = np.asarray(vals, dtype=float)
            margin = float(arr[gt] - np.delete(arr, gt).max())
            if (
                abs(tf - float(r["tie_fraction"])) > 1e-12
                or sc != int(r["strict_correct"])
                or ac != int(r["argmax_correct"])
                or abs(margin - float(r["margin"])) > 1e-12
            ):
                raise ValueError(f"Metric mismatch in {vid} {r['question_id']} {arm}")
            vt = int(r["visual_layer_tokens"])
            if arm in design.BOUNDED_KV_ARMS and vt != design.TOTAL_LAYER_BUDGET:
                raise ValueError(f"Row budget mismatch in {vid} {arm}: {vt} != {design.TOTAL_LAYER_BUDGET}")
            if arm in banks:
                if vt != int(banks[arm]["visual_layer_tokens"]):
                    raise ValueError(f"Row vs bank token mismatch in {vid} {arm}")
                if int(r["visual_kv_bytes"]) != int(banks[arm]["visual_kv_bytes"]):
                    raise ValueError(f"Row vs bank visual_kv_bytes mismatch in {vid} {arm}")
                if int(r["total_kv_bytes"]) != int(banks[arm]["total_kv_bytes"]):
                    raise ValueError(f"Row vs bank total_kv_bytes mismatch in {vid} {arm}")

        if seen_arms != set(design.ARMS):
            raise ValueError(f"Arm set mismatch in {vid}: {sorted(seen_arms)}")
        cases.append(case)

    summary = summarize(cases)
    saved = out / "summary.json"
    if saved.exists() and json.loads(saved.read_bytes()) != summary:
        raise ValueError("Audit summary mismatch")

    if ref_path is not None:
        alignment = compare_with_ref(out, ref_path, strict_logits=strict_ref_logits)
        align_path = out / "ref_alignment.json"
        if align_path.exists():
            saved_align = json.loads(align_path.read_bytes())
            saved_cmp = {k: v for k, v in saved_align.items() if k != "strict_logits"}
            recomp_cmp = {k: v for k, v in alignment.items() if k != "strict_logits"}
            if saved_cmp != recomp_cmp:
                raise ValueError("Audit ref_alignment.json mismatch")
        else:
            _save_json(align_path, alignment)
    return summary


def run(out: Path) -> dict:
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    data_dir = Path(os.getenv("DATA_ROOT", "/root/autodl-tmp/datasets"))
    manifest = Path(os.getenv("MANIFEST_512F", str(data_dir / "videomme_unseen_long32_512f.jsonl")))
    if data31.digest(manifest.read_bytes()) != data31.DEV32_MANIFEST_SHA256:
        raise ValueError("C75 requires the original Video-MME dev32 512f manifest (unseen videos stay sealed)")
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
        group_labels=list(design.GROUP_LABELS),
        arms=list(design.ARMS),
        schedules={arm: design.layer_budgets(arm) for arm in design.BOUNDED_KV_ARMS},
        model=model_path,
        commit=os.environ["C75_COMMIT"],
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
    print("C75 DONE", flush=True)
    uni_tf = summary["accuracy"]["kv_uni28_grid_512"]["tie_fraction"]
    for arm, stats in summary["accuracy"].items():
        d_pp = (stats["tie_fraction"] - uni_tf) * 100.0
        print(
            f"  {arm:20s}: tie={stats['tie_fraction']:.4f} ({d_pp:+6.2f}pp vs uni28) "
            f"strict={stats['strict_accuracy']:.4f} margin={stats['mean_margin']:+.4f} "
            f"vkv={stats['mean_visual_kv_mib']:.2f}MiB",
            flush=True,
        )
    cc = summary["cross_track_consistency"]
    print(
        f"CROSS-TRACK: spearman_tie={cc['spearman_tie']} spearman_margin={cc['spearman_margin']} "
        f"most_sens(att128/drop0)={cc['att128_most_sensitive_group']}/{cc['drop0_most_sensitive_group']}",
        flush=True,
    )
    print("PRIMARY ZONE CONTRASTS (Holm m=4):", flush=True)
    for label, comp in summary["primary_zone_contrasts"].items():
        print(
            f"  {label:28s}: d={comp['delta']*100:+.2f}pp "
            f"CI=[{comp['ci95'][0]*100:+.2f},{comp['ci95'][1]*100:+.2f}] "
            f"p({comp['p_method']})={comp['p_sign_flip']:.5f} holm={comp['holm_p_zone']:.5f}",
            flush=True,
        )
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="C75 7-group x 4-layer dual-track equal-budget visual KV layer sensitivity scan"
    )
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--compare-ref", type=Path, default=None)
    parser.add_argument("--strict-ref-logits", action="store_true")
    args = parser.parse_args(argv)
    if args.audit:
        audit(args.out_dir, ref_path=args.compare_ref, strict_ref_logits=args.strict_ref_logits)
        print("C75 audit verified")
    else:
        run(args.out_dir)
        if args.compare_ref is not None:
            align = compare_with_ref(
                args.out_dir, args.compare_ref, strict_logits=args.strict_ref_logits
            )
            _save_json(args.out_dir / "ref_alignment.json", align)
            print("C75 reference alignment verified")


if __name__ == "__main__":
    main()
