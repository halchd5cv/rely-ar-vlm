"""Controlled C11/C12 rerun. Legacy summary remains available for the 6977c9b archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import csv
from types import SimpleNamespace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research.visual_memory.a1_oracle_headroom import DEV32_MANIFEST_SHA256, apply_teacher_positions
from research.visual_memory.eval_position_controls import LETTERS, base, load_dev32

from research.visual_memory.c11_decompose_dev32 import build_position_variant

MODES = ("orig", "T33")

DEFAULT_METHODS = ("full", "merge_1900", "uniform_1900", "stc_1900",
                   "fluxmem_cap1900", "videomemcomp", "merge_3800")
LIMIT = 104 * 2**20


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_fluxmem_visual_slice(
    comp_embeds: Any,
    comp_pos: Any,
    prefix_len: int,
    suffix_len: int,
) -> tuple[Any, Any]:
    """Extract the compressed visual segment between unchanged prefix and suffix."""
    total_len = int(comp_embeds.shape[1])
    k_vis = total_len - int(prefix_len) - int(suffix_len)
    if k_vis <= 0:
        raise ValueError(f"Invalid FluxMem compressed visual length k_vis={k_vis}")
    end = int(prefix_len) + k_vis
    return comp_embeds[:, prefix_len:end, :], comp_pos[:, :, prefix_len:end]


def splice_visual_and_prompt(
    pre_embeds: Any,
    vis_embeds: Any,
    post_embeds: Any,
    pre_pos: Any,
    vis_pos: Any,
    post_pos: Any,
) -> tuple[Any, Any]:
    """Splice compressed visual embeddings & 3D positions into a question prompt."""
    import torch

    full_embeds = torch.cat([pre_embeds, vis_embeds, post_embeds], dim=1)
    full_pos = torch.cat([pre_pos, vis_pos, post_pos], dim=2)
    if int(full_embeds.shape[1]) != int(full_pos.shape[2]):
        raise ValueError(f"Length mismatch: embeds={full_embeds.shape[1]} vs pos={full_pos.shape[2]}")
    return full_embeds, full_pos


def _prefill_from_embeds(submods: dict[str, Any], embeds: Any, pos: Any, option_ids: dict[str, int]) -> tuple[dict[str, float], float]:
    import torch

    has_cuda = torch.cuda.is_available()
    attn = torch.ones((1, int(embeds.shape[1])), device=embeds.device, dtype=torch.long)
    if has_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    lm_out = submods["language_model"](inputs_embeds=embeds, attention_mask=attn, position_ids=pos, use_cache=False)
    logits = submods["lm_head"](lm_out.last_hidden_state[:, -1:, :])[0, -1, :]
    if has_cuda:
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return {k: float(logits[tid].detach().cpu().item()) for k, tid in option_ids.items()}, ms


def _record_row(
    vid: str,
    q: str,
    mode: str,
    shift: int,
    method: str,
    answer: str,
    logits: dict[str, float],
    answer_ms: float,
    kept_vis: int,
    pos_arr: np.ndarray,
) -> dict[str, Any]:
    vals = np.array([logits[k] for k in LETTERS], dtype=float)
    gt = (LETTERS.index(answer) + shift) % 4
    return {
        "video_id": vid,
        "question_id": q,
        "mode": mode,
        "shift": shift,
        "arm": method,
        "answer": answer,
        "pred": LETTERS[(int(vals.argmax()) - shift) % 4],
        "logits": vals.tolist(),
        "correct": int(vals.argmax() == gt),
        "margin": float(vals[gt] - np.delete(vals, gt).max()),
        "answer_ms": float(answer_ms),
        "kept_vis_tokens": int(kept_vis),
        "position_hash": sha256_bytes(pos_arr.tobytes()),
    }


def summarize(rows: list[dict[str, Any]], video_stats: list[dict[str, Any]], methods: Sequence[str]) -> dict[str, Any]:
    if "resident_bytes" in video_stats[0]:
        return controlled_summary(rows, video_stats, methods)
    by_key = {(r["video_id"], r["question_id"], r["mode"], r["arm"], r["shift"]): r for r in rows}
    if len(by_key) != len(rows):
        raise ValueError("Duplicate prediction key")
    q_keys = sorted({(r["video_id"], r["question_id"]) for r in rows})
    vids = sorted({v for v, _ in q_keys})

    arms_summary: dict[str, Any] = {}
    for method in methods:
        m_stats = [s for s in video_stats if s["arm"] == method]
        for mode in MODES:
            for tag, shifts in (("all4", (0, 1, 2, 3)), ("held123", (1, 2, 3))):
                vals = [by_key[v, q, mode, method, s]["correct"] for v, q in q_keys for s in shifts]
                margins = [by_key[v, q, mode, method, s]["margin"] for v, q in q_keys for s in shifts]
                ans_ms = [by_key[v, q, mode, method, s]["answer_ms"] for v, q in q_keys for s in shifts]
                arms_summary.setdefault(f"{method}__{mode}", {})[tag] = {
                    "acc_pct": round(100.0 * float(np.mean(vals)), 2),
                    "mean_margin": round(float(np.mean(margins)), 6),
                    "answer_ms_med": round(float(np.median(ans_ms)), 2),
                }
        arms_summary[method] = {
            "kept_vis_mean": round(float(np.mean([s["kept_vis_tokens"] for s in m_stats])), 2),
            "write_ms_med": round(float(np.median([s["write_ms"] for s in m_stats])), 2),
            "final_kv_mib_mean": round(float(np.mean([s["final_kv_mib"] for s in m_stats])), 2),
            "process_kv_peak_mib_max": round(float(max(s["process_kv_peak_mib"] for s in m_stats)), 2),
        }
    return {"videos": len(vids), "questions": len(q_keys), "arms": arms_summary}


def finish_cache(vmc, sub, pkv, fcs, logic_pos, probe, engine):
    # Tri-hybrid allocates unequal per-layer lengths within one total budget.
    layers = len(fcs)
    pkv, fcs, _ = vmc._compress_kv_cache(
        language_model=sub["language_model"], embed_tokens=sub["embed_tokens"],
        pkv=pkv, fusion_counts=fcs, logic_pos=logic_pos, probe_fn=probe)
    lengths = [engine._cache_get_seq_len(pkv, i) for i in range(layers)]
    if sum(lengths) > vmc.kv_budget_per_layer * layers or lengths != [x.numel() for x in fcs]:
        raise ValueError("VideoMemComp final cache budget or fusion count mismatch")
    return pkv, fcs, lengths


def capped_flux(features, positions):
    """Explicit post-selection control. Preserve sequence order, never pad."""
    import torch
    n = features.shape[1]
    if n != positions.shape[-1] or n == 0:
        raise ValueError("Invalid FluxMem output")
    ids = torch.as_tensor(np.linspace(0, n-1, min(n, 1900), dtype=np.int64), device=features.device)
    return features.index_select(1, ids), positions.index_select(2, ids)


def tensor_bytes(*tensors):
    return sum({x.untyped_storage().data_ptr(): x.untyped_storage().nbytes() for x in tensors}.values())


def _run_videomemcomp_video(
    vmc: Any,
    submods: dict[str, Any],
    first_ids: Any,
    first_embeds: Any,
    first_pos: Any,
    cfg: Any,
    start_write: float,
    post_start: int,
    prompt_specs: list[tuple[str, int, Any, Any, str]],
    option_ids: dict[str, int],
    vid: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    from research.visual_memory import eval_videomemcomp as evmc

    has_cuda = torch.cuda.is_available()
    layers = submods["language_model"].layers
    num_layers = len(layers)
    device = first_embeds.device
    v_start = getattr(cfg, "vision_start_token_id", None)
    v_end = getattr(cfg, "vision_end_token_id", None)
    v_pad = getattr(cfg, "video_token_id", None)

    if has_cuda:
        torch.cuda.synchronize()
    chunks, st1 = vmc._build_stage1_chunks(
        inputs_embeds=first_embeds,
        position_ids=first_pos,
        input_ids=first_ids,
        vision_start_id=v_start,
        vision_end_id=v_end,
        video_token_id=v_pad,
    )
    if chunks[-1]["is_video"]:
        raise ValueError("Expected trailing non-video suffix chunk in VideoMemComp")
    pkv = evmc._cache_create(config=getattr(submods["language_model"], "config", cfg))
    fcs = [torch.empty((0,), device=device, dtype=torch.float32) for _ in range(num_layers)]
    logic_pos = 0
    obs_peak_live = 0

    def _probe(_stage: str, *, primary_cache: Any = None, extra_caches: Sequence[Any] = ()) -> None:
        nonlocal obs_peak_live
        target = pkv if primary_cache is None else primary_cache
        obs_peak_live = max(obs_peak_live, evmc._measure_live_kv_storage_bytes(target, *extra_caches))

    for ch in chunks[:-1]:
        if ch["is_video"] and int(ch["embeds"].shape[1]) > 1:
            if sum(evmc._cache_get_seq_len(pkv, i) for i in range(num_layers)) > int(vmc.kv_budget_per_layer) * num_layers:
                pkv, fcs, _ = vmc._compress_kv_cache(
                    language_model=submods["language_model"],
                    embed_tokens=submods["embed_tokens"],
                    pkv=pkv,
                    fusion_counts=fcs,
                    logic_pos=logic_pos,
                    probe_fn=_probe,
                )
        _probe("step")
        h = ch["embeds"]
        p_chunk = ch["pos_ids"]
        fc_chunk = ch["fusion_counts"]
        if p_chunk.numel() > 0:
            logic_pos = max(logic_pos, int(p_chunk.max().item()) + 1)
        pe = submods["language_model"].rotary_emb(h, p_chunk)
        q_len = int(h.shape[1])
        for li, layer in enumerate(layers):
            past_len = evmc._cache_get_seq_len(pkv, li)
            comb_fc = torch.cat([fcs[li], fc_chunk])
            bias = vmc._build_streaming_attention_mask(
                q_len=q_len, past_len=past_len, combined_fusion_counts=comb_fc, device=device, dtype=h.dtype
            )
            cpos = torch.arange(past_len, past_len + q_len, device=device, dtype=torch.long)
            h = vmc._call_decoder_layer(
                layer, h, attention_mask=bias, past_key_values=pkv, position_embeddings=pe, cache_position=cpos, use_cache=True
            )
        fcs = [torch.cat([fc, fc_chunk]) for fc in fcs]
    pkv, fcs, lengths = finish_cache(vmc, submods, pkv, fcs, logic_pos, _probe, evmc)
    if has_cuda:
        torch.cuda.synchronize()
    write_ms = (time.perf_counter() - start_write) * 1000.0
    final_kv_bytes = evmc._measure_live_kv_storage_bytes(pkv)
    resident = final_kv_bytes + tensor_bytes(*fcs)
    if final_kv_bytes <= 0 or resident > LIMIT:
        raise ValueError(f"VideoMemComp resident bytes {resident} exceed {LIMIT}")
    kept_vis = int(st1["stage1_kept_vis_tokens"])
    del chunks, ch, h, pe, bias, comb_fc, fc_chunk

    rows: list[dict[str, Any]] = []
    norm_fn = getattr(submods["language_model"], "norm", None)
    for q, shift, ids, raw_pos, answer in prompt_specs:
        if not torch.equal(ids[:, :post_start], first_ids[:, :post_start]):
            raise ValueError("Prefix mismatch across questions/shifts")

        for mode in MODES:
            if has_cuda:
                torch.cuda.synchronize()
            tq0 = time.perf_counter()
            visual_np = (ids[0] == int(cfg.video_token_id)).cpu().numpy()
            suf_embeds = submods["embed_tokens"](ids[:, post_start:])
            suf_pos_np = apply_teacher_positions(raw_pos, visual_np, mode)[:, :, post_start:]
            suf_pos = torch.as_tensor(suf_pos_np, device=device)
            pkv_q = evmc._cache_clone(pkv, num_layers, config=getattr(submods["language_model"], "config", cfg))
            fcs_q = [fc.clone() for fc in fcs]
            h = suf_embeds
            pe = submods["language_model"].rotary_emb(h, suf_pos)
            q_len = int(h.shape[1])
            fc_suf = torch.ones((q_len,), device=device, dtype=torch.float32)
            for li, layer in enumerate(layers):
                past_len = evmc._cache_get_seq_len(pkv_q, li)
                comb_fc = torch.cat([fcs_q[li], fc_suf])
                bias = vmc._build_streaming_attention_mask(
                    q_len=q_len, past_len=past_len, combined_fusion_counts=comb_fc, device=device, dtype=h.dtype
                )
                cpos = torch.arange(past_len, past_len + q_len, device=device, dtype=torch.long)
                h = vmc._call_decoder_layer(
                    layer, h, attention_mask=bias, past_key_values=pkv_q, position_embeddings=pe, cache_position=cpos, use_cache=True
                )
            if norm_fn is not None:
                h = norm_fn(h)
            raw_l = submods["lm_head"](h[:, -1:, :])[0, -1, :]
            if has_cuda:
                torch.cuda.synchronize()
            logits = {k: float(raw_l[tid].detach().cpu().item()) for k, tid in option_ids.items()}
            ans_ms = (time.perf_counter() - tq0) * 1000.0
            _probe("answer", extra_caches=(pkv_q,))
            del pkv_q, fcs_q, h, bias, pe, comb_fc
            rows.append(_record_row(vid, q, mode, shift, "videomemcomp", answer, logits, ans_ms, kept_vis, suf_pos_np))
    vstat = {
        "video_id": vid,
        "arm": "videomemcomp",
        "write_ms": float(write_ms),
        "kept_vis_tokens": kept_vis,
        "resident_bytes": resident,
        "layer_tokens": lengths,
        "final_kv_mib": float(final_kv_bytes / 2**20),
        "process_kv_peak_mib": float(max(obs_peak_live, final_kv_bytes) / 2**20),
    }
    return rows, vstat


def run_method(method, model, sub, processor, grid, px, specs, option_ids, vid, flux_repo):
    import torch
    from research.visual_memory import eval_fluxmem as eflux, eval_stc as estc, eval_videomemcomp as evmc

    device = model.device
    tid = int(model.config.video_token_id)
    first_ids, first_pos = specs[0][2:4]
    slots = torch.where(first_ids[0] == tid)[0]
    start, end = int(slots[0]), int(slots[-1])+1
    n = len(slots)
    if end-start != n:
        raise ValueError("Noncontiguous video tokens")
    # Only supply the common prefix through vision_end to the writer.
    prefix = first_ids[:, :end+1]
    cfg = SimpleNamespace(video_token_id=tid)
    for boundary in ("vision_start", "vision_end"):
        token_id = getattr(model.config, boundary+"_token_id", None)
        if token_id is None:
            token_id = processor.tokenizer.convert_tokens_to_ids("<|"+boundary+"|>")
        setattr(cfg, boundary+"_token_id", int(token_id))
    if int(prefix[0,-1]) != cfg.vision_end_token_id:
        raise ValueError("Missing vision_end")
    for _, _, ids, pos, _ in specs:
        if not torch.equal(ids[:, :end+1], prefix) or not np.array_equal(pos[:,:,:end+1], first_pos[:,:,:end+1]):
            raise ValueError("Question-dependent video prefix")
    if method == "fluxmem_cap1900":
        flux = eflux._load_fluxmem_class(flux_repo)(
            vision_start_token_id=int(cfg.vision_start_token_id),
            vision_end_token_id=int(cfg.vision_end_token_id),
            short_term_frames=2, mid_term_frames=4)
        original_otsu = flux._otsu_threshold

        def cpu_otsu(values, *args, **kwargs):
            # CUDA histc has no deterministic implementation.
            result = original_otsu(values.cpu(), *args, **kwargs)
            return result.to(values.device) if torch.is_tensor(result) else result

        flux._otsu_threshold = cpu_otsu
    if method == "stc_1900":
        stc = estc.STCEngine(cacher_strategy="selective", cache_interval=2, update_token_ratio=0.25,
                             selector_metric="cosine", prune_strategy="gaussian", channel_keep_ratio=0.5,
                             encode_chunk_size=1, token_cap=1900)
    torch.cuda.synchronize()
    start_write = time.perf_counter()
    if method == "stc_1900":
        feats, _ = stc.encode_video_with_cacher(model=model, submods=sub, pixel_values_videos=px,
                                               video_grid_thw=grid, dtype=torch.bfloat16)
        feats = feats.to(device=device, dtype=torch.bfloat16)
    else:
        encoded = model.get_video_features(px, grid) if hasattr(model, "get_video_features") else sub["visual"](px, grid_thw=grid)
        feats = base._unwrap_visual_features(encoded).to(device=device, dtype=torch.bfloat16)
        del encoded
    if len(feats) != n:
        raise ValueError("Video grid mismatch")
    if method in ("videomemcomp", "fluxmem_cap1900"):
        emb = sub["embed_tokens"](prefix).clone()
        emb[0,start:end] = feats
        pos = torch.as_tensor(first_pos[:,:,:end+1], device=device)
        del feats
        if method == "videomemcomp":
            vmc = evmc.VideoMemCompEngine(drop_threshold=0.5, in_frame_threshold=0.75,
                kv_budget_per_layer=1750, budget_strategy="tri_hybrid")
            return _run_videomemcomp_video(vmc, sub, prefix, emb, pos, cfg,
                                           start_write, end, specs, option_ids, vid)
        dummy = torch.zeros((1, 1, emb.shape[1], 1), device=device, dtype=emb.dtype)
        ce, _, cp, _, _ = flux.process_memory_streaming(
            hidden_states=emb, position_ids=pos, position_embeddings=(dummy, dummy),
            input_ids=prefix, video_grid_thw=grid, pair_distance_threshold=1.0 - 0.32)
        visual, coords = extract_fluxmem_visual_slice(ce, cp, start, 1)
        before = int(visual.shape[1])
        visual, coords = capped_flux(visual, coords)
        del ce, cp, emb, dummy, _, pos
    else:
        before = n
        if method == "full":
            idx = np.arange(n)
        elif method == "uniform_1900":
            idx = np.linspace(0, n-1, 1900, dtype=np.int64)
        elif method == "stc_1900":
            idx = stc.prune_visual_tokens_torch(feats, num_grids=int(grid[0,0])).cpu().numpy()
        else:
            idx, feats = base._run_candidate_selection_and_merge(
                vis_feats=feats, timestamps=base._build_timestamps_from_grid(n, grid),
                spatial_hw=base._infer_post_merge_hw(n, grid), num_tgrids=int(grid[0,0]),
                cap=int(method.split("_")[1]))
        idx = np.sort(idx)
        if len(np.unique(idx)) != len(idx) or idx[0] < 0 or idx[-1] >= n:
            raise ValueError("Invalid kept indices")
        visual = feats[torch.as_tensor(idx, device=device)].unsqueeze(0)
        coords = torch.as_tensor(first_pos[:,:,start:end][:,:,idx].copy(), device=device)
        del feats
    torch.cuda.synchronize()
    write_ms = 1000*(time.perf_counter()-start_write)
    k = int(visual.shape[1])
    resident = tensor_bytes(visual, coords)
    if method not in ("full", "merge_3800") and (resident > LIMIT or k > 1900):
        raise ValueError(f"{method} exceeds resource cap")
    stats = dict(video_id=vid, arm=method, kept_vis_tokens=k, write_ms=write_ms,
                 resident_bytes=resident, before_cap=before, final_kv_mib=None, process_kv_peak_mib=None)
    rows = []
    for q, shift, ids, raw, answer in specs:
        for mode in MODES:
            for kind in (("keep", "visual_1d", "no_hw") if method.startswith("merge_") else ("keep",)):
                torch.cuda.synchronize()
                tq = time.perf_counter()
                text = apply_teacher_positions(raw, (ids[0] == tid).cpu().numpy(), mode)
                pre = sub["embed_tokens"](ids[:,:start])
                post = sub["embed_tokens"](ids[:,end:])
                pre_pos = torch.as_tensor(text[:,:,:start], device=device)
                post_pos = torch.as_tensor(text[:,:,end:], device=device)
                e, p = splice_visual_and_prompt(pre, visual, post, pre_pos, coords, post_pos)
                arm = method
                if kind != "keep":
                    mask = np.zeros(p.shape[-1], bool)
                    mask[start:start+k] = True
                    ref = p.cpu().numpy()
                    variant = build_position_variant(ref, mask, np.ones_like(mask), "orig", kind)
                    np.testing.assert_array_equal(variant[:,:,~mask], ref[:,:,~mask])
                    p = torch.as_tensor(variant, device=device)
                    arm = method.replace("merge", kind)
                logits, _ = _prefill_from_embeds(sub, e, p, option_ids)
                ms = (time.perf_counter()-tq)*1000
                rows.append(_record_row(vid, q, mode, shift, arm, answer, logits, ms, k, p.cpu().numpy()))
                del e, p
    return rows, stats


def controlled_summary(rows, stats, methods):
    vids = sorted({r["video_id"] for r in rows})
    arms = list(methods) + [f"{kind}_{cap}" for cap in (1900,3800) for kind in ("visual_1d","no_hw")
                            if f"merge_{cap}" in methods]
    keys = {(r["video_id"], r["question_id"], r["shift"], r["mode"], r["arm"]) for r in rows}
    questions = {(r["video_id"], r["question_id"]) for r in rows}
    expected = {(v, q, s, m, a) for v, q in questions for s in range(4) for m in MODES for a in arms}
    if (not vids or any(sum(v == vid for v, q in questions) != 3 for vid in vids)
            or len(keys) != len(rows) or keys != expected):
        raise ValueError("Missing or duplicate scores")
    if any(not np.isfinite([*r["logits"], r["margin"], r["answer_ms"]]).all() for r in rows):
        raise ValueError("Nonfinite scores")
    metrics = {}
    for arm in arms:
        for mode in MODES:
            group = [r for r in rows if r["arm"] == arm and r["mode"] == mode]
            if len(group) != 12*len(vids):
                raise ValueError("Invalid mode counts")
            metrics[arm+"__"+mode] = dict(
                acc_pct=100*float(np.mean([r["correct"] for r in group])),
                held_pct=100*float(np.mean([r["correct"] for r in group if r["shift"]])),
                answer_ms_median=float(np.median([r["answer_ms"] for r in group])))
    resources = {}
    for method in methods:
        subset = [s for s in stats if s["arm"] == method]
        if sorted(s["video_id"] for s in subset) != vids:
            raise ValueError("Missing resource stats")
        resources[method] = dict(
            write_ms_median=float(np.median([s["write_ms"] for s in subset])),
            max_resident_mib=max(s["resident_bytes"] for s in subset)/2**20,
            max_allocated_mib=max(s["peak_allocated_bytes"] for s in subset)/2**20,
            max_increment_mib=max(s["peak_increment_bytes"] for s in subset)/2**20)
    return dict(videos=len(vids), metrics=metrics, resources=resources)


def evaluate_video(vid_idx, vid, items, model, processor, sub, option_ids, methods, fluxmem_repo, out):
    import torch
    from PIL import Image

    ckpt_jsonl = out / f"video_{vid_idx:02d}.jsonl"
    ckpt_stats = out / f"video_{vid_idx:02d}_stats.json"
    if ckpt_jsonl.exists() and ckpt_stats.exists():
        rows = [json.loads(s) for s in ckpt_jsonl.read_text().splitlines()]
        stats = json.loads(ckpt_stats.read_text())
        controlled_summary(rows, stats, methods)
        if {r["video_id"] for r in rows} != {vid}:
            raise ValueError("Checkpoint video mismatch")
        return rows, stats

    torch.manual_seed(42)
    np.random.seed(42)
    tid = int(model.config.video_token_id)
    frames = [Image.open(p).convert("RGB") for p in items[0]["frame_paths"]]

    # Build all 12 prompt input_ids + raw mRoPE positions (3 questions x 4 shifts)
    prompt_specs: list[tuple[str, int, Any, Any, str]] = []
    first_inputs = None
    for qi, item in enumerate(items):
        q = str(item["question_id"])
        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            shift = int(perm["shift"])
            text = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": base.build_mcqa_prompt(item["question"], perm["options"])}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if first_inputs is None:
                first_inputs = processor(text=[text], videos=[frames], padding=True, return_tensors="pt").to(model.device)
                ids = first_inputs["input_ids"]
                grid = first_inputs["video_grid_thw"]
                seconds = first_inputs.get("second_per_grid_ts")
                n_vis = int((ids[0] == tid).sum().item())
            else:
                ids = base._build_prompt_ids_from_video_meta(
                    processor=processor, tokenizer=processor.tokenizer, video_tid=tid,
                    prompt_text=base.build_mcqa_prompt(item["question"], perm["options"]),
                    total_vis=n_vis, device=model.device,
                )
            raw_pos = base._compute_video_rope_position_ids(
                sub["get_rope_index"], input_ids=ids, attention_mask=torch.ones_like(ids),
                video_grid_thw=grid, second_per_grid_ts=seconds, mm_token_type_ids=base._video_type_ids(ids, tid),
            ).cpu().numpy()
            prompt_specs.append((q, shift, ids, raw_pos, item["answer"]))
    del frames

    px = first_inputs.pop("pixel_values_videos").to(dtype=torch.bfloat16)
    del first_inputs
    rows, stats = [], []
    # Rotate method order across videos. Each method runs its own visual encoder.
    offset = (vid_idx - 1) % len(methods)
    for method in methods[offset:]+methods[:offset]:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        result, stat = run_method(method, model, sub, processor, grid, px, prompt_specs,
                                  option_ids, vid, fluxmem_repo)
        stat["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        stat["peak_increment_bytes"] = stat["peak_allocated_bytes"] - before
        rows.extend(result)
        stats.append(stat)
        print(vid, method, len(result), "scores", flush=True)
    controlled_summary(rows, stats, methods)
    ckpt_jsonl.write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in rows))
    ckpt_stats.write_text(json.dumps(stats, indent=2, allow_nan=False))
    return rows, stats



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--fluxmem-repo", type=Path, default=Path("/root/autodl-tmp/baselines_2026/FluxMem"))
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--external-sha256", help="Pre-frozen independent 32-video manifest")
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.use_deterministic_algorithms(True, warn_only=False)
    digest = sha256_bytes(args.manifest.read_bytes())
    if digest != (args.external_sha256 or DEV32_MANIFEST_SHA256):
        raise ValueError("Unexpected manifest digest")
    if args.external_sha256:
        registry = base.REPO_ROOT / "docs/research/cycle2-stage1/long_registry.csv"
        known = {r["video_id"] for r in csv.DictReader(registry.read_text().splitlines())}
        if any(json.loads(s)["video_id"] in known for s in args.manifest.read_text(encoding="utf8").splitlines() if s.strip()):
            raise ValueError("External set overlaps registered Video-MME long videos")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(DEFAULT_METHODS):
        raise ValueError("Unknown or duplicated method")
    if args.max_videos is not None and not 1 <= args.max_videos <= 32:
        raise ValueError("Expected 1 to 32 videos")
    groups = load_dev32(args.manifest)
    vids = sorted(groups)[: args.max_videos] if args.max_videos else sorted(groups)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "commit": base._git_head_short(base.REPO_ROOT),
        "model": args.model_name,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "attention": "sdpa",
        "precision": "bfloat16",
        "deterministic": True,
        "manifest_sha256": digest,
        "protocol": "fixed-text-resource-v2",
        "max_videos": args.max_videos,
        "strict_algorithms": torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled(),
        "external": bool(args.external_sha256),
        "methods": methods,
    }
    if "fluxmem_cap1900" in methods:
        src = args.fluxmem_repo / "models/qwen2-5-vl/src/qwen2_5_vl_fluxmem"
        meta["flux_source"] = {n:sha256_bytes((src/n).read_bytes()) for n in ("utils.py","fluxmem.py")}
    config = args.out_dir / "run.json"
    if any(args.out_dir.iterdir()) and (not config.exists() or json.loads(config.read_bytes()) != meta):
        raise ValueError("Use a new output folder for a different run")
    config.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    sub = base._resolve_qwen_vl_submodules(model)
    option_ids = {k: int(processor.tokenizer.encode(k, add_special_tokens=False)[-1]) for k in LETTERS}

    all_rows, all_stats = [], []
    with torch.inference_mode():
        for i, vid in enumerate(vids, 1):
            r, st = evaluate_video(
                i, vid, sorted(groups[vid], key=lambda x: x["question_id"]),
                model, processor, sub, option_ids, methods, args.fluxmem_repo, args.out_dir,
            )
            all_rows.extend(r)
            all_stats.extend(st)
            print(f"[{i}/{len(vids)}] {vid}: {len(r)} rows", flush=True)

    summary = summarize(all_rows, all_stats, methods)
    summary["peak_allocated_bytes"] = max(s["peak_allocated_bytes"] for s in all_stats)
    if len(vids) == 32 and tuple(methods) == DEFAULT_METHODS:
        from research.visual_memory.c12_statistics import analyze
        analyze(all_rows, args.out_dir)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
