"""C12 paired 4-permutation {orig, T33} evaluation of Uniform, STC, FluxMem, and VideoMemComp on dev32.

Aligns 100% with c11_decompose_dev32 (RTX 6000D, SDPA, bf16, 4 cyclic shifts, orig & T33)
and separates per-video write cost from per-question answer prefill cost.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research.visual_memory.a1_oracle_headroom import DEV32_MANIFEST_SHA256, apply_teacher_positions
from research.visual_memory.eval_position_controls import LETTERS, base, load_dev32

MODES = ("orig", "T33")
DEFAULT_METHODS = ("uniform_1900", "stc_1900", "fluxmem", "videomemcomp")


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


def _run_videomemcomp_video(
    vmc: Any,
    submods: dict[str, Any],
    first_ids: Any,
    first_embeds: Any,
    first_pos: Any,
    cfg: Any,
    tokenizer: Any,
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
    t0 = time.perf_counter()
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
    if has_cuda:
        torch.cuda.synchronize()
    write_ms = (time.perf_counter() - t0) * 1000.0
    final_kv_bytes, _, _ = evmc._measure_kv_cache_stats(pkv)
    kept_vis = int(st1["stage1_kept_vis_tokens"])

    rows: list[dict[str, Any]] = []
    norm_fn = getattr(submods["language_model"], "norm", None)
    for q, shift, ids, raw_pos, answer in prompt_specs:
        if not torch.equal(ids[:, :post_start], first_ids[:, :post_start]):
            raise ValueError("Prefix mismatch across questions/shifts")
        suf_embeds = submods["embed_tokens"](ids[:, post_start:])
        visual_np = (ids[0] == int(cfg.video_token_id)).cpu().numpy()
        for mode in MODES:
            suf_pos_np = apply_teacher_positions(raw_pos, visual_np, mode)[:, :, post_start:]
            suf_pos = torch.as_tensor(suf_pos_np, device=device)
            pkv_q = evmc._cache_clone(pkv, num_layers, config=getattr(submods["language_model"], "config", cfg))
            fcs_q = [fc.clone() for fc in fcs]
            if has_cuda:
                torch.cuda.synchronize()
            tq0 = time.perf_counter()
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
            ans_ms = (time.perf_counter() - tq0) * 1000.0
            logits = {k: float(raw_l[tid].detach().cpu().item()) for k, tid in option_ids.items()}
            rows.append(_record_row(vid, q, mode, shift, "videomemcomp", answer, logits, ans_ms, kept_vis, suf_pos_np))
    vstat = {
        "video_id": vid,
        "arm": "videomemcomp",
        "write_ms": float(write_ms),
        "kept_vis_tokens": kept_vis,
        "final_kv_mib": float(final_kv_bytes / 2**20),
        "process_kv_peak_mib": float(max(obs_peak_live, final_kv_bytes) / 2**20),
    }
    return rows, vstat


def evaluate_video(
    vid_idx: int,
    vid: str,
    items: list[dict[str, Any]],
    model: Any,
    processor: Any,
    sub: dict[str, Any],
    option_ids: dict[str, int],
    methods: Sequence[str],
    fluxmem_repo: Path,
    out: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import torch
    from PIL import Image
    from research.visual_memory import eval_fluxmem as eflux
    from research.visual_memory import eval_stc as estc
    from research.visual_memory import eval_videomemcomp as evmc

    ckpt_jsonl = out / f"video_{vid_idx:02d}.jsonl"
    ckpt_stats = out / f"video_{vid_idx:02d}_stats.json"
    if ckpt_jsonl.exists() and ckpt_stats.exists():
        rows = [json.loads(s) for s in ckpt_jsonl.read_text(encoding="utf8").splitlines() if s.strip()]
        stats = json.loads(ckpt_stats.read_text(encoding="utf8"))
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
    first_ids = prompt_specs[0][2]
    vis_mask_first = first_ids[0] == tid
    slots_first = torch.nonzero(vis_mask_first, as_tuple=True)[0]
    pre_start = int(slots_first[0].item())
    post_start = int(slots_first[-1].item()) + 1

    all_rows: list[dict[str, Any]] = []
    vstats: list[dict[str, Any]] = []
    need_full_vit = any(m in methods for m in ("uniform_1900", "fluxmem", "videomemcomp"))
    if need_full_vit:
        torch.cuda.synchronize()
        tv0 = time.perf_counter()
        enc = model.get_video_features(px, grid) if hasattr(model, "get_video_features") else sub["visual"](px, grid_thw=grid)
        full_feats = base._unwrap_visual_features(enc).to(device=model.device, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        full_vit_ms = (time.perf_counter() - tv0) * 1000.0

    # 1) Uniform 1900
    if "uniform_1900" in methods:
        u_idx = np.linspace(0, n_vis - 1, num=min(1900, n_vis), dtype=np.int64)
        u_feats = full_feats[torch.as_tensor(u_idx, device=model.device, dtype=torch.long)]
        for q, shift, ids, raw_pos, ans in prompt_specs:
            vis_np = (ids[0] == tid).cpu().numpy()
            keep = ~vis_np
            keep[np.flatnonzero(vis_np)[u_idx]] = True
            pre_e = sub["embed_tokens"](ids[:, :pre_start])
            post_e = sub["embed_tokens"](ids[:, post_start:])
            for mode in MODES:
                pos_np = apply_teacher_positions(raw_pos, vis_np, mode)[:, :, keep]
                p_t = torch.as_tensor(pos_np, device=model.device)
                e, p = splice_visual_and_prompt(pre_e, u_feats.unsqueeze(0), post_e, p_t[:, :, :pre_start], p_t[:, :, pre_start : pre_start + len(u_idx)], p_t[:, :, pre_start + len(u_idx) :])
                logits, ms = _prefill_from_embeds(sub, e, p, option_ids)
                all_rows.append(_record_row(vid, q, mode, shift, "uniform_1900", ans, logits, ms, len(u_idx), pos_np))
        kv_mib = float(len(u_idx) * 2 * len(sub["language_model"].layers) * 4 * 128 * 2 / 2**20)
        vstats.append({"video_id": vid, "arm": "uniform_1900", "write_ms": full_vit_ms, "kept_vis_tokens": len(u_idx), "final_kv_mib": kv_mib, "process_kv_peak_mib": kv_mib})

    # 2) STC 1900
    if "stc_1900" in methods:
        stc = estc.STCEngine(cacher_strategy="selective", cache_interval=2, update_token_ratio=0.25, selector_metric="cosine", prune_strategy="gaussian", channel_keep_ratio=0.5, encode_chunk_size=1, token_cap=1900)
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        stc_feats, _ = stc.encode_video_with_cacher(model=model, submods=sub, pixel_values_videos=px, video_grid_thw=grid, dtype=torch.bfloat16)
        stc_feats = stc_feats.to(device=model.device, dtype=torch.bfloat16)
        kept_rel = stc.prune_visual_tokens_torch(stc_feats, num_grids=int(grid[0, 0].item())).cpu().numpy()
        torch.cuda.synchronize()
        stc_write_ms = (time.perf_counter() - ts0) * 1000.0
        stc_kept = stc_feats[torch.as_tensor(kept_rel, device=model.device, dtype=torch.long)]
        for q, shift, ids, raw_pos, ans in prompt_specs:
            vis_np = (ids[0] == tid).cpu().numpy()
            keep = ~vis_np
            keep[np.flatnonzero(vis_np)[kept_rel]] = True
            pre_e = sub["embed_tokens"](ids[:, :pre_start])
            post_e = sub["embed_tokens"](ids[:, post_start:])
            for mode in MODES:
                pos_np = apply_teacher_positions(raw_pos, vis_np, mode)[:, :, keep]
                p_t = torch.as_tensor(pos_np, device=model.device)
                e, p = splice_visual_and_prompt(pre_e, stc_kept.unsqueeze(0), post_e, p_t[:, :, :pre_start], p_t[:, :, pre_start : pre_start + len(kept_rel)], p_t[:, :, pre_start + len(kept_rel) :])
                logits, ms = _prefill_from_embeds(sub, e, p, option_ids)
                all_rows.append(_record_row(vid, q, mode, shift, "stc_1900", ans, logits, ms, len(kept_rel), pos_np))
        kv_mib = float(len(kept_rel) * 2 * len(sub["language_model"].layers) * 4 * 128 * 2 / 2**20)
        vstats.append({"video_id": vid, "arm": "stc_1900", "write_ms": stc_write_ms, "kept_vis_tokens": len(kept_rel), "final_kv_mib": kv_mib, "process_kv_peak_mib": kv_mib})

    # 3) FluxMem
    if "fluxmem" in methods:
        FluxCls = eflux._load_fluxmem_class(fluxmem_repo)
        v_start = getattr(model.config, "vision_start_token_id", None)
        if v_start is None:
            v_start = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        v_end = getattr(model.config, "vision_end_token_id", None)
        if v_end is None:
            v_end = processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        flux = FluxCls(
            vision_start_token_id=int(v_start),
            vision_end_token_id=int(v_end),
            short_term_frames=2,
            mid_term_frames=4,
        )
        first_emb = sub["embed_tokens"](first_ids).clone()
        first_emb[0, vis_mask_first] = full_feats
        dummy_pe = torch.zeros((1, 1, first_emb.shape[1], 1), device=model.device, dtype=full_feats.dtype)
        torch.cuda.synchronize()
        tf0 = time.perf_counter()
        comp_e, _, comp_p, _, _ = flux.process_memory_streaming(
            hidden_states=first_emb,
            position_ids=torch.as_tensor(prompt_specs[0][3], device=model.device),
            position_embeddings=(dummy_pe, dummy_pe),
            input_ids=first_ids,
            video_grid_thw=grid,
            pair_distance_threshold=1.0 - 0.32,
        )
        torch.cuda.synchronize()
        flux_write_ms = full_vit_ms + (time.perf_counter() - tf0) * 1000.0
        suf_len = int(first_ids.shape[1]) - post_start
        flux_vis_e, flux_vis_p = extract_fluxmem_visual_slice(comp_e, comp_p, pre_start, suf_len)
        k_flux = int(flux_vis_e.shape[1])
        for q, shift, ids, raw_pos, ans in prompt_specs:
            vis_np = (ids[0] == tid).cpu().numpy()
            pre_e = sub["embed_tokens"](ids[:, :pre_start])
            post_e = sub["embed_tokens"](ids[:, post_start:])
            for mode in MODES:
                pos_full = torch.as_tensor(apply_teacher_positions(raw_pos, vis_np, mode), device=model.device)
                e, p = splice_visual_and_prompt(pre_e, flux_vis_e, post_e, pos_full[:, :, :pre_start], flux_vis_p, pos_full[:, :, post_start:])
                logits, ms = _prefill_from_embeds(sub, e, p, option_ids)
                all_rows.append(_record_row(vid, q, mode, shift, "fluxmem", ans, logits, ms, k_flux, p.cpu().numpy()))
        kv_mib = float(k_flux * 2 * len(sub["language_model"].layers) * 4 * 128 * 2 / 2**20)
        vstats.append({"video_id": vid, "arm": "fluxmem", "write_ms": flux_write_ms, "kept_vis_tokens": k_flux, "final_kv_mib": kv_mib, "process_kv_peak_mib": kv_mib})

    # 4) VideoMemComp
    if "videomemcomp" in methods:
        vmc = evmc.VideoMemCompEngine(drop_threshold=0.5, in_frame_threshold=0.75, kv_budget_per_layer=1750, budget_strategy="tri_hybrid")
        first_emb = sub["embed_tokens"](first_ids).clone()
        first_emb[0, vis_mask_first] = full_feats
        vmc_rows, vmc_stat = _run_videomemcomp_video(
            vmc, sub, first_ids, first_emb, torch.as_tensor(prompt_specs[0][3], device=model.device),
            model.config, processor.tokenizer, post_start, prompt_specs, option_ids, vid,
        )
        vmc_stat["write_ms"] += full_vit_ms
        all_rows.extend(vmc_rows)
        vstats.append(vmc_stat)

    ckpt_jsonl.write_text("\n".join(json.dumps(r, allow_nan=False) for r in all_rows) + "\n", encoding="utf8")
    ckpt_stats.write_text(json.dumps(vstats, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return all_rows, vstats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--fluxmem-repo", type=Path, default=Path("/root/autodl-tmp/baselines_2026/FluxMem"))
    parser.add_argument("--max-videos", type=int, default=None)
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.use_deterministic_algorithms(True, warn_only=True)
    if sha256_bytes(args.manifest.read_bytes()) != DEV32_MANIFEST_SHA256:
        raise ValueError("Expected frozen dev32 512f manifest")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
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
        "manifest_sha256": DEV32_MANIFEST_SHA256,
        "methods": methods,
    }
    (args.out_dir / "run.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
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
    summary["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
