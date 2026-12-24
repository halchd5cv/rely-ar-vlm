"""C70: single-pass in-flight causal-log-lift visual pruning on Video-MME dev32."""
import argparse
import inspect
import json
import os
import time
from pathlib import Path

import numpy as np

from research.visual_memory import (
    c31_benchmark as bm,
    c31_data as data31,
    c55,
    c56_design,
    c57,
    c64,
    c67,
    c70_design as design,
    eval_videomemcomp as vmc,
)


def _save_json(path: Path, payload) -> None:
    c55._save_json(path, payload)


def _call_decoder_layer(layer, hidden_states, position_embeddings, position_ids):
    """Call a Qwen2.5-VL decoder layer passing only supported kwargs (TF 4.x/5.x safe)."""
    try:
        target_fn = layer.forward if hasattr(layer, "forward") else layer
        params = inspect.signature(target_fn).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_var_kw = True

    cand = {
        "attention_mask": None,
        "position_ids": position_ids,
        "position_embeddings": position_embeddings,
        "use_cache": False,
    }
    kwargs = cand if has_var_kw else {k: v for k, v in cand.items() if k in params}
    out = layer(hidden_states, **kwargs)
    h = out[0] if isinstance(out, (tuple, list)) else out
    if getattr(h, "ndim", 3) == 2:
        h = h.unsqueeze(0)
    return h


def _slice_pos_emb(pos_emb, keep_mask):
    """Slice (cos, sin) along the sequence dimension for both 3D (TF 5.x) and 4D (TF 4.x) tensors."""
    if pos_emb is None:
        return None
    cos, sin = pos_emb
    return (cos[..., keep_mask, :], sin[..., keep_mask, :])


def _run_blind_prefix(runtime, feats, n: int, grid, seconds, layers: tuple[int, ...] = design.PRUNE_LAYERS):
    """Run layers 0..max(layers) once per video on BLIND_PROMPT to collect baseline attention maps."""
    import torch

    model, proc, sub, _ = runtime
    tid = int(model.config.video_token_id)
    ids = bm.base._build_prompt_ids_from_video_meta(
        processor=proc,
        tokenizer=proc.tokenizer,
        video_tid=tid,
        prompt_text=design.BLIND_PROMPT,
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
    coords = bm.apply_teacher_positions(raw, vis, "T33")
    vis_mask_t = ids[0] == tid
    h = sub["embed_tokens"](ids).clone()
    h[0, vis_mask_t] = feats.to(h.dtype)
    coords_t = torch.as_tensor(coords, device=ids.device, dtype=torch.long)

    lm = sub["language_model"]
    lm_cfg = getattr(lm, "config", None)
    mrope_section = vmc._resolve_mrope_section(lm_cfg)
    rotary_emb = getattr(lm, "rotary_emb", None)
    pos_emb = rotary_emb(h, coords_t) if rotary_emb is not None else None

    target_set = set(layers)
    max_l = max(layers)
    blind_attn = {}
    for l_idx in range(max_l + 1):
        layer = lm.layers[l_idx]
        if l_idx in target_set:
            hs_norm = layer.input_layernorm(h) if hasattr(layer, "input_layernorm") else h
            blind_attn[l_idx] = c67.extract_last_token_vis_attn(
                layer.self_attn, hs_norm, pos_emb, vis_mask_t, mrope_section, cfg=lm_cfg
            )
        if l_idx < max_l:
            h = _call_decoder_layer(layer, h, pos_emb, coords_t)
    return blind_attn


def _run_inflight_prompt(
    runtime,
    feats,
    ids,
    vis_np: np.ndarray,
    pos_np: np.ndarray,
    blind_attn_by_layer: dict[int, np.ndarray],
    core_256: np.ndarray,
    fg_priority: np.ndarray,
    width: int,
    answer: str,
    shift: int,
    layers: tuple[int, ...] = design.PRUNE_LAYERS,
) -> tuple[dict[str, dict], dict[int, list[int]]]:
    """Run one shared prefix pass 0..max(layers) and branch 3 pruned suffixes at each depth."""
    import torch

    model, _, sub, option_ids = runtime
    tid = int(model.config.video_token_id)
    vis_positions = np.flatnonzero(vis_np)
    vis_mask_t = ids[0] == tid
    h = sub["embed_tokens"](ids).clone()
    h[0, vis_mask_t] = feats.to(h.dtype)
    coords_t = torch.as_tensor(pos_np, device=ids.device, dtype=torch.long)

    lm = sub["language_model"]
    lm_cfg = getattr(lm, "config", None)
    mrope_section = vmc._resolve_mrope_section(lm_cfg)
    rotary_emb = getattr(lm, "rotary_emb", None)
    pos_emb = rotary_emb(h, coords_t) if rotary_emb is not None else None
    norm_fn = getattr(lm, "norm", None)
    lm_head = sub["lm_head"]
    opt_order = list(bm.LETTERS)
    opt_ids_t = torch.as_tensor([option_ids[k] for k in opt_order], device=ids.device, dtype=torch.long)
    gt = (bm.LETTERS.index(answer) + shift) % 4

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    target_set = set(layers)
    max_l = max(layers)
    total_layers = len(lm.layers)
    results = {}
    keys_at_layer = {}
    t_prefix_start = now()

    for l_idx in range(max_l + 1):
        layer = lm.layers[l_idx]
        q_tok_attn = None
        if l_idx in target_set:
            hs_norm = layer.input_layernorm(h) if hasattr(layer, "input_layernorm") else h
            q_tok_attn = c67.extract_last_token_vis_attn(
                layer.self_attn, hs_norm, pos_emb, vis_mask_t, mrope_section, cfg=lm_cfg
            )
        h = _call_decoder_layer(layer, h, pos_emb, coords_t)

        if l_idx in target_set:
            prefix_ms = (now() - t_prefix_start) * 1000.0
            idx_map, klist = design.select_inflight_indices(
                q_tok_attn, blind_attn_by_layer[l_idx], core_256, fg_priority, width, budget=design.BUDGET
            )
            keys_at_layer[l_idx] = klist

            for variant, vis_idx in idx_map.items():
                arm = f"{variant}_L{l_idx}"
                keep_np = ~vis_np
                keep_np[vis_positions[vis_idx]] = True
                keep_t = torch.as_tensor(keep_np, device=ids.device, dtype=torch.bool)

                ts = now()
                h_sub = h[:, keep_t, :]
                pos_sub = _slice_pos_emb(pos_emb, keep_t)
                coords_sub = coords_t[:, :, keep_t]
                for s_idx in range(l_idx + 1, total_layers):
                    h_sub = _call_decoder_layer(lm.layers[s_idx], h_sub, pos_sub, coords_sub)
                if norm_fn is not None:
                    h_sub = norm_fn(h_sub)
                last_logits = lm_head(h_sub[:, -1, :]).float()[0]
                vals = [float(x) for x in last_logits.index_select(0, opt_ids_t).detach().cpu().tolist()]
                suffix_ms = (now() - ts) * 1000.0

                arr = np.asarray(vals, dtype=float)
                tie_fraction, strict_correct, argmax_correct = design.credit(vals, gt)
                margin = float(arr[gt] - np.delete(arr, gt).max())
                results[arm] = dict(
                    tokens=len(vis_idx),
                    mask_hash=c55.mask_fingerprint(vis_idx),
                    logits=vals,
                    margin=margin,
                    pred=bm.LETTERS[(int(arr.argmax()) - shift) % 4],
                    tie_fraction=tie_fraction,
                    strict_correct=strict_correct,
                    argmax_correct=argmax_correct,
                    lm_ms=float(prefix_ms + suffix_ms),
                    position_hash=c55.digest(pos_np[:, :, keep_np].tobytes()),
                )

    return results, keys_at_layer


def evaluate_video(vid: str, items: list[dict], runtime):
    """Evaluate all 11 C70 arms at B=512 on one 512-frame Video-MME dev32 video."""
    import torch

    model, proc, sub, option_ids = runtime

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    t0 = now()
    feats, grid, seconds = bm.encode_video(
        [{"frame_paths": items[0]["frame_paths"]}], model, proc, sub, vision_prompt="Describe this video."
    )
    encode_s = now() - t0
    n = len(feats)
    width = n // 256
    if int(grid[0, 0]) != 256 or n % 256 or width < 50:
        raise ValueError(f"Unexpected 512-frame layout: {vid} {grid} {n}")

    tfg = now()
    x_norm = torch.nn.functional.normalize(feats.float(), dim=-1).reshape(256, width, -1)
    fg_priority, _ = c56_design.foreground_plan(x_norm.cpu().numpy())
    fg_priority_arr = np.asarray(fg_priority, dtype=np.float64)
    del x_norm
    fg_plan_s = now() - tfg

    tp = now()
    stc_512 = bm.select(feats, grid, "stc_gaussian", design.BUDGET)
    core_256 = bm.select(feats, grid, "stc_gaussian", design.CORE_BUDGET)
    plan_s = now() - tp

    tb = now()
    blind_attn_by_layer = _run_blind_prefix(runtime, feats, n, grid, seconds, layers=design.PRUNE_LAYERS)
    blind_s = now() - tb

    tid = int(model.config.video_token_id)
    rows = []
    key_map = {}
    stc_bank = feats.index_select(0, torch.as_tensor(np.asarray(stc_512, dtype=np.int64), device=feats.device))
    stc_hash = c55.mask_fingerprint(np.asarray(stc_512, dtype=np.int64))
    full_hash = c55.mask_fingerprint(np.arange(n, dtype=np.int64))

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
            gt = (bm.LETTERS.index(item["answer"]) + shift) % 4

            # Exact parity anchors: full & stc_512 via standard prefill helper
            for arm, idx, bank, mh in (
                ("full", np.arange(n, dtype=np.int64), feats, full_hash),
                ("stc_512", np.asarray(stc_512, dtype=np.int64), stc_bank, stc_hash),
            ):
                keep = ~vis
                keep[np.flatnonzero(vis)[idx]] = True
                packed = ids[:, torch.as_tensor(keep, device=ids.device)]
                packed_pos = pos[:, :, keep].copy()
                logits, lm_ms = bm.base._run_lm_prefill_with_vis_embeds(
                    submods=sub,
                    input_ids=packed,
                    video_tid=tid,
                    vis_embeds=bank,
                    keep_mask=torch.ones_like(packed[0], dtype=torch.bool),
                    position_ids=torch.as_tensor(packed_pos, device=ids.device),
                    compact_pos=False,
                    option_token_ids=option_ids,
                )
                vals = [float(logits[k]) for k in bm.LETTERS]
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
                        tokens=len(idx),
                        mask_hash=mh,
                        logits=vals,
                        margin=margin,
                        pred=bm.LETTERS[(int(arr.argmax()) - shift) % 4],
                        tie_fraction=tf,
                        strict_correct=sc,
                        argmax_correct=ac,
                        lm_ms=lm_ms,
                        position_hash=c55.digest(packed_pos.tobytes()),
                    )
                )

            # Single-pass in-flight pruning across L in {2, 7, 14}
            inflight_res, keys_at_layer = _run_inflight_prompt(
                runtime,
                feats,
                ids,
                vis,
                pos,
                blind_attn_by_layer,
                core_256,
                fg_priority_arr,
                width,
                item["answer"],
                shift,
                layers=design.PRUNE_LAYERS,
            )
            if shift == 0:
                key_map[qid] = {f"L{l}": ks for l, ks in keys_at_layer.items()}
            for arm, entry in inflight_res.items():
                rows.append(
                    dict(
                        video_id=vid,
                        question_id=qid,
                        shift=shift,
                        arm=arm,
                        answer=item["answer"],
                        **entry,
                    )
                )

    del stc_bank
    return dict(
        video=vid,
        grid=grid.tolist(),
        n=n,
        encode_s=encode_s,
        fg_plan_s=fg_plan_s,
        plan_s=plan_s,
        blind_s=blind_s,
        keys=key_map,
        rows=rows,
    )


def summarize(cases: list[dict], seed: int = design.SEED) -> dict:
    """Aggregate accuracies, Holm-adjusted FastV/STC comparisons, and latencies."""
    by_video_arm = {}
    tie_vals = {arm: [] for arm in design.ARMS}
    strict_vals = {arm: [] for arm in design.ARMS}
    argmax_vals = {arm: [] for arm in design.ARMS}
    shift0_tie = {arm: [] for arm in design.ARMS}
    margins = {arm: [] for arm in design.ARMS}
    lm_ms_list = {arm: [] for arm in design.ARMS}
    token_counts = {arm: [] for arm in design.ARMS}
    q_tie = {arm: {} for arm in design.ARMS}
    q_strict = {arm: {} for arm in design.ARMS}
    margins_by_q = {arm: {} for arm in design.ARMS}

    enc_times, fg_times, plan_times, blind_times = [], [], [], []
    for case in cases:
        vid = case["video"]
        for key, bucket in (
            ("encode_s", enc_times),
            ("fg_plan_s", fg_times),
            ("plan_s", plan_times),
            ("blind_s", blind_times),
        ):
            if key in case:
                bucket.append(float(case[key]))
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
            lm_ms_list[arm].append(float(r["lm_ms"]))
            token_counts[arm].append(int(r["tokens"]))
            by_video_arm.setdefault((vid, arm), []).append(tf)
            qk = (vid, r["question_id"])
            q_tie[arm].setdefault(qk, []).append(tf)
            q_strict[arm].setdefault(qk, []).append(sc)
            margins_by_q[arm].setdefault(qk, []).append(float(r["margin"]))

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
            mean_lm_ms=float(np.mean(lm_ms_list[arm])) if lm_ms_list[arm] else None,
            mean_tokens=float(np.mean(token_counts[arm])) if token_counts[arm] else None,
        )

    comparisons = {
        "stc_512-full": c64._pair_arm("stc_512", "full", videos, by_video_arm, q_tie, margins_by_q, seed=seed),
    }
    holm_fastv = {}
    holm_stc = {}
    for layer in design.PRUNE_LAYERS:
        fv = f"fastv_raw_L{layer}"
        comparisons[f"{fv}-stc_512"] = c64._pair_arm(fv, "stc_512", videos, by_video_arm, q_tie, margins_by_q, seed=seed)
        comparisons[f"{fv}-full"] = c64._pair_arm(fv, "full", videos, by_video_arm, q_tie, margins_by_q, seed=seed)
        for variant in ("causal_tok", "causal_fg"):
            arm = f"{variant}_L{layer}"
            kf = f"{arm}-{fv}"
            ks = f"{arm}-stc_512"
            comparisons[kf] = c64._pair_arm(arm, fv, videos, by_video_arm, q_tie, margins_by_q, seed=seed)
            comparisons[ks] = c64._pair_arm(arm, "stc_512", videos, by_video_arm, q_tie, margins_by_q, seed=seed)
            comparisons[f"{arm}-full"] = c64._pair_arm(arm, "full", videos, by_video_arm, q_tie, margins_by_q, seed=seed)
            holm_fastv[kf] = comparisons[kf]["p_sign_flip"]
            holm_stc[ks] = comparisons[ks]["p_sign_flip"]
        comparisons[f"causal_fg_L{layer}-causal_tok_L{layer}"] = c64._pair_arm(
            f"causal_fg_L{layer}", f"causal_tok_L{layer}", videos, by_video_arm, q_tie, margins_by_q, seed=seed
        )

    for key, hp in c57._holm_adjust(holm_fastv).items():
        comparisons[key]["holm_p_vs_fastv"] = hp
    for key, hp in c57._holm_adjust(holm_stc).items():
        comparisons[key]["holm_p_vs_stc"] = hp

    timing = dict(
        mean_encode_s=float(np.mean(enc_times)) if enc_times else None,
        mean_fg_plan_s=float(np.mean(fg_times)) if fg_times else None,
        mean_plan_s=float(np.mean(plan_times)) if plan_times else None,
        mean_blind_s=float(np.mean(blind_times)) if blind_times else None,
    )
    return dict(
        n_videos=len(videos),
        budget=design.BUDGET,
        primary_metric="tie_fraction",
        accuracy=accuracy,
        comparisons=comparisons,
        timing=timing,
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
            if r["arm"] != "full" and int(r["tokens"]) != design.BUDGET:
                raise ValueError(f"Budget mismatch in {vid} {r['arm']}: {r['tokens']}")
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
        raise ValueError("C70 requires the original Video-MME dev32 512f manifest")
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
        core_budget=design.CORE_BUDGET,
        keyframes=design.KEYFRAMES,
        per_keyframe=design.PER_KEYFRAME,
        log_eps=design.LOG_EPS,
        prune_layers=list(design.PRUNE_LAYERS),
        arms=list(design.ARMS),
        causal_arms=list(design.CAUSAL_ARMS),
        model=model_path,
        commit=os.environ["C70_COMMIT"],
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
    print("C70 DONE", flush=True)
    for arm, stats in summary["accuracy"].items():
        print(
            f"  {arm:20s}: tie={stats['tie_fraction']:.4f} strict={stats['strict_accuracy']:.4f} lm={stats['mean_lm_ms']:.1f}ms",
            flush=True,
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="C70 single-pass in-flight causal-log-lift pruning")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args(argv)
    if args.audit:
        audit(args.out_dir)
        print("C70 audit verified")
    else:
        run(args.out_dir)


if __name__ == "__main__":
    main()
