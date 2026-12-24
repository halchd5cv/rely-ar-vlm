"""C71: fine-grained visual-readout phase-transition scan (L=8..14) on Video-MME dev32."""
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
    c57,
    c64,
    c67,
    c70,
    c71_design as design,
    eval_videomemcomp as vmc,
)


def _save_json(path: Path, payload) -> None:
    c55._save_json(path, payload)


def _run_scan_prompt(
    runtime,
    feats,
    ids,
    vis_np: np.ndarray,
    pos_np: np.ndarray,
    vid: str,
    qid: str,
    answer: str,
    shift: int,
    layers: tuple[int, ...] = design.SCAN_LAYERS,
) -> dict[str, dict]:
    """Run one shared prefix pass 0..max(layers) and branch 3 suffixes per layer.

    Accumulates ONLY prefix decoder layer wall-clock time into prefix_ms so each layer's
    reported lm_ms = prefix_ms + suffix_ms is uncontaminated by earlier suffix branches.
    """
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
    opt_ids_t = torch.as_tensor([option_ids[k] for k in bm.LETTERS], device=ids.device, dtype=torch.long)
    gt = (bm.LETTERS.index(answer) + shift) % 4

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    target_set = set(layers)
    max_l = max(layers)
    total_layers = len(lm.layers)
    results = {}
    prefix_ms = 0.0

    for l_idx in range(max_l + 1):
        layer = lm.layers[l_idx]
        t_layer = now()
        q_tok_attn = None
        if l_idx in target_set:
            hs_norm = layer.input_layernorm(h) if hasattr(layer, "input_layernorm") else h
            q_tok_attn = c67.extract_last_token_vis_attn(
                layer.self_attn, hs_norm, pos_emb, vis_mask_t, mrope_section, cfg=lm_cfg
            )
        h = c70._call_decoder_layer(layer, h, pos_emb, coords_t)
        prefix_ms += (now() - t_layer) * 1000.0

        if l_idx in target_set:
            idx_map = design.select_layer_indices(
                q_tok_attn, key=f"{vid}:{qid}:{shift}:L{l_idx}", budget=design.BUDGET, seed=design.SEED
            )
            for variant in design.VARIANTS:
                vis_idx = idx_map[variant]
                arm = f"{variant}_L{l_idx}"
                keep_np = ~vis_np
                if len(vis_idx) > 0:
                    keep_np[vis_positions[vis_idx]] = True
                keep_t = torch.as_tensor(keep_np, device=ids.device, dtype=torch.bool)

                ts = now()
                h_sub = h[:, keep_t, :]
                pos_sub = c70._slice_pos_emb(pos_emb, keep_t)
                coords_sub = coords_t[:, :, keep_t]
                for s_idx in range(l_idx + 1, total_layers):
                    h_sub = c70._call_decoder_layer(lm.layers[s_idx], h_sub, pos_sub, coords_sub)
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
                    mask_hash=c55.mask_fingerprint(vis_idx) if len(vis_idx) > 0 else "EMPTY",
                    logits=vals,
                    margin=margin,
                    pred=bm.LETTERS[(int(arr.argmax()) - shift) % 4],
                    tie_fraction=tie_fraction,
                    strict_correct=strict_correct,
                    argmax_correct=argmax_correct,
                    prefix_ms=float(prefix_ms),
                    suffix_ms=float(suffix_ms),
                    lm_ms=float(prefix_ms + suffix_ms),
                    position_hash=c55.digest(pos_np[:, :, keep_np].tobytes()),
                )

    return results


def evaluate_video(vid: str, items: list[dict], runtime):
    """Evaluate all 22 C71 arms on one 512-frame Video-MME dev32 video."""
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

    tid = int(model.config.video_token_id)
    rows = []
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

            # Exact parity anchor: full via standard prefill helper
            logits, lm_ms = bm.base._run_lm_prefill_with_vis_embeds(
                submods=sub,
                input_ids=ids,
                video_tid=tid,
                vis_embeds=feats,
                keep_mask=torch.ones_like(ids[0], dtype=torch.bool),
                position_ids=torch.as_tensor(pos, device=ids.device),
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
                    arm="full",
                    answer=item["answer"],
                    tokens=n,
                    mask_hash=full_hash,
                    logits=vals,
                    margin=margin,
                    pred=bm.LETTERS[(int(arr.argmax()) - shift) % 4],
                    tie_fraction=tf,
                    strict_correct=sc,
                    argmax_correct=ac,
                    prefix_ms=float(lm_ms),
                    suffix_ms=0.0,
                    lm_ms=float(lm_ms),
                    position_hash=c55.digest(pos.tobytes()),
                )
            )

            scan_res = _run_scan_prompt(
                runtime, feats, ids, vis, pos, vid, qid, item["answer"], shift, layers=design.SCAN_LAYERS
            )
            for arm, entry in scan_res.items():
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

    return dict(video=vid, grid=grid.tolist(), n=n, encode_s=encode_s, rows=rows)


def summarize(cases: list[dict], seed: int = design.SEED) -> dict:
    """Aggregate per-layer accuracies, clean single-pass timings, and Holm-adjusted comparisons."""
    by_video_arm = {}
    tie_vals = {arm: [] for arm in design.ARMS}
    strict_vals = {arm: [] for arm in design.ARMS}
    argmax_vals = {arm: [] for arm in design.ARMS}
    shift0_tie = {arm: [] for arm in design.ARMS}
    margins = {arm: [] for arm in design.ARMS}
    prefix_ms_list = {arm: [] for arm in design.ARMS}
    suffix_ms_list = {arm: [] for arm in design.ARMS}
    lm_ms_list = {arm: [] for arm in design.ARMS}
    token_counts = {arm: [] for arm in design.ARMS}
    q_tie = {arm: {} for arm in design.ARMS}
    q_strict = {arm: {} for arm in design.ARMS}
    margins_by_q = {arm: {} for arm in design.ARMS}

    enc_times = []
    for case in cases:
        vid = case["video"]
        if "encode_s" in case:
            enc_times.append(float(case["encode_s"]))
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
            prefix_ms_list[arm].append(float(r.get("prefix_ms", r["lm_ms"])))
            suffix_ms_list[arm].append(float(r.get("suffix_ms", 0.0)))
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
            mean_prefix_ms=float(np.mean(prefix_ms_list[arm])) if prefix_ms_list[arm] else None,
            mean_suffix_ms=float(np.mean(suffix_ms_list[arm])) if suffix_ms_list[arm] else None,
            mean_lm_ms=float(np.mean(lm_ms_list[arm])) if lm_ms_list[arm] else None,
            mean_tokens=float(np.mean(token_counts[arm])) if token_counts[arm] else None,
        )

    comparisons = {}
    holm_vs_drop = {}
    holm_vs_rand = {}
    for layer in design.SCAN_LAYERS:
        da = f"drop_all_L{layer}"
        rd = f"random512_L{layer}"
        fv = f"fastv512_L{layer}"
        for arm in (da, rd, fv):
            comparisons[f"{arm}-full"] = c64._pair_arm(arm, "full", videos, by_video_arm, q_tie, margins_by_q, seed=seed)
        k_fd = f"{fv}-{da}"
        k_fr = f"{fv}-{rd}"
        comparisons[k_fd] = c64._pair_arm(fv, da, videos, by_video_arm, q_tie, margins_by_q, seed=seed)
        comparisons[k_fr] = c64._pair_arm(fv, rd, videos, by_video_arm, q_tie, margins_by_q, seed=seed)
        comparisons[f"{rd}-{da}"] = c64._pair_arm(rd, da, videos, by_video_arm, q_tie, margins_by_q, seed=seed)
        holm_vs_drop[k_fd] = comparisons[k_fd]["p_sign_flip"]
        holm_vs_rand[k_fr] = comparisons[k_fr]["p_sign_flip"]

    for key, hp in c57._holm_adjust(holm_vs_drop).items():
        comparisons[key]["holm_p_vs_drop"] = hp
    for key, hp in c57._holm_adjust(holm_vs_rand).items():
        comparisons[key]["holm_p_vs_rand"] = hp

    return dict(
        n_videos=len(videos),
        budget=design.BUDGET,
        primary_metric="tie_fraction",
        accuracy=accuracy,
        comparisons=comparisons,
        timing=dict(mean_encode_s=float(np.mean(enc_times)) if enc_times else None),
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
            if r["arm"].startswith("drop_all_") and int(r["tokens"]) != 0:
                raise ValueError(f"Expected 0 tokens for {r['arm']}, got {r['tokens']}")
            if (r["arm"].startswith("random512_") or r["arm"].startswith("fastv512_")) and int(r["tokens"]) != design.BUDGET:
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
        raise ValueError("C71 requires the original Video-MME dev32 512f manifest")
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
        scan_layers=list(design.SCAN_LAYERS),
        arms=list(design.ARMS),
        model=model_path,
        commit=os.environ["C71_COMMIT"],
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
    print("C71 DONE", flush=True)
    for arm, stats in summary["accuracy"].items():
        print(
            f"  {arm:18s}: tie={stats['tie_fraction']:.4f} strict={stats['strict_accuracy']:.4f} lm={stats['mean_lm_ms']:.1f}ms",
            flush=True,
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="C71 fine-grained visual-readout phase-transition scan")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args(argv)
    if args.audit:
        audit(args.out_dir)
        print("C71 audit verified")
    else:
        run(args.out_dir)


if __name__ == "__main__":
    main()
