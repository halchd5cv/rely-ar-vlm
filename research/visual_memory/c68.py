"""C68: unblurred sparse-foreground cross-attention log-ratio (alpha=1.0) on Video-MME dev32."""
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
    c56_design,
    c57,
    c64,
    c67,
    c68_design as design,
)

PROBES = ("fg512_attn", "stc512_attn", "fg1024_attn", "full_attn")


def _save_json(path: Path, payload) -> None:
    c55._save_json(path, payload)


def evaluate_video(vid: str, items: list[dict], runtime):
    """Evaluate all 11 C68 arms at B=512 on one 512-frame Video-MME dev32 video."""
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

    ts = now()
    x_norm = torch.nn.functional.normalize(feats.float(), dim=-1).reshape(256, width, -1)
    mean_unit = torch.nn.functional.normalize(x_norm.mean(1), dim=1)
    priority = (x_norm * mean_unit[:, None, :]).sum(-1).cpu().numpy().ravel()
    sim_s = now() - ts

    tfg = now()
    fg_priority, _ = c56_design.foreground_plan(x_norm.cpu().numpy())
    fg_priority_arr = np.asarray(fg_priority, dtype=np.float64)
    del x_norm, mean_unit
    fg512_idx = design.select_per_grid_topk(fg_priority_arr, width, 2)
    fg1024_idx = design.select_per_grid_topk(fg_priority_arr, width, 4)
    fg512_feats = feats.index_select(0, torch.as_tensor(fg512_idx, device=feats.device))
    fg1024_feats = feats.index_select(0, torch.as_tensor(fg1024_idx, device=feats.device))
    fg_plan_s = now() - tfg

    tp = now()
    uniform_512 = bm.select(feats, grid, "uniform", design.BUDGET)
    stc_512 = bm.select(feats, grid, "stc_gaussian", design.BUDGET)
    core_256 = bm.select(feats, grid, "stc_gaussian", design.CORE_BUDGET)
    stc512_idx = np.asarray(stc_512, dtype=np.int64)
    stc512_feats = feats.index_select(0, torch.as_tensor(stc512_idx, device=feats.device))
    full_idx = np.arange(n, dtype=np.int64)
    plan_s = now() - tp

    probe_inputs = {
        "fg512_attn": (fg512_feats, fg512_idx),
        "stc512_attn": (stc512_feats, stc512_idx),
        "fg1024_attn": (fg1024_feats, fg1024_idx),
        "full_attn": (feats, full_idx),
    }
    salience = {p: {} for p in PROBES}
    blind_s = {}
    for pname in PROBES:
        p_embeds, p_idx = probe_inputs[pname]
        tb = now()
        b_attn, _ = c67.probe_attn_and_cos(
            design.BLIND_PROMPT, runtime, p_embeds, p_idx, n, width, grid, seconds, layers_idx=design.ATTN_LAYERS
        )
        blind_s[pname] = now() - tb
        salience[pname]["blind"] = b_attn.tolist()

    plan = dict(
        priority=priority.tolist(),
        fg_priority=fg_priority_arr.tolist(),
        uniform_512=uniform_512.tolist(),
        stc_512=stc_512.tolist(),
        core_256=core_256.tolist(),
        salience=salience,
    )

    tid = int(model.config.video_token_id)
    rows = []
    mask_hashes = {}
    key_map = {}
    query_s = {}
    prefill_s = {}

    for item in items:
        qid = str(item["question_id"])
        q_text = item["question"]  # Question text ONLY — never options.
        qt = {}
        for pname in PROBES:
            p_embeds, p_idx = probe_inputs[pname]
            t = now()
            q_attn, _ = c67.probe_attn_and_cos(
                q_text, runtime, p_embeds, p_idx, n, width, grid, seconds, layers_idx=design.ATTN_LAYERS
            )
            qt[pname] = now() - t
            salience[pname][qid] = q_attn.tolist()
        query_s[qid] = qt

        masks, keys = design.masks_from_salience(plan, qid)
        key_map[qid] = keys
        mask_hashes[qid] = {arm: c55.mask_fingerprint(idx) for arm, idx in masks.items()}

        prompts = {}
        for perm in bm.base.build_cyclic_option_permutations(item["options"], item["answer"]):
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
            prompts[int(perm["shift"])] = (ids, vis, pos)

        unique_masks = {}
        for arm, idx in masks.items():
            h = mask_hashes[qid][arm]
            if h not in unique_masks:
                unique_masks[h] = idx

        cached = {}
        tpf = now()
        for h, idx in unique_masks.items():
            bank = feats if len(idx) == n else feats.index_select(0, torch.as_tensor(idx, device=feats.device))
            per_shift = {}
            for shift, (ids, vis, pos) in prompts.items():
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
                gt = (bm.LETTERS.index(item["answer"]) + shift) % 4
                tie_fraction, strict_correct, argmax_correct = design.credit(vals, gt)
                margin = float(arr[gt] - np.delete(arr, gt).max())
                per_shift[shift] = dict(
                    logits=vals,
                    margin=margin,
                    pred=bm.LETTERS[(int(arr.argmax()) - shift) % 4],
                    tie_fraction=tie_fraction,
                    strict_correct=strict_correct,
                    argmax_correct=argmax_correct,
                    lm_ms=lm_ms,
                    position_hash=c55.digest(packed_pos.tobytes()),
                )
            cached[h] = per_shift
            del bank
        prefill_s[qid] = now() - tpf

        for arm in design.ARMS:
            h = mask_hashes[qid][arm]
            for shift in range(4):
                entry = cached[h][shift]
                rows.append(
                    dict(
                        video_id=vid,
                        question_id=qid,
                        shift=shift,
                        arm=arm,
                        answer=item["answer"],
                        tokens=len(masks[arm]),
                        mask_hash=h,
                        **entry,
                    )
                )

    return dict(
        video=vid,
        grid=grid.tolist(),
        n=n,
        encode_s=encode_s,
        sim_s=sim_s,
        fg_plan_s=fg_plan_s,
        plan_s=plan_s,
        blind_s=blind_s,
        query_s=query_s,
        prefill_s=prefill_s,
        mask_hashes=mask_hashes,
        keys=key_map,
        rows=rows,
    )


def summarize(cases: list[dict], seed: int = design.SEED) -> dict:
    """Aggregate tie_fraction/strict/argmax accuracies, Holm-adjusted comparisons, and timings."""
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

    enc_times, sim_times, fg_times, plan_times = [], [], [], []
    blind_times = {p: [] for p in PROBES}
    query_times = {p: [] for p in PROBES}

    for case in cases:
        vid = case["video"]
        for key, bucket in (
            ("encode_s", enc_times),
            ("sim_s", sim_times),
            ("fg_plan_s", fg_times),
            ("plan_s", plan_times),
        ):
            if key in case:
                bucket.append(float(case[key]))
        if "blind_s" in case:
            for p in PROBES:
                if p in case["blind_s"]:
                    blind_times[p].append(float(case["blind_s"][p]))
        if "query_s" in case:
            for qd in case["query_s"].values():
                for p in PROBES:
                    if p in qd:
                        query_times[p].append(float(qd[p]))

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
        "uniform_512-full": c64._pair_arm("uniform_512", "full", videos, by_video_arm, q_tie, margins_by_q, seed=seed),
        "attn_fg512_tde10_fg_512-attn_fg512_tde10_512": c64._pair_arm(
            "attn_fg512_tde10_fg_512", "attn_fg512_tde10_512", videos, by_video_arm, q_tie, margins_by_q, seed=seed
        ),
        "attn_fg512_tde10_fg_512-attn_fg512_tde65_fg_512": c64._pair_arm(
            "attn_fg512_tde10_fg_512", "attn_fg512_tde65_fg_512", videos, by_video_arm, q_tie, margins_by_q, seed=seed
        ),
        "attn_full_tde10_fg_512-attn_full_tde10_512": c64._pair_arm(
            "attn_full_tde10_fg_512", "attn_full_tde10_512", videos, by_video_arm, q_tie, margins_by_q, seed=seed
        ),
    }
    holm_inputs = {}
    for arm in (*design.PRACTICAL_ARMS, "attn_full_tde65_512", "attn_full_tde10_512", "attn_full_tde10_fg_512"):
        for ref in ("stc_512", "uniform_512", "attn_full_tde65_512"):
            if arm == ref:
                continue
            key = f"{arm}-{ref}"
            comparisons[key] = c64._pair_arm(arm, ref, videos, by_video_arm, q_tie, margins_by_q, seed=seed)
            if arm in design.PRACTICAL_ARMS and ref == "stc_512":
                holm_inputs[key] = comparisons[key]["p_sign_flip"]

    for key, hp in c57._holm_adjust(holm_inputs).items():
        comparisons[key]["holm_p"] = hp

    timing = dict(
        mean_encode_s=float(np.mean(enc_times)) if enc_times else None,
        mean_sim_s=float(np.mean(sim_times)) if sim_times else None,
        mean_fg_plan_s=float(np.mean(fg_times)) if fg_times else None,
        mean_plan_s=float(np.mean(plan_times)) if plan_times else None,
        mean_blind_s={k: (float(np.mean(v)) if v else None) for k, v in blind_times.items()},
        mean_query_s={k: (float(np.mean(v)) if v else None) for k, v in query_times.items()},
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
        raise ValueError("C68 requires the original Video-MME dev32 512f manifest")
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
        alpha_65=design.ALPHA_65,
        alpha_10=design.ALPHA_10,
        log_eps=design.LOG_EPS,
        attn_layers=list(design.ATTN_LAYERS),
        arms=list(design.ARMS),
        practical_arms=list(design.PRACTICAL_ARMS),
        model=model_path,
        commit=os.environ["C68_COMMIT"],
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
    print("C68 DONE", flush=True)
    for arm, stats in summary["accuracy"].items():
        print(
            f"  {arm:26s}: tie={stats['tie_fraction']:.4f} strict={stats['strict_accuracy']:.4f} argmax={stats['argmax_accuracy']:.4f}",
            flush=True,
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="C68 unblurred sparse-foreground cross-attention log-ratio probes")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args(argv)
    if args.audit:
        audit(args.out_dir)
        print("C68 audit verified")
    else:
        run(args.out_dir)


if __name__ == "__main__":
    main()
