"""C66: full-spatial-coverage pooled-grid and coarse-to-fine 512-token probes on Video-MME dev32."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from research.visual_memory import (
    c31_benchmark as bm,
    c31_data as data31,
    c39_pilot as pilot,
    c44_design,
    c55,
    c56_design,
    c57,
    c64,
    c66_design as design,
)

PROBES = ("stc_probe", "pooled256", "pooled512_fg", "full_probe")


def _save_json(path: Path, payload) -> None:
    c55._save_json(path, payload)


def custom_token_relevance(text, runtime, custom_embeds, idx, total_vis: int, grid, seconds):
    """Cosine similarity to final prompt state using custom visual embeddings at indices idx."""
    import torch

    model, proc, sub, _ = runtime
    tid = int(model.config.video_token_id)
    ids = pilot.b.base._build_prompt_ids_from_video_meta(
        processor=proc,
        tokenizer=proc.tokenizer,
        video_tid=tid,
        prompt_text=text,
        total_vis=total_vis,
        device=custom_embeds.device,
    )
    raw = pilot.b.base._compute_video_rope_position_ids(
        sub["get_rope_index"],
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        video_grid_thw=grid,
        second_per_grid_ts=seconds,
        mm_token_type_ids=pilot.b.base._video_type_ids(ids, tid),
    ).cpu().numpy()
    vis = (ids[0] == tid).cpu().numpy()
    keep = ~vis
    keep[np.flatnonzero(vis)[idx]] = True
    coords = pilot.b.apply_teacher_positions(raw, vis, "T33")[:, :, keep].copy()
    packed = ids[:, torch.as_tensor(keep, device=ids.device)]
    emb = sub["embed_tokens"](packed).clone()
    emb[0, packed[0] == tid] = custom_embeds.to(emb.dtype)
    hidden = sub["language_model"](
        inputs_embeds=emb,
        attention_mask=torch.ones_like(packed),
        position_ids=torch.as_tensor(coords, device=ids.device, dtype=torch.long),
        use_cache=False,
    ).last_hidden_state[0].float()
    score = torch.nn.functional.cosine_similarity(hidden[packed[0] == tid], hidden[-1:], dim=-1)
    return score.cpu().numpy()


def pooled_relevance(text, runtime, custom_embeds, idx, total_vis: int, width: int, grid, seconds):
    """Average custom_token_relevance per temporal grid."""
    score = custom_token_relevance(text, runtime, custom_embeds, idx, total_vis, grid, seconds)
    groups = idx // width
    return np.bincount(groups, weights=score, minlength=256) / np.maximum(np.bincount(groups, minlength=256), 1)


def _grid_avg(score: np.ndarray, idx: np.ndarray, width: int, shortlist: list[int]) -> dict[int, float]:
    groups = idx // width
    totals = {}
    counts = {}
    for g, s in zip(groups.tolist(), score.tolist()):
        totals[g] = totals.get(g, 0.0) + s
        counts[g] = counts.get(g, 0) + 1
    return {t: totals[t] / counts[t] for t in shortlist}


def evaluate_video(vid: str, items: list[dict], runtime):
    """Evaluate all 9 C66 arms at B=512 on one 512-frame Video-MME dev32 video."""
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
    sim = (mean_unit @ mean_unit.T).cpu().numpy().astype(float)
    priority = (x_norm * mean_unit[:, None, :]).sum(-1).cpu().numpy().ravel()
    sim_s = now() - ts

    tfg = now()
    fg_priority, _ = c56_design.foreground_plan(x_norm.cpu().numpy())
    del x_norm, mean_unit
    feats_np = feats.float().cpu().numpy().reshape(256, width, -1)
    idx_256, mean_256, idx_512, dual_512 = design.build_pooled_tokens(feats_np, np.asarray(fg_priority))
    del feats_np
    mean_256_t = torch.as_tensor(mean_256, device=feats.device, dtype=feats.dtype)
    dual_512_t = torch.as_tensor(dual_512, device=feats.device, dtype=feats.dtype)
    fg_plan_s = now() - tfg

    tp = now()
    uniform_512 = bm.select(feats, grid, "uniform", design.BUDGET)
    stc_512 = bm.select(feats, grid, "stc_gaussian", design.BUDGET)
    core_256 = bm.select(feats, grid, "stc_gaussian", design.CORE_BUDGET)
    plan_s = now() - tp

    full_idx = np.arange(n, dtype=np.int64)
    blind_s = {}
    salience = {p: {} for p in PROBES}

    tb = now()
    salience["stc_probe"]["blind"] = pilot.relevance(
        design.BLIND_PROMPT, runtime, feats, grid, seconds, stc_512
    ).tolist()
    blind_s["stc_probe"] = now() - tb

    tb = now()
    salience["pooled256"]["blind"] = pooled_relevance(
        design.BLIND_PROMPT, runtime, mean_256_t, idx_256, n, width, grid, seconds
    ).tolist()
    blind_s["pooled256"] = now() - tb

    tb = now()
    salience["pooled512_fg"]["blind"] = pooled_relevance(
        design.BLIND_PROMPT, runtime, dual_512_t, idx_512, n, width, grid, seconds
    ).tolist()
    blind_s["pooled512_fg"] = now() - tb

    tb = now()
    salience["full_probe"]["blind"] = pilot.relevance(
        design.BLIND_PROMPT, runtime, feats, grid, seconds, full_idx
    ).tolist()
    blind_s["full_probe"] = now() - tb

    plan = dict(
        sim=sim.tolist(),
        priority=priority.tolist(),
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

        t = now()
        salience["stc_probe"][qid] = pilot.relevance(q_text, runtime, feats, grid, seconds, stc_512).tolist()
        qt["stc_probe"] = now() - t

        t = now()
        salience["pooled256"][qid] = pooled_relevance(
            q_text, runtime, mean_256_t, idx_256, n, width, grid, seconds
        ).tolist()
        qt["pooled256"] = now() - t

        t = now()
        salience["pooled512_fg"][qid] = pooled_relevance(
            q_text, runtime, dual_512_t, idx_512, n, width, grid, seconds
        ).tolist()
        qt["pooled512_fg"] = now() - t

        t = now()
        salience["full_probe"][qid] = pilot.relevance(q_text, runtime, feats, grid, seconds, full_idx).tolist()
        qt["full_probe"] = now() - t

        # Bounded-512 2-stage coarse-to-fine probe (32 grids from pooled256 -> 32 x 16 = 512 raw tokens)
        t = now()
        s_p256 = c44_design.deconfound_salience(
            salience["pooled256"][qid], salience["pooled256"]["blind"], alpha=design.ALPHA
        )
        shortlist = design.select_top_k_nms(s_p256, k=32, min_sep=2)
        stage2_idx = design.stage2_pack(shortlist, width, priority, per_grid=16)
        b_s2 = pilot.token_relevance(design.BLIND_PROMPT, runtime, feats, grid, seconds, stage2_idx)
        q_s2 = pilot.token_relevance(q_text, runtime, feats, grid, seconds, stage2_idx)
        b_map = _grid_avg(b_s2, stage2_idx, width, shortlist)
        q_map = _grid_avg(q_s2, stage2_idx, width, shortlist)
        c2f_scores = np.full(256, -np.inf, dtype=float)
        for g in shortlist:
            c2f_scores[g] = q_map[g] - design.ALPHA * b_map[g]
        c2f_keys = design.select_top_k_nms(
            c2f_scores, k=design.KEYFRAMES, min_sep=4, candidates=np.asarray(shortlist, dtype=int)
        )
        qt["c2f_stage2"] = now() - t
        query_s[qid] = qt

        masks, keys = design.masks_from_salience(plan, qid, c2f_keys)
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
    query_times = {k: [] for k in (*PROBES, "c2f_stage2")}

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
                for k in query_times:
                    if k in qd:
                        query_times[k].append(float(qd[k]))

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
        "stc_probe_512-stc_512": c64._pair_arm(
            "stc_probe_512", "stc_512", videos, by_video_arm, q_tie, margins_by_q, seed=seed
        ),
    }
    holm_inputs = {}
    for arm in (*design.PRACTICAL_ARMS, "full_probe_512"):
        for ref in ("stc_512", "uniform_512", "stc_probe_512"):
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
        raise ValueError("C66 requires the original Video-MME dev32 512f manifest")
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
        alpha=design.ALPHA,
        arms=list(design.ARMS),
        practical_arms=list(design.PRACTICAL_ARMS),
        model=model_path,
        commit=os.environ["C66_COMMIT"],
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
    print("C66 DONE", flush=True)
    for arm, stats in summary["accuracy"].items():
        print(
            f"  {arm:22s}: tie={stats['tie_fraction']:.4f} strict={stats['strict_accuracy']:.4f} argmax={stats['argmax_accuracy']:.4f}",
            flush=True,
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="C66 pooled-grid and coarse-to-fine 512-token probes")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args(argv)
    if args.audit:
        audit(args.out_dir)
        print("C66 audit verified")
    else:
        run(args.out_dir)


if __name__ == "__main__":
    main()
