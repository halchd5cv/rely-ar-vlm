"""C65: 512-token core vs keyframe-granularity allocation sweep on Video-MME dev32."""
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
    c55,
    c57,
    c64,
    c65_design as design,
)


def _save_json(path: Path, payload) -> None:
    c55._save_json(path, payload)


def evaluate_video(vid: str, items: list[dict], runtime):
    """Evaluate all 11 C65 arms at B=512 on one 512-frame Video-MME dev32 video."""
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
    x = torch.nn.functional.normalize(feats.float(), dim=-1).reshape(256, width, -1)
    mean = torch.nn.functional.normalize(x.mean(1), dim=1)
    sim = (mean @ mean.T).cpu().numpy().astype(float)
    priority = (x * mean[:, None, :]).sum(-1).cpu().numpy().ravel()
    del x, mean
    sim_s = now() - ts

    tp = now()
    uniform_512 = bm.select(feats, grid, "uniform", design.BUDGET)
    stc_512 = bm.select(feats, grid, "stc_gaussian", design.BUDGET)
    core_256 = bm.select(feats, grid, "stc_gaussian", 256)
    core_384 = bm.select(feats, grid, "stc_gaussian", 384)
    plan_s = now() - tp

    tb = now()
    blind_512 = pilot.relevance(design.BLIND_PROMPT, runtime, feats, grid, seconds, stc_512)
    blind_s = now() - tb

    plan = dict(
        sim=sim.tolist(),
        priority=priority.tolist(),
        uniform_512=uniform_512.tolist(),
        stc_512=stc_512.tolist(),
        cores={"0": [], "256": core_256.tolist(), "384": core_384.tolist()},
        salience={"blind": blind_512.tolist()},
    )

    tid = int(model.config.video_token_id)
    rows = []
    mask_hashes = {}
    key_map = {}
    query_s = {}
    prefill_s = {}

    for item in items:
        qid = str(item["question_id"])
        tq = now()
        # Question text ONLY — never options, preventing option leakage into token selection.
        s_q = pilot.relevance(item["question"], runtime, feats, grid, seconds, stc_512)
        query_s[qid] = now() - tq
        plan["salience"][qid] = s_q.tolist()

        masks, keys = design.masks(plan, qid)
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

    enc_times, sim_times, plan_times, blind_times, query_times = [], [], [], [], []
    for case in cases:
        vid = case["video"]
        for key, bucket in (
            ("encode_s", enc_times),
            ("sim_s", sim_times),
            ("plan_s", plan_times),
            ("blind_s", blind_times),
        ):
            if key in case:
                bucket.append(float(case[key]))
        if "query_s" in case:
            query_times.extend(float(v) for v in case["query_s"].values())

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
    }
    holm_inputs = {}
    for arm in design.TDE_ARMS:
        k_stc = f"{arm}-stc_512"
        comparisons[k_stc] = c64._pair_arm(arm, "stc_512", videos, by_video_arm, q_tie, margins_by_q, seed=seed)
        holm_inputs[k_stc] = comparisons[k_stc]["p_sign_flip"]
        comparisons[f"{arm}-uniform_512"] = c64._pair_arm(
            arm, "uniform_512", videos, by_video_arm, q_tie, margins_by_q, seed=seed
        )
        if arm != "tde65_c256_k8_p32":
            comparisons[f"{arm}-tde65_c256_k8_p32"] = c64._pair_arm(
                arm, "tde65_c256_k8_p32", videos, by_video_arm, q_tie, margins_by_q, seed=seed
            )

    for key, hp in c57._holm_adjust(holm_inputs).items():
        comparisons[key]["holm_p"] = hp

    timing = dict(
        mean_encode_s=float(np.mean(enc_times)) if enc_times else None,
        mean_sim_s=float(np.mean(sim_times)) if sim_times else None,
        mean_plan_s=float(np.mean(plan_times)) if plan_times else None,
        mean_blind_s=float(np.mean(blind_times)) if blind_times else None,
        mean_query_s=float(np.mean(query_times)) if query_times else None,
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
        raise ValueError("C65 requires the original Video-MME dev32 512f manifest")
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
        alloc_specs={k: list(v) for k, v in design.ALLOC_SPECS.items()},
        arms=list(design.ARMS),
        alpha=design.ALPHA,
        model=model_path,
        commit=os.environ["C65_COMMIT"],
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
    print("C65 DONE", flush=True)
    for arm, stats in summary["accuracy"].items():
        print(
            f"  {arm:20s}: tie={stats['tie_fraction']:.4f} strict={stats['strict_accuracy']:.4f} argmax={stats['argmax_accuracy']:.4f}",
            flush=True,
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="C65 512-token allocation sweep on Video-MME dev32")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args(argv)
    if args.audit:
        audit(args.out_dir)
        print("C65 audit verified")
    else:
        run(args.out_dir)


if __name__ == "__main__":
    main()
