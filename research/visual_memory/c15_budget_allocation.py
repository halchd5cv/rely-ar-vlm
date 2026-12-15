"""C15 fixed-budget allocation on C13's label-assisted development windows.

Each guided plan extends exactly the same 1900 indices. The 3500-slot
direct candidate is selected independently. Pool again from raw features
after choosing the complete set, to avoid counting any source twice.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from research.visual_memory.c13_evidence_recovery import (
    BASE, DEV32_MANIFEST_SHA256, LETTERS, SHARED_HELD,
    apply_teacher_positions, base, encode_video, load_dev32, segments,
)

from research.visual_memory.c14_window_recovery import FROZEN, check_anchors

BUDGET = 3500
EXTRA = BUDGET - 1900
GUIDED = ("local", "control", "uniform", "mixed")
MATCHED = (*GUIDED, "direct")
ARMS = ("full", BASE, *MATCHED)


def allocations(target, control):
    if target not in range(8) or control != (target + 4) % 8:
        raise ValueError("Unexpected C13 windows")
    plans = {}
    for name, window in (("local", target), ("control", control)):
        counts = np.zeros(8, dtype=int)
        counts[window] = EXTRA
        plans[name] = counts
    plans["uniform"] = np.full(8, EXTRA//8)
    # First two non-target windows in chronological order get the remainder.
    per, remainder = divmod(EXTRA//2, 7)
    counts = np.full(8, per)
    counts[target] = EXTRA//2
    counts[np.flatnonzero(np.arange(8) != target)[:remainder]] += 1
    plans["mixed"] = counts
    return plans


def make_plans(seg, kept, target, control):
    if (len(kept) != 1900 or np.any(np.diff(kept) <= 0)
            or kept[0] < 0 or kept[-1] >= len(seg)):
        raise ValueError("Invalid anchor indices")
    retained = np.zeros(len(seg), bool)
    retained[kept] = True
    pools = [np.flatnonzero((seg == w) & ~retained) for w in range(8)]
    plans = {}
    for arm, counts in allocations(target, control).items():
        parts = [kept]
        for pool, k in zip(pools, counts):
            if len(pool) < k:
                raise ValueError(f"Insufficient dropped tokens for {arm}")
            if k:
                parts.append(pool[np.linspace(0, len(pool)-1, k, dtype=int)])
        idx = np.sort(np.concatenate(parts))
        if len(idx) != BUDGET or np.any(np.diff(idx) <= 0):
            raise ValueError("Budget or duplicate index violation")
        plans[arm] = idx
    return plans


def pool(feats, idx, grids):
    import torch
    slots = torch.as_tensor(idx, device=feats.device, dtype=torch.long)
    features, _, _ = base.merge_dropped_into_kept_intra_tgrid_torch(
        feats, slots, grids, merge_threshold=0.5)
    return features.to(feats.dtype)


def evaluate(target, items, model, processor, sub, option_ids):
    import torch

    feats, grid, seconds = encode_video(items, model, processor, sub)
    n = len(feats)
    seg = segments(n, int(grid[0, 0]))
    kept, merged = base._run_candidate_selection_and_merge(
        vis_feats=feats, timestamps=base._build_timestamps_from_grid(n, grid),
        spatial_hw=base._infer_post_merge_hw(n, grid), num_tgrids=int(grid[0, 0]), cap=1900)
    kept = np.sort(kept)
    best, ctrl, _ = FROZEN[target]
    plans = make_plans(seg, kept, best, ctrl)
    direct, direct_bank = base._run_candidate_selection_and_merge(
        vis_feats=feats, timestamps=base._build_timestamps_from_grid(n, grid),
        spatial_hw=base._infer_post_merge_hw(n, grid), num_tgrids=int(grid[0, 0]), cap=BUDGET)
    plans["direct"] = np.sort(direct)
    tid = int(model.config.video_token_id)
    prompts = {}
    for item in items:
        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            ids = base._build_prompt_ids_from_video_meta(
                processor=processor, tokenizer=processor.tokenizer, video_tid=tid,
                prompt_text=base.build_mcqa_prompt(item["question"], perm["options"]),
                total_vis=n, device=feats.device)
            raw = base._compute_video_rope_position_ids(
                sub["get_rope_index"], input_ids=ids, attention_mask=torch.ones_like(ids),
                video_grid_thw=grid, second_per_grid_ts=seconds,
                mm_token_type_ids=base._video_type_ids(ids, tid)).cpu().numpy()
            vis = (ids[0] == tid).cpu().numpy()
            pos = apply_teacher_positions(raw, vis, "T33")
            prompts[str(item["question_id"]), int(perm["shift"])] = ids, vis, pos, item["answer"]

    rows = []

    def score(q, shift, arm, idx, features):
        ids, vis, pos, answer = prompts[q, shift]
        keep = ~vis
        keep[np.flatnonzero(vis)[idx]] = True
        packed = ids[:, torch.as_tensor(keep, device=ids.device)]
        packed_pos = pos[:, :, keep].copy()
        np.testing.assert_array_equal(packed_pos[:, :, ~vis[keep]], pos[:, :, ~vis])
        logits, _ = base._run_lm_prefill_with_vis_embeds(
            submods=sub, input_ids=packed, video_tid=tid,
            vis_embeds=features,
            keep_mask=torch.ones_like(packed[0], dtype=torch.bool),
            position_ids=torch.as_tensor(packed_pos, device=ids.device), compact_pos=False,
            option_token_ids=option_ids)
        vals = np.array([logits[x] for x in LETTERS], dtype=float)
        gt = (LETTERS.index(answer) + shift) % 4
        margin = float(vals[gt] - np.delete(vals, gt).max())
        rows.append(dict(question_id=q, shift=shift, arm=arm, answer=answer,
                         pred=LETTERS[(int(vals.argmax())-shift) % 4], logits=vals.tolist(),
                         margin=margin, correct=int(vals.argmax() == gt), tokens=len(idx),
                         position_hash=hashlib.sha256(packed_pos.tobytes()).hexdigest()))

    case = dict(video_id=items[0]["video_id"], target=target, selected=best, control=ctrl,
                grid=grid.tolist(), kept=kept.tolist(), rows=rows)
    case["indices"] = {a: idx.tolist() for a, idx in plans.items()}
    for arm in ARMS:
        if arm == "full":
            idx, features = np.arange(n), feats
        elif arm == BASE or arm == "direct":
            idx = kept if arm == BASE else plans["direct"]
            bank = merged if arm == BASE else direct_bank
            features = bank.index_select(0, torch.as_tensor(idx, device=feats.device))
        else:
            idx = plans[arm]
            features = pool(feats, idx, int(grid[0, 0]))
        for q, shift in prompts:
            if arm not in MATCHED or shift:
                score(q, shift, arm, idx, features)
        del features
        if arm == BASE:
            check_anchors(case)
            print(target, "C13 anchors verified", flush=True)
    return case


def validate(case, target, items):
    if case["target"] != target or case["video_id"] != items[0]["video_id"]:
        raise ValueError("Wrong video or question")
    check_anchors(case)
    answers = {str(i["question_id"]): i["answer"] for i in items}
    expected = {(q,s,a) for q in answers for s in range(4) for a in ARMS if s or a not in MATCHED}
    grid = case["grid"]
    seg = segments(int(np.prod(grid))//4, grid[0][0])
    plans = make_plans(seg, np.array(case["kept"]), case["selected"], case["control"])
    for arm in GUIDED:
        if case["indices"][arm] != plans[arm].tolist():
            raise ValueError("Allocation changed")
    direct = np.array(case["indices"]["direct"])
    if (direct.shape != (BUDGET,) or direct.dtype.kind != "i" or direct[0] < 0
            or direct[-1] >= len(seg) or np.any(np.diff(direct) <= 0)):
        raise ValueError("Invalid direct candidate")
    lengths = {"full": len(seg), BASE: 1900, **dict.fromkeys(MATCHED, BUDGET)}
    for r in case["rows"]:
        q, s, a = r["question_id"], r["shift"], r["arm"]
        if (q,s,a) not in expected:
            raise ValueError("Unexpected or duplicated row")
        expected.remove((q,s,a))
        x = np.asarray(r["logits"])
        gt = (LETTERS.index(answers[q]) + s) % 4
        if (x.shape != (4,) or not np.isfinite(x).all() or r["answer"] != answers[q]
                or r["correct"] != int(x.argmax() == gt) or r["pred"] != LETTERS[(int(x.argmax())-s)%4]
                or r["margin"] != x[gt]-np.delete(x,gt).max() or r["tokens"] != lengths[a]):
            raise ValueError("Inconsistent score or token count")
    if expected or len(case["rows"]) != 69:
        raise ValueError("Incomplete C15 video")


def summarize(results, out):
    held = []
    for case in results:
        target = case["target"]
        by = {(r["question_id"], r["shift"], r["arm"]): r for r in case["rows"]}
        for q, shift, arm in sorted(by):
            if arm != BASE or shift == 0:
                continue
            row = dict(video=case["video_id"], question=q, shift=shift,
                       group="target" if q == target else "sibling",
                       shared_held=(q,shift) in SHARED_HELD,
                       selected=case["selected"], control=case["control"])
            for a in ARMS:
                r = by[q,shift,a]
                for field in ("tokens", "correct", "pred", "margin"):
                    row[a+"_"+field] = r[field]
            row["full_only"] = q == target and row["full_margin"] > 0 >= row[BASE+"_margin"]
            held.append(row)
    with (out/"held.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(held[0]))
        writer.writeheader()
        writer.writerows(held)

    def report(rows):
        if not rows:
            return {"n": 0}
        stats = {}
        for arm in ARMS:
            gains = [int(r[arm+"_margin"] > 0)-int(r[BASE+"_margin"] > 0) for r in rows]
            stats[arm] = dict(correct=sum(r[arm+"_correct"] for r in rows),
                              strict=sum(r[arm+"_margin"] > 0 for r in rows),
                              ties=sum(r[arm+"_margin"] == 0 for r in rows),
                              strict_fixed=gains.count(1), strict_broken=gains.count(-1),
                              mean_tokens=float(np.mean([r[arm+"_tokens"] for r in rows])),
                              mean_margin=float(np.mean([r[arm+"_margin"] for r in rows])))
        paired = {}
        for ref in ("local", "control", "uniform", "direct"):
            diffs = [int(r["mixed_margin"] > 0)-int(r[ref+"_margin"] > 0) for r in rows]
            # Collapse repeated option rotations within each video before averaging.
            gaps = {}
            for r in rows:
                gaps.setdefault(r["video"], []).append(r["mixed_margin"]-r[ref+"_margin"])
            paired[ref] = dict(strict_wins=diffs.count(1), strict_losses=diffs.count(-1),
                               video_mean_gap=float(np.mean([np.mean(x) for x in gaps.values()])))
        return dict(n=len(rows), videos=len({r["video"] for r in rows}), arms=stats,
                    mixed_vs=paired)

    targets = [r for r in held if r["group"] == "target"]
    return dict(target=report(targets), sibling=report([r for r in held if r["group"] == "sibling"]),
                shared_held=report([r for r in targets if r["shared_held"]]),
                full_only=report([r for r in targets if r["full_only"]]),
                by_target={c["target"]: report([r for r in targets if r["question"] == c["target"]])
                           for c in results})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != DEV32_MANIFEST_SHA256:
        raise ValueError("Expected the unchanged C12 dev32 512-frame manifest")
    groups = load_dev32(args.manifest)
    targets = ["660-2"] if args.smoke else sorted(FROZEN)
    videos = {}
    for q in targets:
        items, = [items for items in groups.values() if any(str(i["question_id"]) == q for i in items)]
        videos[q] = sorted(items, key=lambda i: i["question_id"])
    if len({items[0]["video_id"] for items in videos.values()}) != len(targets):
        raise ValueError("Expected one target per video")

    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.manual_seed(42)
    np.random.seed(42)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    config = out/"run.json"
    meta = dict(commit=base._git_head_short(base.REPO_ROOT), model=args.model_name,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                torch=str(torch.__version__), transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(), manifest_sha256=DEV32_MANIFEST_SHA256,
                targets=targets, mode="T33", precision="bfloat16", attention="sdpa",
                strict_algorithms=True, c13_screen_shift=0, evaluation_shifts=[1,2,3],
                selected_cases=True, uses_ground_truth=True, window_frames=64,
                budget=BUDGET, extra=EXTRA, merge_threshold=0.5,
                primary="shared_held strict mixed vs local", secondary="mixed vs uniform")
    if any(out.iterdir()) and (not config.exists() or json.loads(config.read_bytes()) != meta):
        raise ValueError("Incompatible resume configuration")
    config.write_text(json.dumps(meta, indent=2), encoding="utf8")
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa").eval()
    sub = base._resolve_qwen_vl_submodules(model)
    option_ids = {k: int(processor.tokenizer.encode(k, add_special_tokens=False)[-1]) for k in LETTERS}
    results = []
    with torch.inference_mode():
        for q, items in videos.items():
            path = out/f"case_{q}.json"
            if path.exists():
                result = json.loads(path.read_bytes())
                validate(result, q, items)
            else:
                print("Evaluating", q, flush=True)
                torch.cuda.reset_peak_memory_stats()
                result = evaluate(q, items, model, processor, sub, option_ids)
                result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                validate(result, q, items)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
                tmp.replace(path)
            results.append(result)
            print(f"[{len(results)}/{len(videos)}] {q}: {len(result['rows'])} scores", flush=True)
    summary = summarize(results, out)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(summary["shared_held"], indent=2))


if __name__ == "__main__":
    main()
