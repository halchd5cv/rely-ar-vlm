"""C13: label-assisted, selected-case diagnostics on C12's eight shared T33 errors.

Shift 0 ranks eight full-video ablations by fall in correct-answer margin.
Shifts 1..3 probe replication and recovery. They reuse the same videos and
questions, so this is not an independent estimate of generalization.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from research.visual_memory.c11_decompose_dev32 import (
    DEV32_MANIFEST_SHA256, LETTERS, apply_teacher_positions, base, encode_video, load_dev32,
)

# C12 v2, commit 2db03d6. Hash all four shifts of both anchors on all three questions.
ANCHORS = {
    "730-3": "ad87986ddf0513f76d7d0fc0e8dd18aa61a5e46100f4118733146ab690dfb929",
    "700-2": "d71493c6520d616fca620fdb81ee8915b5868b328cbb8ee3d42f2a543ba8824e",
    "822-1": "e7bea91c0622eba6e53c53cf9d3e01a52dc06e195bd12569780d2c118359f510",
    "875-3": "9148f56da4936c843f5298da8cc8a90ef0a82b0d68291f932fc36f632ad88f3e",
    "850-3": "63f87e894f46bfd30e2ed0759cf3c740d21eeeca9149542e1bd7551f2490ef79",
    "646-1": "c664ee0230661de71f093dd4311a7af37ca00f861be8515b78082152a8426999",
    "788-2": "1b5406999ff19a1d2df502e3f0c7040debee35eb1cfc8a51a7453e3a24d13253",
    "660-2": "7c1977e1b89ee30be673678b13b2139cb6c042c2c053bc7bb72455d27a85f8a4",
}
# The seven shared C12 errors outside the screening shift. Used only for reporting.
SHARED_HELD = {("730-3", 2), ("700-2", 2), ("646-1", 3), ("788-2", 2),
               ("788-2", 3), ("660-2", 1), ("660-2", 3)}
BASE = "merge_1900"
ARMS = ("evict", "add_target", "add_control", "swap_target", "swap_control",
        "swap_reverse_t", "swap_reverse_order")
K = 256


def fingerprint(rows):
    data = sorted((r["question_id"], r["shift"], r["arm"], r["answer"], r["logits"])
                  for r in rows if r["arm"] in ("full", "merge_1900"))
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def segments(n, grids):
    if grids != 256 or n % grids:
        raise ValueError("Expected 256 equal temporal grids")
    return np.arange(n) // (n // 8)


def choose(drops):
    # Opposite window is fixed by index, never selected for poor performance.
    if len(drops) != 8 or not np.isfinite(drops).all():
        raise ValueError("Incomplete screen")
    target = int(np.argmax(drops))
    return target, (target + 4) % 8


def sample(pool):
    if len(pool) < K:
        raise ValueError("Insufficient distinct slots for a matched intervention")
    return pool[np.linspace(0, len(pool)-1, K, dtype=int)]


def make_plans(seg, kept, target, control):
    # Each pair evicts exactly the same K donors outside BOTH windows.
    mask = np.zeros(len(seg), bool)
    mask[kept] = True
    if len(kept) != 1900 or mask.sum() != 1900 or not np.all(np.diff(kept) > 0):
        raise ValueError("Unexpected C12 budget or ordering")
    donors = sample(kept[~np.isin(seg[kept], [target, control])])
    rest = np.setdiff1d(kept, donors)
    plans = {"evict": rest}
    for name, window in [("target", target), ("control", control)]:
        extra = sample(np.flatnonzero((seg == window) & ~mask))
        plans["add_"+name] = np.union1d(kept, extra)
        plans["swap_"+name] = np.union1d(rest, extra)
    for arm in ARMS[-2:]:
        plans[arm] = plans["swap_target"]
    return plans


def arrange(arm, idx, retained, visual_pos):
    # Return aligned content indices and mRoPE coordinates. Only inserted tokens
    # change. Reverse T assignment alone, or move complete (content,T,H,W) pairs.
    order = np.arange(len(idx))
    pos = visual_pos[:, :, idx].copy()
    if arm in ARMS[-2:]:
        slots = np.flatnonzero(~retained[idx])
        times = pos[0, 0, slots]
        if len(slots) != K or np.unique(times).size < 2:
            raise ValueError("Degenerate temporal control")
        if arm == "swap_reverse_t":
            pos[0, 0, slots] = times[::-1]
        else:
            order[slots] = slots[np.argsort(-times, kind="stable")]
            pos = pos[:, :, order]
    return idx[order], pos


def evaluate(target, items, model, processor, sub, option_ids):
    import torch

    feats, grid, seconds = encode_video(items, model, processor, sub)
    n = len(feats)
    all_idx = np.arange(n)
    seg = segments(n, int(grid[0, 0]))
    kept, merged = base._run_candidate_selection_and_merge(
        vis_feats=feats, timestamps=base._build_timestamps_from_grid(n, grid),
        spatial_hw=base._infer_post_merge_hw(n, grid), num_tgrids=int(grid[0, 0]), cap=1900)
    kept = np.sort(kept)
    retained = np.isin(all_idx, kept)
    # Freeze all C12 merged survivors; inserted tokens are original ViT features.
    # A dropped slot may already contribute indirectly through merging.
    bank = feats.clone()
    kept_t = torch.as_tensor(kept, device=feats.device)
    bank[kept_t] = merged[kept_t].to(feats.dtype)
    del merged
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

    def score(q, shift, arm, idx, source):
        ids, vis, pos, answer = prompts[q, shift]
        content, coords = arrange(arm, idx, retained, pos[:, :, vis])
        keep = ~vis
        keep[np.flatnonzero(vis)[idx]] = True
        packed = ids[:, torch.as_tensor(keep, device=ids.device)]
        packed_pos = pos[:, :, keep].copy()
        packed_pos[:, :, vis[keep]] = coords
        np.testing.assert_array_equal(packed_pos[:, :, ~vis[keep]], pos[:, :, ~vis])
        logits, _ = base._run_lm_prefill_with_vis_embeds(
            submods=sub, input_ids=packed, video_tid=tid,
            vis_embeds=source[torch.as_tensor(content, device=ids.device)],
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
        return margin

    for q, shift in prompts:
        score(q, shift, "full", all_idx, feats)
        score(q, shift, BASE, kept, bank)
    if fingerprint(rows) != ANCHORS[target]:
        raise ValueError(f"{target}: C12 full/merge logits differ, got {fingerprint(rows)}")
    ref = next(r["margin"] for r in rows if r["question_id"] == target
               and r["arm"] == "full" and r["shift"] == 0)
    drops = [ref-score(target, 0, f"screen_{i}", all_idx[seg != i], feats) for i in range(8)]
    best, ctrl = choose(drops)
    plans = make_plans(seg, kept, best, ctrl)
    for shift in range(1, 4):
        score(target, shift, "omit_target", all_idx[seg != best], feats)
        score(target, shift, "omit_control", all_idx[seg != ctrl], feats)
    for (q, shift) in prompts:
        if shift:
            for arm, idx in plans.items():
                score(q, shift, arm, idx, bank)
    return dict(video_id=items[0]["video_id"], target=target, selected=best, control=ctrl,
                screen_margin_drops=drops, grid=grid.tolist(), kept=kept.tolist(),
                retained_counts=np.bincount(seg[kept], minlength=8).tolist(),
                evicted=np.setdiff1d(kept, plans["evict"]).tolist(),
                inserted={a: np.setdiff1d(plans["add_"+a], kept).tolist()
                          for a in ("target", "control")}, rows=rows)


def validate(result, target, items):
    rows = result["rows"]
    qs = {str(i["question_id"]) for i in items}
    expected = {(q, s, a) for q in qs for s in range(4) for a in ("full", BASE)}
    expected.update((target, 0, f"screen_{i}") for i in range(8))
    expected.update((target, s, a) for s in range(1, 4) for a in ("omit_target", "omit_control"))
    expected.update((q, s, a) for q in qs for s in range(1, 4) for a in ARMS)
    actual = {(r["question_id"], r["shift"], r["arm"]) for r in rows}
    if (actual != expected or len(rows) != len(expected) or fingerprint(rows) != ANCHORS[target]
            or result["target"] != target or result["video_id"] != items[0]["video_id"]):
        raise ValueError(f"Invalid checkpoint for {target}")
    for r in rows:
        x = np.asarray(r["logits"])
        gt = (LETTERS.index(r["answer"]) + r["shift"]) % 4
        if (x.shape != (4,) or not np.isfinite(x).all() or r["correct"] != int(x.argmax() == gt)
                or r["margin"] != x[gt]-np.delete(x, gt).max()):
            raise ValueError("Invalid scores")


def summarize(results, out):
    # Primary contrast: paired margin(swap_target) - margin(swap_control).
    # Always report both directions of correctness changes, including siblings.
    cases, totals = [], {}
    for result in results:
        target = result["target"]
        by = {(r["question_id"], r["shift"], r["arm"]): r for r in result["rows"]}
        for q, shift, arm in sorted(by):
            if arm != BASE or shift == 0:
                continue
            full = by[q, shift, "full"]
            group = "target" if q == target else "sibling"
            case = dict(video=result["video_id"], question=q, shift=shift, group=group,
                        shared_held=(q, shift) in SHARED_HELD,
                        selected=result["selected"], control=result["control"])
            for a in ("full", BASE, *ARMS):
                r = by[q, shift, a]
                case[a+"_margin"] = r["margin"]
                case[a+"_correct"] = r["correct"]
                case[a+"_pred"] = r["pred"]
            if q == target:
                # Positive when omitting the selected window hurts more.
                case["omission_gap"] = by[q, shift, "omit_control"]["margin"] - by[q, shift, "omit_target"]["margin"]
                case["target_drop"] = full["margin"] - by[q, shift, "omit_target"]["margin"]
            cases.append(case)

    for group in ("target", "sibling"):
        subset = [c for c in cases if c["group"] == group]
        stats = {}
        for arm in ("full", BASE, *ARMS):
            delta = [c[arm+"_correct"] - c[BASE+"_correct"] for c in subset]
            stats[arm] = dict(correct=sum(c[arm+"_correct"] for c in subset),
                              strict=sum(c[arm+"_margin"] > 0 for c in subset),
                              fixed=delta.count(1), broken=delta.count(-1),
                              margin_vs_base=float(np.mean([c[arm+"_margin"]-c[BASE+"_margin"] for c in subset])))
        gaps = [c["swap_target_margin"]-c["swap_control_margin"] for c in subset]
        totals[group] = dict(n=len(subset), arms=stats, swap_margin_gap=float(np.mean(gaps)))
    selected = [c for c in cases if c["group"] == "target"]
    totals["omission_gap"] = float(np.mean([c["omission_gap"] for c in selected]))
    # These selected errors are a descriptive subset, never the primary endpoint.
    shared = [c for c in selected if c["shared_held"]]
    totals["shared_held"] = dict(n=len(shared), strict_recoveries={
        arm: sum(c[arm+"_margin"] > 0 for c in shared) for arm in (BASE, *ARMS)})
    totals["by_target"] = {}
    for result in results:
        q = result["target"]
        part = [c for c in selected if c["question"] == q]
        totals["by_target"][q] = dict(
            selected=result["selected"], control=result["control"],
            screen_max=max(result["screen_margin_drops"]),
            screen_max_count=result["screen_margin_drops"].count(max(result["screen_margin_drops"])),
            mean_drop=float(np.mean([c["target_drop"] for c in part])),
            omission_gap=float(np.mean([c["omission_gap"] for c in part])),
            swap_margin_gap=float(np.mean([c["swap_target_margin"]-c["swap_control_margin"] for c in part])))
    with (out/"held.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for c in cases for k in c)))
        writer.writeheader()
        writer.writerows(cases)
    return totals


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
    targets = ["660-2"] if args.smoke else sorted(ANCHORS)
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
                strict_algorithms=True, screen_shift=0, evaluation_shifts=[1,2,3], k=K,
                selected_cases=True, uses_ground_truth=True, window_frames=64,
                primary="target swap_target minus swap_control mean held margin")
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
    print(json.dumps(summary["target"], indent=2))


if __name__ == "__main__":
    main()
