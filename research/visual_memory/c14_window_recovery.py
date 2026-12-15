"""C14: two complementary full/merged window experiments on C13's frozen cases.

Each window defines a 2x2 design: inside and outside independently full or
compressed. Full and compressed anchors are shared across both windows.
The hypotheses are diagnostic: unequal lengths, label-selected development cases.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from research.visual_memory.c13_evidence_recovery import (
    ANCHORS, BASE, DEV32_MANIFEST_SHA256, LETTERS, SHARED_HELD,
    apply_teacher_positions, base, encode_video, fingerprint, load_dev32, segments,
)

# Target question -> (sensitive window, opposite window, C13 signature).
FROZEN = {
    "646-1": (1, 5, "1b2b903be2dfa09459197088f9d0e2b875939b92b3fdf262c056537a7d18c90a"),
    "660-2": (4, 0, "220fecd38c62e5e4616c7e03c8f56b0a3b54af09a202e768b75f85f0d22b139d"),
    "700-2": (7, 3, "b7d703efe81c9294e43cdd92607b5bace2744d47f0f4c04c6195546567e9fc3d"),
    "730-3": (0, 4, "dfb32ba4a27ac2b0b443acdb68371cc9545b5653dd30143d52fc6e76be9e4bc8"),
    "788-2": (5, 1, "eb3be795245a6d08e7e103ba2a78692e29bc7f8e642c96893830fbdcda673ab8"),
    "822-1": (0, 4, "b1ce9f109febd09d8ed2764543c4a5a00bb834b82496ae461bd71540d27fa007"),
    "850-3": (7, 3, "dfed40ba39eca3de7da8aa55a82463a585857928355a206f6fe7c0fb4ff2a020"),
    "875-3": (7, 3, "7acc2c928e0ce5e3ceacaff17cc8426d26e5ec672b6b3645bae220cf480211ad"),
}
HYBRIDS = ("restore_target", "compress_target", "restore_control", "compress_control")
ARMS = ("full", BASE, *HYBRIDS)


def signature(case):
    # Freeze the C13 split, sampling geometry, retained slots and reference mRoPE.
    payload = [case[k] for k in ("video_id", "target", "selected", "control", "grid", "kept")]
    payload.append(sorted((r["question_id"], r["shift"], r["arm"], r["position_hash"])
                          for r in case["rows"] if r["arm"] in ("full", BASE)))
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def make_plans(seg, kept, target, control):
    """Map arm to ordered original indices and a per-output raw-feature mask."""
    if (len(kept) != 1900 or np.any(np.diff(kept) <= 0) or kept[0] < 0
            or kept[-1] >= len(seg) or control != (target + 4) % 8 or target not in range(8)):
        raise ValueError("Invalid retained slots or windows")
    retained = np.zeros(len(seg), bool)
    retained[kept] = True
    plans = {"full": (np.arange(len(seg)), np.ones(len(seg), bool)),
             BASE: (kept, np.zeros(len(kept), bool))}
    for label, window in (("target", target), ("control", control)):
        inside = seg == window
        for action, raw in (("restore", inside), ("compress", ~inside)):
            idx = np.flatnonzero(raw | retained)
            plans[action+"_"+label] = idx, raw[idx]
    return plans


def features_for(plan, feats, merged):
    import torch
    idx, raw = plan
    # C12 merges only within one temporal grid. Window edges coincide with
    # grid boundaries. Even previously retained slots revert to raw inside
    # a restored window, so no source is present in both raw and merged form.
    slots = torch.as_tensor(idx, device=feats.device)
    if raw.all():
        return feats.index_select(0, slots)
    result = merged.index_select(0, slots)
    if raw.any():
        mask = torch.as_tensor(raw, device=feats.device)
        result[mask] = feats[slots[mask]]
    return result


def check_anchors(case):
    target = case["target"]
    if fingerprint(case["rows"]) != ANCHORS[target] or signature(case) != FROZEN[target][2]:
        raise ValueError(f"{target}: C13 logits, window, indices or position hashes differ")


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
    for arm in ARMS:
        idx, raw = plans[arm]
        features = features_for((idx, raw), feats, merged)
        for q, shift in prompts:
            if arm not in HYBRIDS or shift:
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
    expected = {(q,s,a) for q in answers for s in range(4) for a in ARMS if s or a not in HYBRIDS}
    grid = case["grid"]
    seg = segments(int(np.prod(grid))//4, grid[0][0])
    plans = make_plans(seg, np.array(case["kept"]), case["selected"], case["control"])
    for r in case["rows"]:
        q, s, a = r["question_id"], r["shift"], r["arm"]
        if (q,s,a) not in expected:
            raise ValueError("Unexpected or duplicated row")
        expected.remove((q,s,a))
        x = np.asarray(r["logits"])
        gt = (LETTERS.index(answers[q]) + s) % 4
        if (x.shape != (4,) or not np.isfinite(x).all() or r["answer"] != answers[q]
                or r["correct"] != int(x.argmax() == gt) or r["pred"] != LETTERS[(int(x.argmax())-s)%4]
                or r["margin"] != x[gt]-np.delete(x,gt).max() or r["tokens"] != len(plans[a][0])):
            raise ValueError("Inconsistent score or token count")
    if expected or len(case["rows"]) != 60:
        raise ValueError("Incomplete C14 video")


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
        # Within the full-only subset, which side alone suffices for strict recovery?
        patterns = {}
        for label in ("target", "control"):
            counts = dict(inside_only=0, outside_only=0, either=0, neither=0)
            for r in rows:
                if r["full_only"]:
                    inside = r["restore_"+label+"_margin"] > 0
                    outside = r["compress_"+label+"_margin"] > 0
                    counts[("neither","inside_only","outside_only","either")[inside+2*outside]] += 1
            patterns[label] = counts
        return dict(n=len(rows), videos=len({r["video"] for r in rows}), arms=stats,
                    full_only_patterns=patterns)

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
                primary="strict recoveries on shared_held: restore_target vs restore_control")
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
