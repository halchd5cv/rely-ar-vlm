"""C3 dev32: exchange 500 slots while keeping 3300 common visual positions."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from research.visual_memory import a1_oracle_headroom as a1
from research.visual_memory import eval_option_c_v2 as v2
from research.visual_memory.eval_position_controls import LETTERS, base, encode_video, load_dev32

SEEDS = (55, 56, 57)
ARMS = [f"segment_{i}" for i in range(16)] + [f"random_{s}" for s in SEEDS] + [
    "uniform", "cand", "v2_l26"
]


def plans(n, backbone, video_id):
    """Rows 0..15 exchange equal-size focal slices. The next four are matched controls."""
    if n % 16 or len(backbone) != 1900 or np.any(np.diff(backbone) <= 0) or backbone[0] < 0 or backbone[-1] >= n:
        raise ValueError("Invalid grid or backbone")
    off = np.setdiff1d(np.arange(n), backbone)
    uniform = off[a1.uniform_indices(len(off), 1900)]
    common = np.union1d(backbone, uniform[a1.uniform_indices(1900, 1400)])
    free = np.setdiff1d(off, common)
    candidates = []
    for g in range(16):
        pool = free[free // (n // 16) == g]
        if len(pool) < 500:
            raise ValueError(f"Segment {g} has fewer than 500 free slots")
        candidates.append(np.union1d(common, pool[a1.uniform_indices(len(pool), 500)]))
    for seed in SEEDS:
        key = hashlib.sha256(f"{video_id}/{seed}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
        candidates.append(np.union1d(common, rng.choice(free, 500, replace=False)))
    return np.stack(candidates + [np.union1d(backbone, uniform)])


def chosen(scores, outcomes):
    """Expected held-out accuracy under uniform tie-breaking, one value per question."""
    top = scores == scores.max(axis=1, keepdims=True)
    return (outcomes * top).sum(axis=1) / top.sum(axis=1)


def metrics(logits, answers, l26, deletion=None):
    # Shape: question, permutation, candidate, letter. Only shift 0 selects a segment.
    if logits.shape != (3, 4, len(ARMS), 4) or l26.shape != (3, 16):
        raise ValueError("Incomplete C3 video")
    if not np.isfinite(logits).all() or not np.isfinite(l26).all():
        raise ValueError("Non-finite scores")
    labels = np.array([LETTERS.index(a) for a in answers])
    gt = (labels[:, None] + np.arange(4)) % 4
    correct = logits.argmax(-1) == gt[:, :, None]
    held = correct[:, 1:].mean(axis=1)
    z = logits[:, 0].astype(float)
    mask = labels[:, None, None] == np.arange(4)
    margin = np.where(mask, z, -np.inf).max(-1) - np.where(mask, -np.inf, z).max(-1)
    utility = margin[:, :16] - margin[:, [ARMS.index("uniform")]]
    pool = held[:, :16]
    result = {name: held[:, i] for i, name in enumerate(ARMS) if i >= 16}
    result.update(
        random_mean=held[:, 16:19].mean(1),
        segment_mean=pool.mean(1),
        conditional_gt=chosen(utility, pool),
        shared_gt=chosen(utility.mean(0, keepdims=True), pool),
        l26=chosen(l26, pool),
        swap1=chosen(np.roll(l26, -1, axis=0), pool),
        swap2=chosen(np.roll(l26, -2, axis=0), pool),
    )
    result["swap_mean"] = (result["swap1"] + result["swap2"]) / 2
    if deletion is not None:
        if deletion.shape != (3, 16) or not np.isfinite(deletion).all():
            raise ValueError("Invalid A1 scores")
        result["a1_gt"] = chosen(deletion, pool)
    return result


def summarize(videos):
    means = {k: np.array([v[k].mean() for v in videos]) for k in videos[0]}
    draws = np.random.default_rng(55).integers(len(videos), size=(10000, len(videos)))
    contrasts = {}
    for arm, controls in [
        ("conditional_gt", ["cand", "uniform", "random_mean", "segment_mean", "shared_gt", "l26", "v2_l26"]),
        ("l26", ["swap1", "swap2", "swap_mean", "uniform", "cand"]),
        ("v2_l26", ["cand"]),
    ]:
        if arm == "conditional_gt" and "a1_gt" in means:
            controls.append("a1_gt")
        for control in controls:
            diff = (means[arm] - means[control]) * 100
            contrasts[f"{arm}_minus_{control}"] = dict(
                delta_pp=float(diff.mean()),
                ci95_pp=np.quantile(diff[draws].mean(axis=1), [.025, .975]).tolist(),
                positive=int((diff > 1e-10).sum()), negative=int((diff < -1e-10).sum()))
    main = contrasts["conditional_gt_minus_cand"]
    return dict(videos=len(videos), evaluation_shifts=[1, 2, 3], a1_included="a1_gt" in means,
                accuracy={k: float(a.mean()) for k, a in means.items()}, paired=contrasts,
                position_pass=bool(len(videos) == 32 and main["delta_pp"] >= 4 and main["ci95_pp"][0] > 0))


def a1_scores(folder, stem, mode, record):
    """A1 arrays are ordered by question. Verify this using the companion predictions."""
    meta = json.loads((folder / "run.json").read_text(encoding="utf8"))
    if (meta["stage"], meta["teacher"], meta["utility_shifts"], meta["manifest_sha256"]) != (
            "a1", mode, 1, a1.DEV32_MANIFEST_SHA256):
        raise ValueError("A1 must use matching positions, dev32 and original order only")
    rows = [json.loads(line) for line in (folder / f"{stem}.jsonl").read_text(encoding="utf8").splitlines()]
    keys = list(dict.fromkeys((r["video_id"], r["question_id"], r["original_answer"]) for r in rows))
    expected = [(str(record["video_id"]), q, a) for q, a in zip(record["question_ids"], record["answers"])]
    with np.load(folder / f"{stem}.npz") as old:
        if keys != expected or any(not np.array_equal(old[k], record[k]) for k in ("grid", "segment_bounds")):
            raise ValueError(f"A1 identity or segmentation mismatch at {stem}")
        # A1 deleted from the full sequence. Its separate cand arm is not the C3 backbone.
        overlap = np.intersect1d(old["idx_cand_1900"], record["idx_cand_1900"]).size
        return old["q_u_gt"], overlap


def l26_route(scores, backbone, grid):
    grids = int(grid[0, 0])
    area = int(grid.prod()) // (4 * grids)
    return v2.c1.hybrid_allocate_tokens(scores, backbone, area, grids, 3800, 0.5,
                                       a1.segment_bounds(grids, 16))


def video_metrics(record, stem, deletion=None):
    grid = record["grid"]
    n = int(grid.prod()) // 4
    b = record["idx_cand_1900"]
    if not np.array_equal(record["plans"], plans(n, b, str(record["video_id"]))):
        raise ValueError(f"Candidate mismatch at {stem}")
    if not np.array_equal(record["idx_l26"], [l26_route(s, b, grid) for s in record["l26"]]):
        raise ValueError(f"L26 mismatch at {stem}")
    cand = record["idx_cand_3800"]
    if len(cand) != 3800 or np.any(np.diff(cand) <= 0) or cand[0] < 0 or cand[-1] >= n:
        raise ValueError(f"Invalid candidate at {stem}")
    return metrics(record["logits"], record["answers"], record["l26"], deletion)


def evaluate(items, model, processor, sub, option_ids, mode):
    import torch

    feats, grid, seconds = encode_video(items, model, processor, sub)
    device = feats.device
    tid = int(model.config.video_token_id)
    n, grids = len(feats), int(grid[0, 0])
    hw = base._infer_post_merge_hw(n, grid)
    if not hw or n != grids * hw[0] * hw[1] or grids % 16:
        raise ValueError("Need 16 equal temporal segments")
    segments = a1.segment_bounds(grids, 16)
    stamps = base._build_timestamps_from_grid(n, grid)

    def bank(cap):
        idx, merged = base._run_candidate_selection_and_merge(
            vis_feats=feats, timestamps=stamps, spatial_hw=hw, num_tgrids=grids, cap=cap, merge_threshold=0.5)
        idx = np.sort(idx)
        return idx, merged[torch.as_tensor(idx, device=device)]

    backbone, compact = bank(1900)
    cand, cand_feats = bank(3800)
    archive = v2.FeatureArchive(feats, "int4")
    del feats
    layout = grid.cpu().numpy()
    idx = plans(n, backbone, items[0]["video_id"])
    logits = np.full((3, 4, len(ARMS), 4), np.nan, dtype=np.float32)
    scores, routes = [], []
    for qi, item in enumerate(items):
        attention = v2.c2._extract_prompt_attention(
            sub, processor, compact, grid, seconds, backbone, item["question"], tid, mode, device, total_vis=n)
        score = v2.c2.aggregate_segment_attention(attention, backbone, n // grids, segments, mode="mean")[26]
        scores.append(score)
        routes.append(l26_route(score, backbone, layout))
        prompts = []
        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            ids = base._build_prompt_ids_from_video_meta(
                processor=processor, tokenizer=processor.tokenizer, video_tid=tid,
                prompt_text=base.build_mcqa_prompt(item["question"], perm["options"]), total_vis=n, device=device)
            raw = base._compute_video_rope_position_ids(
                sub["get_rope_index"], input_ids=ids, attention_mask=torch.ones_like(ids),
                video_grid_thw=grid, second_per_grid_ts=seconds, mm_token_type_ids=base._video_type_ids(ids, tid))
            vis = (ids[0] == tid).cpu().numpy()
            if vis.sum() != n:
                raise ValueError("Vision slot count mismatch")
            pos = a1.apply_teacher_positions(raw.cpu().numpy(), vis, mode)
            prompts.append((perm["shift"], ids, vis, pos))

        for j, selected in enumerate([*idx, cand, routes[-1]]):
            bank_feats = cand_feats if ARMS[j] == "cand" else v2.blend_hybrid_features(
                archive, compact, selected, backbone)
            for shift, ids, vis, pos in prompts:
                keep = ~vis
                keep[np.flatnonzero(vis)[selected]] = True
                packed = ids[:, torch.as_tensor(keep, device=device)]
                result, _ = base._run_lm_prefill_with_vis_embeds(
                    submods=sub, input_ids=packed, video_tid=tid, vis_embeds=bank_feats,
                    keep_mask=torch.ones_like(packed[0], dtype=torch.bool),
                    position_ids=torch.as_tensor(pos[:, :, keep], device=device),
                    compact_pos=False, option_token_ids=option_ids)
                logits[qi, shift, j] = [result[k] for k in LETTERS]
    return dict(video_id=items[0]["video_id"], question_ids=[i["question_id"] for i in items],
                answers=[i["answer"] for i in items], grid=layout, segment_bounds=segments,
                idx_cand_1900=backbone, idx_cand_3800=cand, plans=idx, idx_l26=routes, l26=scores,
                archive_bytes=archive.nbytes, logits=logits)


def run(args):
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != a1.DEV32_MANIFEST_SHA256:
        raise ValueError("C3 requires the locked dev32 512f manifest")
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    groups = load_dev32(args.manifest)
    folder = args.out_dir
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(stage="c3", commit=base._git_head_short(base.REPO_ROOT), teacher=args.teacher,
                manifest_sha256=a1.DEV32_MANIFEST_SHA256, model=args.model_name, arms=ARMS,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), transformers=transformers.__version__,
                attention="eager", precision="int4", seeds=list(SEEDS), selection_shift=0,
                evaluation_shifts=[1, 2, 3], backbone=1900, background=1400, focal=500)
    config = folder / "run.json"
    if config.exists():
        if json.loads(config.read_text(encoding="utf8")) != meta:
            raise ValueError("Changed configuration. Use a fresh output directory.")
    elif any(folder.iterdir()):
        raise ValueError("Output directory lacks run.json")
    else:
        config.write_text(json.dumps(meta, indent=2), encoding="utf8")
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, dtype=torch.bfloat16, device_map="auto", attn_implementation="eager").eval()
    sub = base._resolve_qwen_vl_submodules(model)
    option_ids = {a: int(processor.tokenizer.encode(a, add_special_tokens=False)[-1]) for a in LETTERS}
    with torch.inference_mode():
        for i, vid in enumerate(sorted(groups), 1):
            path = folder / f"video_{i:02}.npz"
            items = groups[vid]
            pending = not path.exists()
            temp = path.with_suffix(".tmp.npz")
            if pending:
                start = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
                data = evaluate(items, model, processor, sub, option_ids, args.teacher)
                torch.cuda.synchronize()
                data.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(), seconds=time.perf_counter()-start)
                np.savez_compressed(temp, **data)
            with np.load(temp if pending else path) as z:
                if (str(z["video_id"]) != vid or z["question_ids"].tolist() != [x["question_id"] for x in items]
                        or z["answers"].tolist() != [x["answer"] for x in items]):
                    raise ValueError(f"Video mismatch at {path}")
                video_metrics(z, path.stem)
                print(f"[{i}/32] {vid} {float(z['seconds']):.1f}s peak {int(z['peak_allocated_bytes'])/2**30:.2f} GiB")
            if pending:
                temp.replace(path)
            if args.smoke:
                return


def analyze(folder, a1_dir=None):
    meta = json.loads((folder / "run.json").read_text(encoding="utf8"))
    if (meta["stage"], meta["arms"], meta["manifest_sha256"]) != ("c3", ARMS, a1.DEV32_MANIFEST_SHA256):
        raise ValueError("Wrong C3 schema or manifest")
    videos, ids, overlaps = [], set(), []
    for i in range(1, 33):
        stem = f"video_{i:02}"
        with np.load(folder / f"{stem}.npz") as z:
            ids.add(str(z["video_id"]))
            deletion = None
            if a1_dir:
                deletion, overlap = a1_scores(a1_dir, stem, meta["teacher"], z)
                overlaps.append(overlap)
            videos.append(video_metrics(z, stem, deletion))
    if len(ids) != 32:
        raise ValueError("Expected 32 distinct videos")
    result = summarize(videos)
    result["teacher"] = meta["teacher"]
    if a1_dir:
        result["a1_cand_overlaps_out_of_1900"] = overlaps
    filename = "summary_with_a1.json" if a1_dir else "summary.json"
    (folder / filename).write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--model-name")
    parser.add_argument("--teacher", choices=["orig", "T33"])
    parser.add_argument("--a1-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if not args.analyze_only:
        if not (args.teacher and args.model_name and args.manifest):
            parser.error("GPU evaluation requires --teacher, --model-name and --manifest")
        run(args)
    if not args.smoke:
        analyze(args.out_dir, args.a1_dir)
