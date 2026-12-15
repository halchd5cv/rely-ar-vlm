"""Run 42: paired temporal and post-video position interventions on dev32."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.visual_memory import eval_flip_interventions as base

ROOT = base.REPO_ROOT / "research/results/baselines_2026"
ARMS = [b + str(i) for b in "AB" for i in range(1, 5)]
LETTERS = base.OPTION_LETTERS


def position_variants(pos, visual, keep):
    """Return full-length positions for Run 41's prefill helper, which slices once."""
    if pos.shape != (3, 1, len(visual)) or not np.any(visual & keep):
        raise ValueError("Expected video mRoPE positions [3, 1, L] with retained patches")
    last = np.flatnonzero(visual)[-1]
    compact = base.compact_visual_position_ids(pos, visual, keep)
    # The post-text offset always comes from the compact reference, even in arm 3.
    temporal = pos.copy()
    temporal[0, 0, visual & keep] = compact[0, 0, visual[keep]]
    for i, source in enumerate((pos, temporal, pos, temporal), 1):
        variant = source.copy()
        if i >= 3:
            variant[:, :, last + 1:] = compact[:, :, np.count_nonzero(keep[:last + 1]):]
        yield i, variant


def digest(array):
    return hashlib.sha256(np.asarray(array, dtype="<i8").tobytes()).hexdigest()


# Run 43: 1/3 reproduce Run 42; E6 scans Full, E7 shares those endpoints.
SCAN = {"p33": 33, "p41": 41, "p50": 50, "p66": 66, "p90": 90, "p122": 122}
BUDGETS = {"A": None, "B": 1900, "C": 3800, "D": 7680}
RUN43_ARMS = [b + a for b in BUDGETS for a in ("1", "3")]
RUN43_ARMS += ["A" + a for a in SCAN] + [b + a for b in "AB" for a in ("text", "time2")]


def scan_variants(pos, visual, keep, prefix):
    """Fixed dev32 geometry. Reject drift instead of silently duplicating controls."""
    start = np.flatnonzero(visual)[-1] + 1
    t = pos[0, 0, visual & keep]
    if (pos.shape != (3, 1, len(visual)) or start + 1 >= len(visual)
            or not np.all(pos[:, 0, start] == 25) or (t.min(), t.max()) != (15, 57)):
        raise ValueError("Unexpected Run 42 coordinates; check processor and sampling")
    variants = {"1": pos}
    for label, target in {"3": 58, **(SCAN if prefix == "A" else {})}.items():
        shifted = pos.copy()
        shifted[:, :, start:] += target - 25
        variants[label] = shifted
    if prefix in ("A", "B"):
        # Hold vision_end fixed and shift only its suffix, including the answer prompt.
        text = pos.copy()
        text[:, :, start + 1:] += 33
        variants["text"] = text
        # Stretch time about its first coordinate, preserving spatial IDs and text.
        spaced = pos.copy()
        spaced[0, 0, visual] = 15 + 2 * (pos[0, 0, visual] - 15)
        variants["time2"] = spaced
    if len({digest(v[:, :, keep]) for v in variants.values()}) != len(variants):
        raise ValueError("Duplicate effective position intervention")
    return variants.items()


def load_dev32(manifest):
    items = base.validate_manifest_items(
        [json.loads(s) for s in manifest.read_text(encoding="utf8").splitlines() if s.strip()],
        require_frames=True)
    groups = defaultdict(list)
    for item in items:
        groups[item["video_id"]].append(item)
    if len(groups) != 32 or len(items) != 96:
        raise ValueError("Run 42 requires the 32-video, 96-question development manifest")
    for vid, rows in groups.items():
        if len(rows) != 3 or len(rows[0]["frame_paths"]) != 512 or any(
                x["frame_paths"] != rows[0]["frame_paths"] for x in rows):
            raise ValueError(f"Expected three questions sharing 512 frames for {vid}")
    return groups


def references():
    paths = {"A1": "native_videos_long32_512f/full_video_native",
             "B1": "spatial2x2_merge_step4/512f_cap1900_merge_only"}
    refs = {}
    for arm, path in paths.items():
        rows = (ROOT / path / "predictions.jsonl").read_text(encoding="utf8").splitlines()
        refs[arm] = {(x["video_id"], x["question_id"]): x for x in map(json.loads, rows)}
    return refs


def summarize(rows, keys, run43=False, *, arms=None, comparisons=None):
    if arms is None:
        arms = RUN43_ARMS if run43 else ARMS
    paired = defaultdict(dict)
    for x in rows:
        key = (x["video_id"], x["question_id"])
        cell = (x["arm"], x["shift"])
        if cell in paired[key]:
            raise ValueError(f"Duplicate result: {key}, {cell}")
        paired[key][cell] = x
    cells = {(a, s) for a in arms for s in range(4)}
    if set(paired) != set(keys) or any(set(v) != cells for v in paired.values()):
        raise ValueError("Incomplete paired run")
    result = {}
    for arm in arms:
        per_video = defaultdict(list)
        stable = original = all_correct = 0
        for key, table in paired.items():
            trials = [table[arm, s] for s in range(4)]
            all_correct += int(all(t["correct"] for t in trials))
            stable += len({t["original_pred"] for t in trials}) == 1
            original += trials[0]["correct"]
            per_video[key[0]].append(np.mean([t["correct"] for t in trials]))
        result[arm] = dict(original_correct=original, stable_questions=stable, all_correct_questions=all_correct,
                           mean_accuracy=float(np.mean([np.mean(v) for v in per_video.values()])))
    contrasts = {}
    vids = sorted({k[0] for k in keys})
    samples = np.random.default_rng(42).integers(len(vids), size=(2000, len(vids)))
    if run43:
        comparisons = [(a, a[0] + "1") for a in arms if not a.endswith("1")]
        comparisons.extend((b + "3", b + "text") for b in "AB")
    elif comparisons is None:
        comparisons = [(b + l, b + r) for b in "AB" for l, r in ("21", "31", "41", "42", "43")]
    effects = {}
    for a, b in comparisons:
        diffs = defaultdict(list)
        for key, table in paired.items():
            diffs[key[0]].append(np.mean([table[a, s]["correct"] - table[b, s]["correct"] for s in range(4)]))
        effects[f"{a}-{b}"] = np.array([np.mean(diffs[v]) for v in vids])
    if run43:
        for b in "BCD":
            effects[f"(A3-A1)-({b}3-{b}1)"] = effects["A3-A1"] - effects[f"{b}3-{b}1"]
    for name, delta in effects.items():
        contrasts[name] = dict(delta=float(delta.mean()),
            video_bootstrap_95=np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist())
    return {"questions": len(paired), "videos": len(vids), "arms": result, "paired": contrasts}


def encode_video(items, model, processor, sub, *, vision_prompt=None):
    import torch
    from PIL import Image

    first = items[0]
    frames = [Image.open(p).convert("RGB") for p in first["frame_paths"]]
    text = processor.apply_chat_template([{"role": "user", "content": [
        {"type": "video", "video": frames},
        {"type": "text", "text": vision_prompt if vision_prompt is not None else
         base.build_mcqa_prompt(first["question"], first["options"])}]}],
        tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], videos=[frames], padding=True, return_tensors="pt").to(model.device)
    del frames
    grid = inputs["video_grid_thw"]
    px = inputs.pop("pixel_values_videos").to(dtype=torch.bfloat16)
    encoded = (model.get_video_features(px, grid) if hasattr(model, "get_video_features")
               else sub["visual"](px, grid_thw=grid))
    features = base._unwrap_visual_features(encoded).to(
        device=model.device, dtype=torch.bfloat16)
    del px, encoded
    return features, grid, inputs.get("second_per_grid_ts")


def evaluate_video(items, model, processor, sub, tid, option_ids, audit_path, run43=False):
    import torch

    first = items[0]
    features, grid, seconds = encode_video(items, model, processor, sub)
    n = len(features)
    budgets = {"A": (np.arange(n), features)}
    for prefix in ("BCD" if run43 else "B"):
        cap = BUDGETS[prefix]
        indices, merged = base._run_candidate_selection_and_merge(
            vis_feats=features, timestamps=base._build_timestamps_from_grid(n, grid),
            spatial_hw=base._infer_post_merge_hw(n, grid), num_tgrids=int(grid[0, 0].item()), cap=cap)
        if len(indices) != cap or len(np.unique(indices)) != cap:
            raise ValueError("Unexpected candidate token count")
        budgets[prefix] = indices, merged
    for item in items:
        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            shift = perm["shift"]
            ids = base._build_prompt_ids_from_video_meta(
                processor=processor, tokenizer=processor.tokenizer, video_tid=tid,
                prompt_text=base.build_mcqa_prompt(item["question"], perm["options"]),
                total_vis=n, device=model.device)
            pos = base._compute_video_rope_position_ids(
                sub["get_rope_index"], input_ids=ids, attention_mask=torch.ones_like(ids),
                video_grid_thw=grid, second_per_grid_ts=seconds,
                mm_token_type_ids=base._video_type_ids(ids, tid))
            raw = pos.detach().cpu().numpy()
            visual = (ids[0] == tid).cpu().numpy()
            slots = np.flatnonzero(visual)
            if len(slots) != n:
                raise ValueError("Prompt and visual feature count differ")
            if run43 and int(ids[0, slots[-1] + 1].item()) != processor.tokenizer.convert_tokens_to_ids("<|vision_end|>"):
                raise ValueError("Missing vision_end at post-video boundary")
            if item is first and shift == 0:
                np.savez_compressed(audit_path, original_positions=raw, video_slots=slots,
                                    kept_indices=np.sort(budgets["B"][0]), grid=grid.cpu().numpy(),
                                    **{b: np.sort(budgets[b][0]) for b in ("CD" if run43 else "")})
            for prefix, (kept, feats) in budgets.items():
                keep = ~visual
                keep[slots[kept]] = True
                mask = torch.as_tensor(keep, device=ids.device)
                variants = (scan_variants(raw, visual, keep, prefix) if run43
                            else position_variants(raw, visual, keep))
                for i, variant in variants:
                    logits, ms = base._run_lm_prefill_with_vis_embeds(
                        submods=sub, input_ids=ids, video_tid=tid, vis_embeds=feats,
                        keep_mask=mask, position_ids=torch.as_tensor(variant, device=pos.device),
                        compact_pos=False, option_token_ids=option_ids)
                    arm = prefix + str(i)
                    t = variant[0, 0, visual & keep]
                    row = base._score_logits_record(logits, perm["answer"], experiment="run43" if run43 else "run42", arm=arm,
                        item=item, extra=dict(shift=shift, original_answer=item["answer"], kept_vis=len(kept),
                        index_sha256=digest(np.sort(kept)), position_sha256=digest(variant[:, :, keep]),
                        time_range=[int(t.min()), int(t.max())], unique_time=len(np.unique(t)),
                        post_start=variant[:, 0, slots[-1]+1].tolist(),
                        suffix_start=variant[:, 0, slots[-1]+2].tolist(), prefill_ms=ms))
                    if row["non_finite_logits"]:
                        raise ValueError("Non-finite logits")
                    row["original_pred"] = LETTERS[(LETTERS.index(row["pred"]) - shift) % 4]
                    yield row


def main():
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run43", action="store_true")
    args = parser.parse_args()
    arms = RUN43_ARMS if args.run43 else ARMS
    groups = load_dev32(args.manifest)
    refs = references()
    keys = {(v, x["question_id"]): x["answer"] for v, items in groups.items() for x in items}
    for ref in refs.values():
        if keys != {k: x["answer"] for k, x in ref.items()}:
            raise ValueError("Question IDs or answers do not match the dev32 archive")
    for v, items in groups.items():
        for x in items:
            k = v, x["question_id"]
            x["quadrant"] = f"f{int(refs['A1'][k]['correct'])}_c{int(refs['B1'][k]['correct'])}"
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(commit=base._git_head_short(base.REPO_ROOT), model=args.model_name,
                manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                transformers=str(transformers.__version__), torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(), dtype="bfloat16", attention="sdpa")
    if args.run43:
        meta["arms"] = arms
        if meta["manifest_sha256"] != "c2b2bedc4ae9e17e65db36066e99688f8af88ae3f87d5f84d83b543a3a4174cd":
            raise ValueError("Run 43 needs the same dev32 manifest as Run 42")
    config = out / "run.json"
    if config.exists() and json.loads(config.read_text()) != meta:
        raise ValueError("Run configuration changed. Use a fresh OUT_DIR.")
    config.write_text(json.dumps(meta, indent=2))
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa").eval()
    sub = base._resolve_qwen_vl_submodules(model)
    tid = int(model.config.video_token_id)
    options = {a: int(processor.tokenizer.encode(a, add_special_tokens=False)[-1]) for a in LETTERS}
    rows = []
    with torch.inference_mode():
        for i, vid in enumerate(sorted(groups), 1):
            path = out / f"video_{i:02d}.jsonl"
            if path.exists():
                batch = list(map(json.loads, path.read_text().splitlines()))
            else:
                batch = list(evaluate_video(groups[vid], model, processor, sub, tid, options,
                                            path.with_suffix(".npz"), args.run43))
            summarize(batch, [k for k in keys if k[0] == vid], args.run43)
            if not path.exists():
                temp = path.with_suffix(".tmp")
                temp.write_text("".join(json.dumps(x) + "\n" for x in batch))
                temp.replace(path)
            rows.extend(batch)
            print(f"[{i}/32] {vid} | {len(rows)}/{len(keys)*4*len(arms)}", flush=True)
    report = summarize(rows, keys, args.run43)
    report["reference_differences"] = []
    for x in rows:
        if x["shift"] == 0 and x["arm"] in refs:
            old = refs[x["arm"]][x["video_id"], x["question_id"]]
            if x["option_logits"] != old["option_logits"]:
                report["reference_differences"].append([x["arm"], x["video_id"], x["question_id"],
                                                       old["pred"], x["pred"]])
    for g in sorted({x["quadrant"] for x in rows}):
        report[g] = {a: sum(x["correct"] for x in rows if x["quadrant"] == g and
                            x["arm"] == a and x["shift"] == 0) for a in arms}
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
