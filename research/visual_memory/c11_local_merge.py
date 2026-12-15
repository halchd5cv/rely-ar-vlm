"""C11: frozen E11m indices, direct retention vs within-grid merging on video 883."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.visual_memory.a1_oracle_headroom import DEV32_MANIFEST_SHA256, apply_teacher_positions
from research.visual_memory.eval_position_controls import LETTERS, ROOT, base, encode_video, load_dev32

VIDEO = "2LDriAWltwM"
TARGET = "883-1"
MODES = ("orig", "T33")
REGIONS = [f"region{i}" for i in range(5)]
REFERENCE = ROOT / "cycle2_evidence_dev3_run44_e11m/results/video_03.npz"
REF_HASH = "fe297dd29578fc9da125cf272ec6384d36d42ad62287fdf156df6f9a53e5d29d"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def frozen_indices():
    if sha(REFERENCE.read_bytes()) != REF_HASH:
        raise ValueError("Expected original E11m video_03.npz")
    with np.load(REFERENCE) as z:
        idx = {"base": z["3800"], "outside": z["outside0"], **{k: z[k] for k in REGIONS}}
        for i in range(1, 5):
            np.testing.assert_array_equal(z[f"outside{i}"], idx["outside"])
        grid = z["grid"]
    removed = np.setdiff1d(idx["base"], idx["outside"])
    control = np.setdiff1d(idx["outside"], idx["base"])
    if len(removed) != 16:
        raise ValueError("Expected 16 replacements")
    for name, slots in idx.items():
        if len(slots) != 3800 or slots[0] < 0 or slots[-1] >= 15360 or np.any(np.diff(slots) <= 0):
            raise ValueError(name)
        if name != "base":
            np.testing.assert_array_equal(np.setdiff1d(idx["base"], slots), removed)
            np.testing.assert_array_equal(np.setdiff1d(slots, idx["base"]) // 60, control // 60)
    return grid, idx


def banks(feats, idx):
    import torch
    # Recompute pooling from the same unmodified tensor for every index set.
    result = {"full": (np.arange(len(feats)), feats)}
    for name, slots in idx.items():
        ids = torch.as_tensor(slots, device=feats.device, dtype=torch.long)
        pooled, _, _ = base.merge_dropped_into_kept_intra_tgrid_torch(
            feats, ids, 256, merge_threshold=0.5)
        result[name+"_raw"] = slots, feats[ids]
        result[name+"_merge"] = slots, pooled.to(feats.dtype)
    return result


def summarize(rows):
    # Only held rotations contribute. Margin = correct logit minus best distractor.
    by_key = {(r["question"], r["mode"], r["arm"], r["shift"]): r for r in rows}
    if len(by_key) != len(rows):
        raise ValueError("Duplicate score")
    def scores(q, mode, arm):
        rr = [by_key[q, mode, arm, shift] for shift in (1, 2, 3)]
        return np.array([[r["correct"], r["margin"]] for r in rr], dtype=float)

    anchor = {}
    for mode in MODES:
        full = scores(TARGET, mode, "full")
        cand = scores(TARGET, mode, "base_merge")
        anchor[mode] = dict(full_correct=int(full[:, 0].sum()), cand_correct=int(cand[:, 0].sum()),
                            reproduced=bool(np.all(full[:, 0] == 1) and np.all(cand[:, 0] == 0)))
    if not all(a["reproduced"] for a in anchor.values()):
        return dict(status="anchor_mismatch", anchor=anchor)

    effects = {}
    for mode in MODES:
        for kind in ("raw", "merge"):
            selected = np.stack([scores(TARGET, mode, k+"_"+kind) for k in REGIONS])
            for ref in ("base", "outside"):
                delta = selected - scores(TARGET, mode, ref+"_"+kind)
                # Mean paired accuracy and margin gains must stay positive without each seed.
                loo = np.stack([np.delete(delta, i, axis=0).mean((0, 1)) for i in range(5)])
                effects[f"{mode}_{kind}_vs_{ref}"] = dict(
                    delta_pp=100*delta[:, :, 0].mean(), delta_margin=delta[:, :, 1].mean(),
                    loo_min_pp=100*loo[:, 0].min(), loo_min_margin=loo[:, 1].min(),
                    passed=bool((loo > 0).all()))
    passed = {kind: all(v["passed"] for k, v in effects.items() if f"_{kind}_" in k)
              for kind in ("raw", "merge")}
    comparisons = []
    for q in ("883-1", "883-2", "883-3"):
        for mode in MODES:
            for group in ("base", "outside", *REGIONS):
                for kind in ("raw", "merge"):
                    arm = group+"_"+kind
                    ref = scores(q, mode, "base_"+kind)
                    x = scores(q, mode, arm)
                    diff = x[:, 0] - ref[:, 0]
                    raw = scores(q, mode, group+"_raw")
                    merge_change = x[:, 0] - raw[:, 0]
                    comparisons.append(dict(question=q, mode=mode, arm=arm, correct=int(x[:, 0].sum()),
                                            fixes=int((diff > 0).sum()), harms=int((diff < 0).sum()),
                                            margin=x[:, 1].mean(),
                                            vs_raw_fixes=int((merge_change > 0).sum()),
                                            vs_raw_harms=int((merge_change < 0).sum()),
                                            vs_raw_margin=(x-raw)[:, 1].mean()))
    return dict(status="complete", anchor=anchor, region_gate=passed, effects=effects,
                held_comparisons=comparisons)


def evaluate(items, model, processor, sub, option_ids, out):
    import torch
    expected, idx = frozen_indices()
    feats, grid, seconds = encode_video(items, model, processor, sub)
    np.testing.assert_array_equal(grid.cpu().numpy(), expected)
    if len(feats) != 15360:
        raise ValueError("Unexpected feature count")
    arms = banks(feats, idx)
    hashes = {k: sha(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()) for k, (_, x) in arms.items()}
    np.savez_compressed(out / "indices.npz", grid=expected, **idx)
    (out / "feature_hashes.json").write_text(json.dumps(hashes, indent=2))
    tid = int(model.config.video_token_id)
    rows = []
    with (out / "predictions.jsonl").open("w") as log:
        # Check full vs frozen candidate first, then reuse these scores.
        for stage, item in enumerate([items[0], *items]):
            q = item["question_id"]
            for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
                shift = int(perm["shift"])
                ids = base._build_prompt_ids_from_video_meta(
                    processor=processor, tokenizer=processor.tokenizer, video_tid=tid,
                    prompt_text=base.build_mcqa_prompt(item["question"], perm["options"]),
                    total_vis=len(feats), device=feats.device)
                raw = base._compute_video_rope_position_ids(
                    sub["get_rope_index"], input_ids=ids, attention_mask=torch.ones_like(ids),
                    video_grid_thw=grid, second_per_grid_ts=seconds,
                    mm_token_type_ids=base._video_type_ids(ids, tid)).cpu().numpy()
                visual = (ids[0] == tid).cpu().numpy()
                slots = np.flatnonzero(visual)
                if len(slots) != len(feats):
                    raise ValueError("Video token mismatch")
                for mode in MODES:
                    pos = apply_teacher_positions(raw, visual, mode)
                    for arm, (indices, features) in arms.items():
                        if q == TARGET and (stage == 0) != (arm in ("full", "base_merge")):
                            continue
                        keep = ~visual
                        keep[slots[indices]] = True
                        packed = ids[:, torch.as_tensor(keep, device=ids.device)]
                        positions = pos[:, :, keep]
                        logits, ms = base._run_lm_prefill_with_vis_embeds(
                            submods=sub, input_ids=packed, video_tid=tid, vis_embeds=features,
                            keep_mask=torch.ones_like(packed[0], dtype=torch.bool),
                            position_ids=torch.as_tensor(positions, device=ids.device),
                            compact_pos=False, option_token_ids=option_ids)
                        values = np.array([logits[k] for k in LETTERS], dtype=float)
                        gt = (LETTERS.index(item["answer"]) + shift) % 4
                        row = dict(question=q, mode=mode, shift=shift, arm=arm, answer=item["answer"],
                                   pred=LETTERS[(int(values.argmax())-shift) % 4], logits=values.tolist(),
                                   correct=int(values.argmax() == gt), prefill_ms=float(ms),
                                   margin=float(values[gt]-np.delete(values, gt).max()),
                                   position_hash=sha(positions.tobytes()))
                        log.write(json.dumps(row, allow_nan=False)+"\n")
                        rows.append(row)
                log.flush()
                print(q, shift, len(rows), "scores", flush=True)
            if stage == 0:
                if any(r["correct"] != (r["arm"] == "full") for r in rows if r["shift"]):
                    break
    if len(rows) not in (16, 360):
        raise ValueError("Incomplete run")
    return summarize(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if sha(args.manifest.read_bytes()) != DEV32_MANIFEST_SHA256:
        raise ValueError("Expected frozen dev32 512f manifest")
    items = sorted(load_dev32(args.manifest)[VIDEO], key=lambda x: x["question_id"])
    if [(r["question_id"], r["answer"]) for r in items] != [("883-1","A"), ("883-2","D"), ("883-3","B")]:
        raise ValueError("Unexpected 883 question IDs")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(commit=base._git_head_short(base.REPO_ROOT), model=args.model_name, video=VIDEO,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), attention="sdpa",
                transformers=transformers.__version__, manifest_sha256=DEV32_MANIFEST_SHA256,
                reference_sha256=REF_HASH, precision="bfloat16", merge_threshold=0.5)
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa").eval()
    sub = base._resolve_qwen_vl_submodules(model)
    options = {k: int(processor.tokenizer.encode(k, add_special_tokens=False)[-1]) for k in LETTERS}
    with torch.inference_mode():
        summary = evaluate(items, model, processor, sub, options, out)
    summary["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "held_comparisons"}))


if __name__ == "__main__":
    main()
