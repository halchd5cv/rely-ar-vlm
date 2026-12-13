"""Run 44: suffix axes, held-out transfer, and annotated evidence replacement."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.visual_memory.eval_position_controls import (
    ROOT, LETTERS, base, digest, encode_video, load_dev32, summarize,
)
from research.visual_memory.spatial_coverage import coverage_report, coverage_swaps, RANDOM_ARMS
from research.visual_memory import replaceability
from research.visual_memory import donor_controls
from research.visual_memory import temporal_localization as temporal
from research.visual_memory import replay_title, title_controls, run53, run54, run55

TARGETS = {"883-1": "2LDriAWltwM", "700-2": "1NYQf_OXDqI", "779-2": "1wzgMHrkrys"}
AXES = {"orig": (), "T": (0,), "H": (1,), "W": (2,), "HW": (1, 2), "THW": (0, 1, 2)}
RANDOM = RANDOM_ARMS
MATCHED = [(f"region{i}", f"outside{i}") for i in range(5)]
LOCALIZATION = ("e14", "e15", "e16", "e17")
RUNS = {stage: module for module in (run53, run54) for stage in module.CASES}
EVIDENCE = ("e11", "e11m", "e12", "e13", *LOCALIZATION, *replay_title.STAGES, *RUNS, *run55.ARMS)
HISTORY = ROOT.parents[1] / "data/manifests/excluded_history_videos.jsonl"
BLIND = ROOT / "blind_long_512f_run39/manifests/videomme_blind_long_512f_run39.jsonl"


def positions(pos, visual, stage):
    # Preserve vision_end. Text starts one position after this marker.
    end = np.flatnonzero(visual)[-1] + 1
    if pos.shape != (3, 1, len(visual)) or end + 1 >= len(visual):
        raise ValueError("Unexpected mRoPE geometry")
    if stage in EVIDENCE:
        return {"orig": pos}
    adaptive = int(pos[0, 0, visual].max()) + 1 - int(pos[0, 0, end])
    if stage == "e10" and adaptive in (0, 33):
        raise ValueError("Adaptive arm duplicates baseline or +33; use another frame count")
    conditions = AXES if stage == "e9" else {"orig": (), "THW": (0, 1, 2), "adaptive": (0, 1, 2)}
    result = {}
    for arm, axes in conditions.items():
        variant = pos.copy()
        for axis in axes:
            variant[axis, 0, end+1:] += adaptive if arm == "adaptive" else 33
        result[arm] = variant
    if len({digest(v) for v in result.values()}) != len(result):
        raise ValueError("Duplicate positions")
    return result


def heldout(manifest, history=HISTORY, blind=BLIND):
    excluded = {json.loads(line)["video_id"] for path in (history, blind)
                for line in path.read_text(encoding="utf8").splitlines() if line.strip()}
    items = base.validate_manifest_items([json.loads(s) for s in manifest.read_text(encoding="utf8").splitlines()
                                          if s.strip()], require_frames=True)
    groups = defaultdict(list)
    for item in items:
        vid = item["video_id"]
        if vid in excluded:
            raise ValueError(f"Historical video excluded: {vid}")
        groups[vid].append(item)
    for vid, items in groups.items():
        if len(items) != 3 or any(x["frame_paths"] != items[0]["frame_paths"] for x in items):
            raise ValueError(f"Incomplete or inconsistent held-out video {vid}")
    return groups


def evidence_indices(regions, hw, grids=256):
    """Zero-based inclusive frame interval and normalized xyxy; select overlapping cells."""
    h, w = hw
    cells = set()
    for first, last, x0, y0, x1, y1 in regions:
        if not (isinstance(first, int) and isinstance(last, int) and 0 <= first <= last < grids*2
                and 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Expected [first,last,x0,y0,x1,y1] in sampled-frame coordinates")
        for t in range(first//2, last//2+1):
            for y in range(int(y0*h), int(np.ceil(y1*h))):
                for x in range(int(x0*w), int(np.ceil(x1*w))):
                    cells.add((t*h + y)*w + x)
    if not cells:
        raise ValueError("Annotate at least one region per question before E11")
    return np.array(sorted(cells))


def replacements(kept, evidence, n):
    missing = np.setdiff1d(evidence, kept)
    pool = np.setdiff1d(kept, evidence)
    other = np.setdiff1d(np.arange(n), np.union1d(kept, evidence))
    count = len(missing)
    if not count or count > min(len(pool), len(other)):
        raise ValueError(f"Need a feasible nonzero evidence replacement count, got {count}")
    removed = np.random.default_rng(42).choice(pool, count, replace=False)
    common = np.setdiff1d(kept, removed)
    result = {"restore": np.union1d(common, missing)}
    for seed, arm in enumerate(RANDOM):
        extra = np.random.default_rng(seed).choice(other, count, replace=False)
        result[arm] = np.union1d(common, extra)
    return result


def matched_replacements(kept, larger, evidence, area):
    """Pair D-only cells inside/outside the annotation within each temporal grid."""
    available = np.setdiff1d(larger, kept)
    inside = np.intersect1d(available, evidence)
    outside = np.setdiff1d(available, evidence)
    groups = []
    for t in np.unique(inside // area):
        a, b = inside[inside // area == t], outside[outside // area == t]
        count = min(len(a), len(b))
        if count:
            groups.append((a, b, count))
    total = sum(k for _, _, k in groups)
    pool = np.setdiff1d(kept, np.union1d(larger, evidence))
    if not 0 < total <= len(pool):
        raise ValueError(f"Infeasible matched replacement count: {total}")
    common = np.setdiff1d(kept, np.random.default_rng(42).choice(pool, total, replace=False))
    result = {}
    for seed, pair in enumerate(MATCHED):
        rng = np.random.default_rng(seed)
        for side, arm in enumerate(pair):
            extra = np.concatenate([rng.choice(g[side], g[2], replace=False) for g in groups])
            result[arm] = np.union1d(common, extra)
    return result


def prepare_annotations(groups, out):
    from PIL import Image, ImageDraw
    template = {}
    for vid, items in groups.items():
        item = items[0]
        qid = item["question_id"]
        template[qid] = []
        (out / f"{qid}.txt").write_text(item["question"] + "\n" + "\n".join(item["options"]), encoding="utf8")
        for start in range(0, 512, 64):
            sheet = Image.new("RGB", (8*200, 8*144))
            draw = ImageDraw.Draw(sheet)
            for i in range(64):
                x, y = i%8*200, i//8*144
                with Image.open(item["frame_paths"][start+i]) as im:
                    sheet.paste(im.resize((200, 120)), (x, y))
                draw.text((x, y+122), str(start+i), fill="white")
            sheet.save(out / f"{qid}_{start:03}.jpg", quality=90)
    if not (out / "regions.json").exists():
        (out / "regions.json").write_text(json.dumps(template, indent=2))


def evaluate(items, model, processor, sub, stage, regions, option_ids, audit):
    import torch
    feats, grid, seconds = encode_video(items, model, processor, sub)
    n, grids = len(feats), int(grid[0, 0].item())
    tid = int(model.config.video_token_id)
    hw = base._infer_post_merge_hw(n, grid)
    banks = {"full": (np.arange(n), feats)}
    if stage != "e10":
        cap = 3800 if stage in EVIDENCE else 7680
        kept, merged = base._run_candidate_selection_and_merge(
            vis_feats=feats, timestamps=base._build_timestamps_from_grid(n, grid),
            spatial_hw=hw, num_tgrids=grids, cap=cap)
        if len(np.unique(kept)) != cap:
            raise ValueError("Budget mismatch")
        banks[str(cap)] = (kept, merged)
    if stage in EVIDENCE:
        if grids != 256 or hw is None:
            raise ValueError("Expected 512 sampled frames paired into 256 grids")
        if stage in ("e11", "e11m"):
            evidence = evidence_indices(regions[items[0]["question_id"]], hw)
        if stage in run55.ARMS:
            banks, details = run55.prepare(stage, kept, merged, hw, items[0]["video_id"])
            swaps = {}
        elif stage in ("e21", "e23"):
            if tuple(hw) != (5, 10):
                raise ValueError("Expected 776-3 grid")
            banks, details = RUNS[stage].score_banks(items, model, processor, sub, banks, grid, encode_video, base, audit.parent)
            swaps = {}
        elif stage in replay_title.STAGES or stage in ("e20", "e22"):
            if tuple(hw) != (6, 10):
                raise ValueError("Expected 646-3 grid")
            if stage == "e17r":
                banks, details = replay_title.replay(kept, merged)
            else:
                banks, details = replay_title.occlude(items, model, processor, sub, kept, merged,
                                                      encode_video, base, audit.parent, "e20" if stage == "e22" else stage)
            swaps = {}
        elif stage == "e17":
            del banks["full"]
            edits, details = donor_controls.prepare(kept, merged, hw)
            swaps = {}
        elif stage in ("e13", *LOCALIZATION):
            del banks["full"]
            idx = torch.as_tensor(kept, device=merged.device, dtype=torch.long)
            edits, details = replaceability.interventions(
                kept, merged[idx].float().cpu().numpy(), hw[0]*hw[1])
            for arm, (slots, values) in edits.items():
                if stage in LOCALIZATION and arm not in temporal.ANCHORS:
                    continue
                if stage in ("e15", "e16"):
                    slots, values = temporal.restrict_to_parent(slots, values, hw)
                    if stage == "e16":
                        window = slots // (4 * hw[0] * hw[1]) == 36  # sampled frames 288–295
                        slots, values = slots[window], values[window]
                ids = torch.as_tensor(slots, device=merged.device, dtype=torch.long)
                changed = merged.clone()
                changed[ids] = torch.as_tensor(values, device=merged.device, dtype=merged.dtype)
                x, y = merged[ids].float(), changed[ids].float()
                details[arm + "_slots"] = slots
                details[arm + "_relative"] = ((y-x).norm(dim=1) / x.norm(dim=1)).cpu().numpy()
                banks[arm] = kept, changed
            swaps = {}
        elif stage in ("e11m", "e12"):
            larger, merged_large = base._run_candidate_selection_and_merge(
                vis_feats=feats, timestamps=base._build_timestamps_from_grid(n, grid),
                spatial_hw=hw, num_tgrids=grids, cap=7680)
            if len(np.unique(larger)) != 7680:
                raise ValueError("Budget mismatch")
            banks["7680"] = larger, merged_large
            if stage == "e12":
                swaps = coverage_swaps(kept, larger, hw)
            else:
                swaps = matched_replacements(kept, larger, evidence, hw[0]*hw[1])
        else:
            banks["hard"] = (kept, feats)
            swaps = replacements(kept, evidence, n)
        for arm, idx in swaps.items():
            kt = torch.as_tensor(idx, device=feats.device, dtype=torch.long)
            pooled, _, _ = base.merge_dropped_into_kept_intra_tgrid_torch(feats, kt, grids, merge_threshold=0.5)
            restored = feats.clone()
            restored[kt] = pooled.to(feats.dtype)
            banks[arm] = idx, restored
    for item in items:
        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            ids = base._build_prompt_ids_from_video_meta(
                processor=processor, tokenizer=processor.tokenizer, video_tid=tid,
                prompt_text=base.build_mcqa_prompt(item["question"], perm["options"]),
                total_vis=n, device=model.device)
            raw = base._compute_video_rope_position_ids(
                sub["get_rope_index"], input_ids=ids, attention_mask=torch.ones_like(ids),
                video_grid_thw=grid, second_per_grid_ts=seconds,
                mm_token_type_ids=base._video_type_ids(ids, tid)).cpu().numpy()
            visual = (ids[0] == tid).cpu().numpy()
            slots = np.flatnonzero(visual)
            end = slots[-1]+1
            if len(slots) != n or ids[0, end].item() != processor.tokenizer.convert_tokens_to_ids("<|vision_end|>"):
                raise ValueError("Video boundary mismatch")
            variants = positions(raw, visual, stage)
            if stage in run55.ARMS:
                key = f'{item["question_id"]}_{perm["shift"]}'
                details["positions_"+key] = raw
                details["slots_"+key] = slots
            elif item is items[0] and perm["shift"] == 0:
                np.savez_compressed(audit, positions=raw, slots=slots, grid=grid.cpu().numpy(),
                                    **(details if stage in ("e13", *LOCALIZATION, *replay_title.STAGES, *RUNS) else {}),
                                    **{k: np.sort(v[0]) for k, v in banks.items()})
            if stage in ("e20", "e22"):
                inputs = RUNS[stage].title_variants(banks)
            elif stage == "e19":
                inputs = title_controls.variants(banks)
            elif stage == "e17":
                inputs = donor_controls.variants(kept, merged, edits)
            elif stage == "e16":
                inputs = temporal.subset_variants(banks, details)
            elif stage in LOCALIZATION:
                inputs = temporal.variants(banks, details, hw[0]*hw[1], fine=stage == "e15")
            else:
                inputs = banks.items()
            for name, (idx, features) in inputs:
                keep = ~visual
                keep[slots[idx]] = True
                mask = torch.as_tensor(keep, device=ids.device)
                for label, pos in variants.items():
                    logits, ms = base._run_lm_prefill_with_vis_embeds(
                        submods=sub, input_ids=ids, video_tid=tid, vis_embeds=features, keep_mask=mask,
                        position_ids=torch.as_tensor(pos, device=ids.device), compact_pos=False,
                        option_token_ids=option_ids)
                    arm = name if stage in EVIDENCE else name + "_" + label
                    row = base._score_logits_record(logits, perm["answer"], experiment=stage, arm=arm, item=item,
                        extra=dict(shift=perm["shift"], original_answer=item["answer"], kept_vis=len(idx),
                                   index_sha256=digest(np.sort(idx)), position_sha256=digest(pos[:, :, keep]),
                                   time_max=int(pos[0, 0, visual].max()), marker=pos[:, 0, end].tolist(),
                                   suffix=pos[:, 0, end+1].tolist(), prefill_ms=ms))
                    if row["non_finite_logits"]:
                        raise ValueError("Nonfinite logits")
                    row["original_pred"] = LETTERS[(LETTERS.index(row["pred"])-perm["shift"])%4]
                    yield row
    if stage in run55.ARMS:
        np.savez_compressed(audit, grid=grid.cpu().numpy(), **details,
                            **{k: v[0] for k, v in banks.items()})


def matched_scores(rows):
    cases = {}
    for q in TARGETS:
        case = [x for x in rows if x["question_id"] == q]
        scores = {}
        for metric in ("correct", "gt_margin"):
            means = {arm: float(np.mean([x[metric] for x in case if x["arm"] == arm]))
                     for arm in sorted({x["arm"] for x in case})}
            means["region"] = float(np.mean([means[a] for a, _ in MATCHED]))
            means["outside"] = float(np.mean([means[b] for _, b in MATCHED]))
            means["region_minus_outside"] = means["region"] - means["outside"]
            means["region_minus_3800"] = means["region"] - means["3800"]
            scores[metric] = means
        cases[q] = scores
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["e9", "e10", "preview", *EVIDENCE])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--regions", type=Path)
    args = parser.parse_args()
    stage, out = args.stage, args.out_dir
    groups = heldout(args.manifest) if stage == "e10" else load_dev32(args.manifest)
    out.mkdir(parents=True, exist_ok=True)
    regions = {}
    if stage in run55.ARMS:
        groups = run55.select(groups, stage)
        arms, pairs = run55.ARMS[stage], []
    elif stage in replay_title.STAGES or stage in RUNS:
        video, question = RUNS[stage].CASES[stage] if stage in RUNS else ("5iA7wZfxglE", "646-3")
        case = [x for x in groups[video] if x["question_id"] == question]
        if len(case) != 1:
            raise ValueError(f"Missing {question}")
        groups = {video: case}
        arms = RUNS[stage].ARMS[stage] if stage in RUNS else replay_title.STAGES[stage]
        pairs = []
    elif stage in LOCALIZATION:
        refs = {"e14": temporal.REFERENCES, "e15": temporal.FINE_REFERENCE,
                "e16": temporal.SLOT_REFERENCE, "e17": {"646-3"}}[stage]
        groups = {v: [x for x in items if x["question_id"] in refs]
                  for v, items in groups.items()}
        groups = {v: items for v, items in groups.items() if items}
        if len(groups) != len(refs) or any(len(items) != 1 for items in groups.values()):
            raise ValueError("Missing localization cases")
        arms = {"e16": temporal.SUBSET_ARMS, "e17": donor_controls.ARMS}.get(stage, temporal.ARMS)
        pairs = []
    elif stage in ("e12", "e13"):
        groups = {v: items for v, items in groups.items() if v not in TARGETS.values()}
        if len(groups) != 29:
            raise ValueError("Expected 29 development videos after excluding E11")
        arms = replaceability.ARMS if stage == "e13" else ["full", "3800", "7680", "coverage", *RANDOM]
        pairs = []
    elif stage in ("preview", *EVIDENCE):
        groups = {v: [x for x in groups[v] if x["question_id"] == q] for q, v in TARGETS.items()}
        if any(len(items) != 1 for items in groups.values()):
            raise ValueError("Missing E11 target")
        if stage == "preview":
            prepare_annotations(groups, out)
            return
        regions = json.loads(args.regions.read_text(encoding="utf-8-sig"))
        for qid in TARGETS:
            evidence_indices(regions[qid], (1, 1))
        if stage == "e11m":
            arms = ["full", "3800", "7680", *(a for pair in MATCHED for a in pair)]
            pairs = []
        else:
            arms = ["full", "3800", "hard", "restore", *RANDOM]
            pairs = [(a, "3800") for a in arms if a != "3800"]
    elif stage == "e9":
        arms = [b + "_" + label for b in ("full", "7680") for label in AXES]
        pairs = [(a, a.split("_")[0]+"_orig") for a in arms if not a.endswith("_orig")]
        pairs += [(b+"_THW", b+"_"+axis) for b in ("full", "7680") for axis in ("T", "HW")]
    else:
        arms = ["full_orig", "full_THW", "full_adaptive"]
        pairs = [(arms[1], arms[0]), (arms[2], arms[0]), (arms[2], arms[1])]
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    keys = [(v, x["question_id"]) for v, items in groups.items() for x in items]
    meta = dict(stage=stage, commit=base._git_head_short(base.REPO_ROOT), model=args.model_name,
                manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                transformers=str(transformers.__version__), torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(), regions=regions, arms=arms)
    if stage != "e10" and meta["manifest_sha256"] != "c2b2bedc4ae9e17e65db36066e99688f8af88ae3f87d5f84d83b543a3a4174cd":
        raise ValueError("Expected Run 42 dev32 manifest")
    config = out / "run.json"
    if stage in replay_title.STAGES or stage in RUNS or stage in run55.ARMS:
        meta.update(replay_title.provenance())
        if stage in RUNS:
            meta["source_sha256"]["run53.py"] = hashlib.sha256(Path(run53.__file__).read_bytes()).hexdigest()
        if stage in run54.CASES:
            for name in ("run54.py", "run_probes.py"):
                meta["source_sha256"][name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        if stage in run55.ARMS:
            for name in ("run55.py", "run_probes.py"):
                meta["source_sha256"][name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    if stage in ("e12", "e13", *LOCALIZATION):
        helper = "spatial_coverage.py" if stage == "e12" else "replaceability.py"
        meta["source_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (Path(__file__), Path(__file__).with_name(helper))}
        if stage in LOCALIZATION:
            p = Path(donor_controls.__file__ if stage == "e17" else temporal.__file__)
            meta["source_sha256"][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    if config.exists() and json.loads(config.read_text()) != meta:
        raise ValueError("Changed configuration; use a fresh output directory")
    config.write_text(json.dumps(meta, indent=2))
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa").eval()
    sub = base._resolve_qwen_vl_submodules(model)
    opts = {a: int(processor.tokenizer.encode(a, add_special_tokens=False)[-1]) for a in LETTERS}
    rows = []
    with torch.inference_mode():
        for i, vid in enumerate(sorted(groups), 1):
            path = out / f"video_{i:02d}.jsonl"
            if path.exists():
                batch = list(map(json.loads, path.read_text().splitlines()))
            else:
                batch = list(evaluate(groups[vid], model, processor, sub, stage, regions, opts, path.with_suffix(".npz")))
            summarize(batch, [k for k in keys if k[0] == vid], arms=arms, comparisons=[])
            if stage in run55.ARMS:
                run55.verify(batch, stage, path.with_suffix(".npz"))
            if stage == "e17":
                donor_controls.verify(batch)
            elif stage in LOCALIZATION:
                temporal.verify_anchors(batch, fine=stage == "e15", subsets=stage == "e16")
            if stage == "e15":
                with np.load(path.with_suffix(".npz")) as details:
                    temporal.export_review(groups[vid][0]["frame_paths"], details, out)
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(x)+"\n" for x in batch))
                tmp.replace(path)
            rows.extend(batch)
            print(f"[{i}/{len(groups)}] {vid} {len(rows)}/{len(keys)*len(arms)*4}", flush=True)
    report = summarize(rows, keys, arms=arms, comparisons=pairs)
    if stage in run55.ARMS:
        report[stage] = run55.analyze(rows, stage)
    if stage in RUNS:
        report[stage] = RUNS[stage].analyze(rows, stage)
    if stage in replay_title.STAGES:
        report[stage] = replay_title.analyze(rows, stage, out / "video_01.npz")
    if stage == "e17":
        report["donor_controls"] = donor_controls.report(rows)
    elif stage == "e16":
        report["subsets"] = temporal.subset_report(rows)
    elif stage in LOCALIZATION:
        report["windows"] = temporal.localize(rows, fine=stage == "e15")
    if stage == "e13":
        report["replaceability"] = replaceability.effects(rows)
    if stage == "e12":
        report["coverage"] = coverage_report(rows)
    if stage == "e11m":
        report["cases"] = matched_scores(rows)
    if stage == "e11":
        report["case_accuracy"] = {}
        for _, q in keys:
            scores = {a: float(np.mean([x["correct"] for x in rows if x["question_id"] == q and x["arm"] == a]))
                      for a in arms}
            scores["random_mean"] = float(np.mean([scores[a] for a in RANDOM]))
            report["case_accuracy"][q] = scores
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
