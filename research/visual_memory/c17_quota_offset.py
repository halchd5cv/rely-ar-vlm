"""C17: compare uniform and C16 global-derived quotas with a shared sampler.

Primary endpoint: paired dev24 strict accuracy gap averaged across offsets,
questions and rotations within video. Eight previous cases are descriptive.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from research.visual_memory.c13_evidence_recovery import (
    BASE, DEV32_MANIFEST_SHA256, LETTERS, apply_teacher_positions, base, encode_video,
    load_dev32, segments,
)
from research.visual_memory.c15_budget_allocation import pool
from research.visual_memory import c16_coverage as prev

REFERENCES = prev.REFERENCES
REF = (BASE, "global", "segmented")
PHASES = (1, 2, 3)  # exact quarter-bin offsets
PAIRS = {p: (f"equal_{p}", f"derived_{p}") for p in PHASES}
NEW = tuple(a for pair in PAIRS.values() for a in pair)
ARMS = (*REF, *NEW)
DIGESTS = {
    "068rdc75mHM": "69bfb622fee08dc88f9274673e1c6a8d78788dca00f75d89af9a71ef85be33c7",
    "0bwyCF0HteE": "13eafb54ae32b88ad82c0bb44ec200dafe55ccdf996c5720f34add103c93df24",
    "0eJvnKwGThw": "553dc9091d78f1161e9e02f3473df67a263ad197d706e0f267518149af586ab4",
    "0iED5BojTMI": "fa7fbfd289414a4e1b1487ab8e45e8c4e127b1dc2cc939f739461f8a4409f65a",
    "0k2ey_okQ4E": "c7e5eedbdb11014725031befc060e6d25145f1b6101417a1aadeb62b05865665",
    "0kRsiSdDFYg": "7ec61b67ef6ee60def4cf75e771f272e898aab48eab67f932d0c1a8ba7b083e8",
    "1evyOuQz-jM": "e05dc20ccd5a54d87556081e30a7b1385432d6bcb66879e61ead287714d721ee",
    "1NH5dJ9VRvU": "cb7532283339b0225622d9725495269c91d0f9829e55d41ec25da04ee06b150e",
    "1NYQf_OXDqI": "08bb9b0e940d91eea2217d5189a49121db5367a3c0c1e1297881d6edf6f6f862",
    "1O1TfTrEnss": "11994fa4d857ebb454cb8c24825a3c5c7540dfccc25f625d1d6c59c17a6ac871",
    "1wzgMHrkrys": "d6b2a7b58b4531729ddfbbaeb3d6c8db43cbd3a8fb88fdebc59ac22561c2c51c",
    "25Pt1AZO9EM": "7fd2c76204b95b1f14cf3b7f9df195e55a743037b448c5fd0f969ce5c9b964b6",
    "2LDriAWltwM": "59417406f2f51d5b3dcf491df46f8143f4066aaf3bed7c41060c5c5c85a2599b",
    "3HEYqZgC4ko": "cd721d5821b164dd4ff5ef358421d19e7a103fb44476a2ed7f932dfde0f96edc",
    "3MJNKd10kxM": "91db86f89bbdef8a97571fd5c73c2a456add0d49d9e8e9e83e055ace5bdc986f",
    "4iC9Qi3y9q8": "dedf960621cf438c4c1aa5418afbc5d5f29b4f75e0e2f05e3d57fd2e5f151407",
    "4IenX7OHumk": "bd7ab87c5c67bc289973ab814e361419b01b39fbabe37767f0d34abddf715d8c",
    "5i5Be73ESUc": "05518bb77b9a6bd996724e768b9a3dfa0494108fee7a226ed370571925fcda2d",
    "5iA7wZfxglE": "3e91de948115d2fea417363662396e6bde9d3d0cd44ede66847fbddf6ab5436f",
    "5KlS-p5eYH8": "82f875c61cdf6dc8a3dee14ade263cf5d605a21f123408e21e6bd8489d350f82",
    "5LU_XY0z2ZY": "9d1ca76c7e89bba02ff63ee9650c77fe6053c69b8553a0c8cc211785bfc1c7f4",
    "5WIdIs3A9Ok": "24ceaff98c338964675558af9b92152226482178d2a3a42a35555e6f29cd61dc",
    "5y5_VyEwZhc": "000962444afb4083571441f49dbf1b441fc8308b51fd2aee2d7bd5b69baff491",
    "5Z2_uRf7ckY": "2b59f20c7fb3842aad55198207b356cb23345bc03c962d78004cd96d81d96ba6",
    "6dmTmP4Dsw8": "15cd6c937eaeb39447156b781831eade237750ca1ee0c6813d7430e9d79293c9",
    "6Pt3-NDxzRk": "e2c2b03e2b6fbd2343f2836100ecb8431bb4beda7f7944784bc66d62a52f64d4",
    "74TEQfw6L60": "9e857bbb738cb135fb4241003e9fefbb0ffeadaf585735ecadd2e0064bea45d2",
    "7D-gxaie6UI": "9cb70c0e42de0bff57e922cfaa0484eab63d9fa77b10990865c215c53fc7c4e1",
    "7MFKy7DJsCY": "add44f0263c6d4eccf18485179240fefbb6989e154092cdc6286ba824ea7244a",
    "7tLtu3QT2OI": "b1494843291f9ab3a3aed9682341f9b5c3d141b3ca7ec51cbab76a0e7acd8b58",
    "7TydWUguPRU": "2e0bb4d6f21ba49b9e876a91af6bc4e4f7e59d77ce433632970866627bd4ed0c",
    "8IZvEF4Ui10": "426c734ee33aa11bbb328a542c94cdd7deb766a7b796b02f964d6c7f55629b5c",
}


def signature(case):
    # C16 anchor hashes are comparison-only. No question enters slot selection.
    values = sorted((r["question_id"], r["shift"], r["arm"], r["answer"],
                     r["logits"], r["position_hash"]) for r in case["rows"]
                    if r["arm"] in REF)
    payload = [case["grid"], [case["indices"][a] for a in REF], values]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def sample(seg, anchor, quotas, phase):
    """Inside each residual pool take floor((j+phase/4)*L/k) in original order."""
    if phase not in PHASES or len(quotas) != 8 or sum(quotas) != 1600:
        raise ValueError("Unexpected offset or allocation")
    available = np.ones(len(seg), bool)
    available[anchor] = False
    pieces = [anchor]
    for i, k in enumerate(quotas):
        slots = np.flatnonzero(available & (seg == i))
        if not 0 < k <= len(slots):
            raise ValueError("Insufficient residual slots")
        positions = ((4*np.arange(k) + phase)*len(slots)) // (4*k)
        pieces.append(slots[positions])
    return np.sort(np.concatenate(pieces))


def make_plans(seg, anchor):
    plans = {BASE:anchor}
    for a in ("global", "segmented"):
        plans[a] = prev.extend(seg, anchor, a)
    extra = np.setdiff1d(plans["global"], anchor)
    counts = np.bincount(seg[extra], minlength=8)
    for p, (left, right) in PAIRS.items():
        plans[left] = sample(seg, anchor, [200]*8, p)
        plans[right] = sample(seg, anchor, counts, p)
    return plans


def evaluate(vid, items, model, processor, sub, option_ids):
    import torch

    feats, grid, seconds = encode_video([{"frame_paths": items[0]["frame_paths"]}],
                                      model, processor, sub, vision_prompt="Describe this video.")
    n = len(feats)
    grids = int(grid[0,0])
    seg = segments(n, grids)
    anchor, baseline = prev.write_bank(feats, grid, BASE)
    plans = make_plans(seg, anchor)
    device = feats.device
    tid = int(model.config.video_token_id)
    prompts = {}
    for item in items:
        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            ids = base._build_prompt_ids_from_video_meta(
                processor=processor, tokenizer=processor.tokenizer, video_tid=tid,
                prompt_text=base.build_mcqa_prompt(item["question"], perm["options"]),
                total_vis=n, device=device)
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

    case = dict(video_id=vid, grid=grid.tolist(), rows=rows,
                indices={a:idx.tolist() for a,idx in plans.items()})
    for arm, idx in plans.items():
        features = baseline if arm == BASE else pool(feats, idx, grids)
        for q, shift in prompts:
            score(q, shift, arm, idx, features)
        del features
        if arm == REF[-1] and signature(case) != DIGESTS[vid]:
            raise ValueError(f"{vid}: C16 anchor mismatch")
    return case


def validate(case, vid, items):
    rows = case["rows"]
    if case["video_id"] != vid or signature(case) != DIGESTS[vid]:
        raise ValueError(f"{vid}: C16 anchor mismatch")
    grid = case["grid"]
    seg = segments(int(np.prod(grid))//4, grid[0][0])
    plans = make_plans(seg, np.asarray(case["indices"][BASE]))
    sizes = {a:1900 if a == BASE else 3500 for a in ARMS}
    for a,idx in plans.items():
        if (len(idx) != sizes[a] or np.any(np.diff(idx)<=0)
                or idx.tolist() != case["indices"][a]):
            raise ValueError("Invalid allocation or slot order")
    answers = {str(i["question_id"]): i["answer"] for i in items}
    expected = {(q,s,a) for q in answers for s in range(4) for a in ARMS}
    for r in case["rows"]:
        q, s, a = r["question_id"], r["shift"], r["arm"]
        if (q,s,a) not in expected:
            raise ValueError("Unexpected or duplicated row")
        expected.remove((q,s,a))
        x = np.asarray(r["logits"])
        gt = (LETTERS.index(answers[q]) + s) % 4
        if (x.shape != (4,) or not np.isfinite(x).all() or r["answer"] != answers[q]
                or r["correct"] != int(x.argmax() == gt) or r["pred"] != LETTERS[(int(x.argmax())-s)%4]
                or r["margin"] != x[gt]-np.delete(x,gt).max() or r["tokens"] != sizes[a]):
            raise ValueError("Inconsistent score or token count")
    if expected or len(case["rows"]) != 108:
        raise ValueError("Incomplete C17 video")


def compare(cases, pairs, infer=False):
    gaps, margins = [], []
    wins = losses = left_hits = right_hits = 0
    for case in cases:
        by = {(r["question_id"],r["shift"],r["arm"]):r["margin"] for r in case["rows"]}
        keys = sorted({(q,s) for q,s,a in by})
        x = np.array([by[q,s,a] for a,b in pairs for q,s in keys])
        y = np.array([by[q,s,b] for a,b in pairs for q,s in keys])
        left_hits += int((x>0).sum())
        right_hits += int((y>0).sum())
        wins += int(((x>0)&(y<=0)).sum())
        losses += int(((y>0)&(x<=0)).sum())
        gaps.append(100*((x>0).mean()-(y>0).mean()))
        margins.append(float((x-y).mean()))
    delta = np.array(gaps)
    result = dict(videos=len(cases), trials=len(cases)*12*len(pairs),
                  left_strict=left_hits, right_strict=right_hits, fixed=wins, broken=losses,
                  strict_gap_pp=float(delta.mean()), margin_gap=float(np.mean(margins)),
                  videos_up=int((delta>0).sum()), videos_down=int((delta<0).sum()))
    if infer:
        rng = np.random.default_rng(17)
        draws = rng.choice(delta, size=(10000,len(delta))).mean(1)
        signs = rng.choice([-1,1],size=(100000,len(delta)))
        null = (signs*delta).mean(1)
        result["ci95"] = np.quantile(draws,[.025,.975]).tolist()
        result["p"] = (1+int((abs(null)>=abs(delta.mean())-1e-10).sum()))/100001
    return result


def summarize(results, out):
    groups = {"dev24":[], "replay8":[]}
    records = []
    for case in results:
        vid = case["video_id"]
        split = "replay8" if REFERENCES[vid][0] else "dev24"
        groups[split].append(case)
        for arm in ARMS:
            rows = [r for r in case["rows"] if r["arm"] == arm]
            records.append(dict(video=vid,split=split,arm=arm,
                strict=sum(r["margin"]>0 for r in rows), correct=sum(r["correct"] for r in rows),
                ties=sum(r["margin"]==0 for r in rows),
                mean_margin=float(np.mean([r["margin"] for r in rows]))))
    with (out/"per_video.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    summary = {}
    for split, cases in groups.items():
        if not cases:
            continue
        primary = split == "dev24" and len(cases) == 24
        stats = dict(equal_minus_derived=compare(cases,PAIRS.values(),primary),
                     by_phase={str(p):compare(cases,[pair]) for p,pair in PAIRS.items()},
                     previous_segmented_minus_global=compare(cases,[("segmented","global")]))
        if primary:
            reduced = [case for case in cases if all(r["question_id"]!="779-2" for r in case["rows"])]
            if len(reduced)!=23:
                raise ValueError("Missing sensitivity video")
            stats["excluding_video_779"] = compare(reduced,PAIRS.values())
        summary[split] = stats
    return summary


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
    if set(groups) != set(REFERENCES):
        raise ValueError("Unexpected video IDs")
    targets = sorted(groups)
    if args.smoke:
        targets = [next(v for v in targets if REFERENCES[v][0]==flag) for flag in (False,True)]
    videos = {v:sorted(groups[v], key=lambda i:i["question_id"]) for v in targets}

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
                strict_algorithms=True, evaluation_shifts=[0,1,2,3], writer_uses_labels=False,
                budget=3500, extra=1600, merge_threshold=0.5, window_frames=64,
                offsets=[0.25,0.5,0.75], reference="b340c38",
                primary="dev24 equal minus derived strict accuracy, averaged within video")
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
                result["peak_bytes"] = torch.cuda.max_memory_allocated()
                validate(result, q, items)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
                tmp.replace(path)
            results.append(result)
            print(f"[{len(results)}/{len(videos)}] {q}: {len(result['rows'])} scores", flush=True)
    summary = summarize(results, out)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(summary["dev24"], indent=2))


if __name__ == "__main__":
    main()
