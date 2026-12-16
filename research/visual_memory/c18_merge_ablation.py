"""C18: compare C17 pooled features with original ViT features at identical slots.

T33, both quota schedules, three offsets, four rotations. Primary inference
averages all paired differences within video on dev24. Replay8 is descriptive.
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

from research.visual_memory.c17_quota_offset import (
    NEW as MERGED, PHASES, REFERENCES, compare, make_plans,
)

PAIRS = tuple((a, "raw_"+a) for a in MERGED)
ARMS = tuple(a for pair in PAIRS for a in pair)
# C17 1beb7e5: all 72 pooled scores, source indices and mRoPE hashes per video.
DIGESTS = {
    "068rdc75mHM": "3473aeee5e410885a6e2981557a22da96cc6a6779a5abe1b38ed876a79bd532c",
    "0bwyCF0HteE": "77dcc93f257b8b12ae6ac332acc7c8b83e9c1313a5a920e6fe21b7b62b64d16d",
    "0eJvnKwGThw": "6cae7e4cf18d19bafcfae3c52da2f25efb1b8cb22699661f3728bb3def795e0f",
    "0iED5BojTMI": "e79ab2a8da2bbdb5b1863bc73d8520c443b853b34143b4eec1f6df8d08b18ddb",
    "0k2ey_okQ4E": "9b76cc79b7a8b644e95f4c3032cc4ae038a9151dde2240352df70f4827f16128",
    "0kRsiSdDFYg": "30a6580b8791b83929712f1b42ac2a1678ba6b799438a698f03eadf5f08f46bb",
    "1evyOuQz-jM": "e92ce266d25c21f18d92153bac914de308080c4a596543c45d08d4c42313323b",
    "1NH5dJ9VRvU": "71f4152d344a88105c9bb940f74da7ef4dab9cd0a31fa402eb42de589991b496",
    "1NYQf_OXDqI": "dd4c16a7eb9d4a01a5b8dc194d044b399413cf3d0111a1d97585b01f7be9deef",
    "1O1TfTrEnss": "7a9c602fd97a48c8cf787afee50ce87e2d6b642bdedc4d408d8a7f8d8f263e47",
    "1wzgMHrkrys": "c0ef5c2204c68b998c7ec0b95ebe7341db9d416cf48d4c460316c09598a6926f",
    "25Pt1AZO9EM": "bdd88540a1253526ad9b75120635c11c94b011a5eab9b4da315f08bc8711e9af",
    "2LDriAWltwM": "7327487424f5db56d4fa32e6055ab2388e6d3dbc989d815ac6fce2aceac6578f",
    "3HEYqZgC4ko": "6c651d5fef71ee05cad7f558589f92f35be94db243a0ec562c8911132c09a92e",
    "3MJNKd10kxM": "33f0015d7b0ab3079668cefec2002c7324ac9e9f6ae1b7f00d8a79ad6805263d",
    "4iC9Qi3y9q8": "4000cc467afd9ef560a3344289830d7bd59b020d59d2929d05d5814b1a9546f9",
    "4IenX7OHumk": "dc0d3ff0b074e2e8619ea5501184ea143bcb083f1e95b7dad6760536764925b5",
    "5i5Be73ESUc": "111378f7ef0a8c352588234931eb571c611f172daad8fcbd7672bb774dc36a25",
    "5iA7wZfxglE": "2cdc2fbdebe290741936813c96e60c97ea7698b755a1a31719bf834040f543d6",
    "5KlS-p5eYH8": "17fa6f0b029133f53ca15dddfcd8c8e722de67d1a70373264491866af7cbff29",
    "5LU_XY0z2ZY": "0aab99bc67574f041b3d9306e2c95af7cfaf46f9f997a3c61eb23054e2f93e0b",
    "5WIdIs3A9Ok": "25428ef19c8f256d6077358195372087eb497e47fbf7c8471370f2338e34c0f5",
    "5y5_VyEwZhc": "e5d5270d84e940e0d38f5a1342df8bbe9ab823c3b968fdbf3934fe80798d7c63",
    "5Z2_uRf7ckY": "b353d55783e44eb5199753164029d2c0dead7e4b11e1e1b8640e23115114a7a1",
    "6dmTmP4Dsw8": "3cb4875542bed616b78db8a05763d90b0c0009908592fce34b568dbc9ff49077",
    "6Pt3-NDxzRk": "cf19931a69f0e62b7a0972e6784b07bf3220fc40db4f84414cf492291ca208e7",
    "74TEQfw6L60": "637bb84e9ed58f4ce524299e9899bd48517600d5e01225ca85d9c52b2dcdcc8f",
    "7D-gxaie6UI": "bb28703fce4cffb6e9444e28300e58e8f3362bc64546a484d8653323c9299ee1",
    "7MFKy7DJsCY": "cbdf8fe95b2f1c6742fc4f5966faf6c3d263649bc4514b1496bdde257fc93485",
    "7tLtu3QT2OI": "85ee775701d69f703bd0f95829af55d0c6c3530371f0e48e64951150aed03344",
    "7TydWUguPRU": "b563d656f23bb722b3a6725a9188f35793949b874a29411ff865031889de2901",
    "8IZvEF4Ui10": "fbb9a066fabf8fcd6b25c3161a88fa15ced9eede95111a1d03eeb43f8b7cf7e7",
}


def signature(case):
    rows = sorted((r["question_id"],r["shift"],r["arm"],r["answer"],r["logits"],r["position_hash"])
                  for r in case["rows"] if r["arm"] in MERGED)
    payload = [case["grid"], [case["indices"][a] for a in MERGED], rows]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def evaluate(vid, items, model, processor, sub, option_ids):
    import torch

    feats, grid, seconds = encode_video([{"frame_paths": items[0]["frame_paths"]}],
                                      model, processor, sub, vision_prompt="Describe this video.")
    n = len(feats)
    grids = int(grid[0,0])
    seg = segments(n, grids)
    anchor, baseline = prev.write_bank(feats, grid, BASE)
    del baseline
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
    for arm in MERGED:
        idx = plans[arm]
        features = pool(feats, idx, grids)
        for q, shift in prompts:
            score(q, shift, arm, idx, features)
        del features
    if signature(case) != DIGESTS[vid]:
        raise ValueError(f"{vid}: C17 pooled scores, slots or positions changed")
    print(vid, "C17 verified", flush=True)
    for arm, raw_arm in PAIRS:
        idx = plans[arm]
        features = feats.index_select(0, torch.as_tensor(idx, device=device))
        for q, shift in prompts:
            score(q, shift, raw_arm, idx, features)
        del features
    return case


def validate(case, vid, items):
    rows = case["rows"]
    if case["video_id"] != vid or signature(case) != DIGESTS[vid]:
        raise ValueError(f"{vid}: C17 anchor mismatch")
    grid = case["grid"]
    seg = segments(int(np.prod(grid))//4, grid[0][0])
    plans = make_plans(seg, np.asarray(case["indices"][BASE]))
    for a, idx in plans.items():
        if (len(idx) != (1900 if a == BASE else 3500) or np.any(np.diff(idx)<=0)
                or idx.tolist() != case["indices"][a]):
            raise ValueError("Invalid source indices")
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
                or r["margin"] != x[gt]-np.delete(x,gt).max() or r["tokens"] != 3500):
            raise ValueError("Inconsistent score or token count")
    if expected or len(case["rows"]) != 144:
        raise ValueError("Incomplete C18 video")


    hashes = {(r["question_id"],r["shift"],r["arm"]):r["position_hash"] for r in rows}
    for q in answers:
        for s in range(4):
            if any(hashes[q,s,a] != hashes[q,s,b] for a,b in PAIRS):
                raise ValueError("Paired positions differ")


def sensitivity(case, prefix):
    # Fraction of unordered offset pairs whose decoded option differs for
    # the same question, rotation and quota. Report score ties separately.
    by = {(r["question_id"],r["shift"],r["arm"]):r for r in case["rows"]}
    flips, deviations = [], []
    for q,s in sorted({(q,s) for q,s,a in by}):
        for quota in ("equal","derived"):
            rows = [by[q,s,f"{prefix}{quota}_{p}"] for p in PHASES]
            deviations.append(np.std([r["margin"] for r in rows]))
            flips.extend(rows[i]["pred"] != rows[j]["pred"] for i,j in ((0,1),(0,2),(1,2)))
    return float(np.mean(flips)), float(np.mean(deviations))


def summarize(results, out):
    groups = {"dev24":[], "replay8":[]}
    records = []
    for case in results:
        vid = case["video_id"]
        split = "replay8" if REFERENCES[vid][0] else "dev24"
        groups[split].append(case)
        rec = dict(video=vid, split=split, **compare([case], PAIRS))
        for label,prefix in (("merged",""),("raw","raw_")):
            rows = [r for r in case["rows"] if r["arm"].startswith("raw_")==bool(prefix)]
            rec[label+"_ties"] = sum(r["margin"]==0 for r in rows)
            rec[label+"_correct"] = sum(r["correct"] for r in rows)
            rec[label+"_flip_rate"], rec[label+"_margin_sd"] = sensitivity(case,prefix)
        records.append(rec)
    with (out/"per_video.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    summary = {}
    for split,cases in groups.items():
        if not cases:
            continue
        primary = split == "dev24" and len(cases)==24
        subset = [r for r in records if r["split"]==split]
        stats = dict(merged_minus_raw=compare(cases, PAIRS, primary),
                     by_plan={a:compare(cases,[(a,b)]) for a,b in PAIRS})
        for label in ("merged","raw"):
            stats[label] = {label_key:float(np.mean([r[label+"_"+label_key] for r in subset]))
                            for label_key in ("flip_rate","margin_sd")}
            for field in ("ties","correct"):
                stats[label][field] = sum(r[label+"_"+field] for r in subset)
        if primary:
            reduced = [case for case in cases if all(r["question_id"]!="779-2" for r in case["rows"])]
            if len(reduced)!=23:
                raise ValueError("Missing sensitivity video")
            stats["excluding_video_779"] = compare(reduced,PAIRS)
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
                offsets=[0.25,0.5,0.75], reference="1beb7e5",
                primary="dev24 merged minus raw strict accuracy, averaged within video")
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
