"""C16: question-blind, matched 3500-slot coverage on dev32 (T33).

The primary comparison is segmented minus global strict accuracy on the
24 development videos outside C15. Rotations are clustered by video.
The other eight videos replay C15. No split is a fresh test set.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from research.visual_memory.c13_evidence_recovery import (
    BASE, DEV32_MANIFEST_SHA256, LETTERS, apply_teacher_positions, base, encode_video,
    load_dev32, segments,
)
from research.visual_memory.c15_budget_allocation import pool
from research.visual_memory.c12_statistics import holm

MATCHED = ("direct", "global", "segmented")
ARMS = ("full", BASE, *MATCHED)
# C12 v2 full/1900 logits and coordinates. On C15 cases also check direct
# and uniform-augmentation predictions for shifts 1..3. Hashes are audit-only.
REFERENCES = {
    "068rdc75mHM": (False, "60aa579c54fdb8f5762bc0ee4d2c09b49166c11e6a1cd121f316b2b99e74bf3b"),
    "0bwyCF0HteE": (False, "640fa455164fb3b0c9953cfcfbff729d0fd4f751bcbaec713ef8187ae685821a"),
    "0eJvnKwGThw": (False, "8febed5887e72f5cd4bd9e445bc584b52038484385aaa5210ccab82312af02d3"),
    "0iED5BojTMI": (False, "cffaaf293581ecbf38ff63c1fbac8018c8939f1d3fc17dbfc6a54ea256b2a808"),
    "0k2ey_okQ4E": (False, "b2984bbf35866672c987b8cb864ca178085eb44a94b70a4f14eca02372ed88fa"),
    "0kRsiSdDFYg": (False, "2002b3f2156662230dc91343cf2ab961ad4dbab67295d0a9869ad50d1e214018"),
    "1NH5dJ9VRvU": (True, "acc2dbf77ff3223f2acdac0c767c006e011f6eb3649c9633fcf808997d115629"),
    "1NYQf_OXDqI": (True, "b5323ab1945809a924bb238352d5f258755c00a7e21a6c3f092ac71807557af9"),
    "1O1TfTrEnss": (False, "45038e165a8ebb92142087f1a57e3ee183ce577e3a501b0412f5849652e9b1b9"),
    "1evyOuQz-jM": (False, "e66a880d71b76eb223e5d7a07b01a9188a09ccd57cbb5807d4237142f316bc4c"),
    "1wzgMHrkrys": (False, "c766ac25ec4cf3937be391c1f709bde5b4843b5a816c3d06afb2722ce8a72893"),
    "25Pt1AZO9EM": (False, "11ad671efd62b35d468abd9cd96fc78e436a973af87d467070f5c4fc86aaeb59"),
    "2LDriAWltwM": (False, "bc820cc58d5885fac5c1e62d54a205d07d5051577443d1deefff53373bbe75d4"),
    "3HEYqZgC4ko": (False, "4fd71b0cd5d323bc0667894ae8909b87e4a13733b10ca5ff41efb923a74ae864"),
    "3MJNKd10kxM": (True, "d15658802147bd43a4c19fab00ae8861f040d682116f5dc00f1fc4ea37e57267"),
    "4IenX7OHumk": (True, "002013c5492a9ab977741a60393ef0543a5b03a16021851bc0c26e0bf62544fb"),
    "4iC9Qi3y9q8": (False, "b5a1c330b6a0bb4ab841da02c5723b6016ec03fcef45aea6f2a9b2b15e740ade"),
    "5KlS-p5eYH8": (False, "d857e0361a7ddae9e0df03eb940bad4745f0de8ac8b904bb01abb62a2c57d54c"),
    "5LU_XY0z2ZY": (False, "b6817caf182e902d91ea687bbc2e505edfd8669a6c93f1aa211bb5d08cec4a0e"),
    "5WIdIs3A9Ok": (False, "3b51e82f8a197432c3bedc96411bfae9025506f4f8d442a59387981c425ad100"),
    "5Z2_uRf7ckY": (True, "65b2ece547c1e36537f79f3013fa7ffadf00083ea4056d37ef609915434ba673"),
    "5i5Be73ESUc": (False, "8afe22ee10c38ca91cdbeaf099f8bb2f7177597513178a4cfa840d2e4649bd6a"),
    "5iA7wZfxglE": (True, "99f9f3a229c50295d8efbe48d78b5ef9b27bfcbbc6ad1e2cc5e53e9f7d486dc4"),
    "5y5_VyEwZhc": (False, "9ba7714c3925873a4f32d8853c596492d12880f7efe81a7643cffbe89f299d16"),
    "6Pt3-NDxzRk": (False, "d8b3de31d33568ff643c7ae728d8525ddbe8df6be9adb1eb6f933c796bd4fb54"),
    "6dmTmP4Dsw8": (True, "827659f9173e7b87a7d0b038647a8a9c253b80b57195a6cf19a8394be3143cf1"),
    "74TEQfw6L60": (False, "d2256716f1fe54f5e3a3c8544a417eb4ec72bbf77fd7e2208c777db93bef568c"),
    "7D-gxaie6UI": (False, "130151d147351df47f5d166208f3b149d8d7c8bcc5899a47d3156d423a98fd2a"),
    "7MFKy7DJsCY": (True, "5c14d5403af23766aa0b8eb81e19ccc2a4f5548d9b50fe1ef8946141b1dabaed"),
    "7TydWUguPRU": (False, "1fb0d89aa6f3d113692fa15ee416b822300da8f038ffa1110ae0732c76247cae"),
    "7tLtu3QT2OI": (False, "eebbfa19f3b3b2a90f01cc3de5f76432493b0b31fb951f3b08c8ccd42099839c"),
    "8IZvEF4Ui10": (False, "ca7b8bb944987efd5117e2ecaebe6ff278c8084b23e8c8120dcf19b3f27e3331"),
}


def fingerprint(rows, replay):
    values = []
    for r in rows:
        arm = r["arm"]
        if arm in ("full", BASE) or (replay and r["shift"] and arm in ("direct", "segmented")):
            values.append((r["question_id"], r["shift"], arm, r["answer"], r["logits"], r["position_hash"]))
    return hashlib.sha256(json.dumps(sorted(values), separators=(",", ":")).encode()).hexdigest()


def extend(seg, anchor, arm):
    """Stratify the additional slots only. All arms preserve source order."""
    if arm not in ("global", "segmented"):
        raise ValueError("Unknown extension")
    available = np.ones(len(seg), dtype=bool)
    available[anchor] = False
    pools = ([np.flatnonzero(available)] if arm == "global" else
             [np.flatnonzero(available & (seg == i)) for i in range(8)])
    k = 1600 // len(pools)
    if any(len(p) < k for p in pools):
        raise ValueError("Insufficient unused positions")
    extra = [p[np.linspace(0, len(p)-1, k, dtype=int)] for p in pools]
    return np.sort(np.concatenate([anchor, *extra]))


def write_bank(feats, grid, arm):
    grids = int(grid[0, 0])
    n = len(feats)
    if arm == "full":
        return np.arange(n), feats
    hw = base._infer_post_merge_hw(n, grid)
    anchor = np.sort(base.select_streaming_zero_probe(
        feats, timestamps=base._build_timestamps_from_grid(n, grid),
        budget=3500 if arm == "direct" else 1900, decay=1.0,
        spatial_block_size=2 if hw is not None else 0, spatial_grid_hw=hw,
        intra_frame_dedup_order="forward"))
    idx = extend(segments(n, grids), anchor, arm) if arm in ("global", "segmented") else anchor
    # Single merge from raw features, never from an already-pooled bank.
    return idx, pool(feats, idx, grids)


def coverage(idx, seg, anchor):
    extra = np.setdiff1d(idx, anchor)
    return dict(counts=np.bincount(seg[idx], minlength=8).tolist(),
                extra_counts=np.bincount(seg[extra], minlength=8).tolist(),
                anchor_overlap=int(np.intersect1d(idx, anchor).size),
                duplicate_slots=int(len(idx)-len(np.unique(idx))),
                temporal_grids=int(np.unique(idx//(len(seg)//256)).size))


def evaluate(vid, items, model, processor, sub, option_ids, offset):
    import torch

    # No question, options, label or C13 window enters the writer.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    feats, grid, seconds = encode_video([{"frame_paths": items[0]["frame_paths"]}],
                                      model, processor, sub, vision_prompt="Describe this video.")
    torch.cuda.synchronize()
    encode_ms = (time.perf_counter()-start)*1000
    enc_peak = torch.cuda.max_memory_allocated()
    n = len(feats)
    seg = segments(n, int(grid[0, 0]))
    plans, banks, resources = {}, {}, {}
    # Rotate the matched arms. Offload after measurement so earlier banks do
    # not inflate the next arm's peak. Costs exclude offload and question reads.
    turn = offset % len(MATCHED)
    for arm in ("full", BASE, *MATCHED[turn:], *MATCHED[:turn]):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        idx, values = write_bank(feats, grid, arm)
        torch.cuda.synchronize()
        compress_ms = (time.perf_counter()-start)*1000
        plans[arm] = idx
        resources[arm] = dict(write_ms=encode_ms+compress_ms, compress_ms=compress_ms,
                              peak_bytes=max(enc_peak, torch.cuda.max_memory_allocated()),
                              **coverage(idx, seg, plans.get(BASE, idx)))
        banks[arm] = values.cpu()
        del values
    device = feats.device
    del feats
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

    for arm in ARMS:
        features = banks.pop(arm).to(device)
        for q, shift in prompts:
            score(q, shift, arm, plans[arm], features)
        del features
    # Recompute full-bank overlap relative to the now available anchor.
    resources["full"].update(coverage(plans["full"], seg, plans[BASE]))
    return dict(video_id=vid, grid=grid.tolist(), rows=rows, encode_ms=encode_ms,
                resources=resources, indices={k:v.tolist() for k,v in plans.items()})


def validate(case, vid, items):
    rows = case["rows"]
    replay, digest = REFERENCES[vid]
    if case["video_id"] != vid or fingerprint(rows, replay) != digest:
        raise ValueError(f"{vid}: C12/C15 reference mismatch")
    grid = case["grid"]
    seg = segments(int(np.prod(grid))//4, grid[0][0])
    anchor = np.asarray(case["indices"][BASE])
    sizes = {"full":len(seg), BASE:1900, **dict.fromkeys(MATCHED,3500)}
    for arm in ARMS:
        idx = np.array(case["indices"][arm])
        if (idx.shape != (sizes[arm],) or idx.dtype.kind != "i" or idx[0]<0
                or idx[-1]>=len(seg) or np.any(np.diff(idx)<=0)):
            raise ValueError("Invalid token budget or source order")
        if arm in ("global","segmented") and not np.array_equal(idx, extend(seg, anchor, arm)):
            raise ValueError("Invalid coverage")
        stat = case["resources"][arm]
        if any(stat[k] != v for k,v in coverage(idx,seg,anchor).items()):
            raise ValueError("Inconsistent coverage stats")
        if not (0 < stat["write_ms"] < float("inf") and stat["peak_bytes"] > 0):
            raise ValueError("Invalid resource measurements")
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
    if expected or len(case["rows"]) != 60:
        raise ValueError("Incomplete C16 video")


def paired(cases):
    rng = np.random.default_rng(16)
    n = len(cases)
    draws = rng.integers(n, size=(10000,n))
    signs = rng.choice([-1.,1.], size=(100000,n))
    table = []
    for left, right in [("segmented","global"), ("segmented","direct"), ("global","direct")]:
        delta, fixed, broken = [], 0, 0
        for case in cases:
            by = {(r["question_id"],r["shift"],r["arm"]): r["margin"]>0 for r in case["rows"]}
            changes = [int(v)-int(by[q,s,right]) for (q,s,a),v in by.items() if a == left]
            fixed += changes.count(1)
            broken += changes.count(-1)
            delta.append(np.mean(changes)*100)
        x = np.array(delta)
        low,high = np.quantile(x[draws].mean(1),[.025,.975])
        null = np.einsum("ij,j->i", signs,x)/n
        p = (1+int((abs(null)>=abs(x.mean())-1e-10).sum()))/100001
        table.append(dict(left=left,right=right,fixed=fixed,broken=broken,
                          delta_pp=float(x.mean()),ci95=[float(low),float(high)],p=p))
    for r, adj in zip(table,holm([r["p"] for r in table])):
        r["holm"] = float(adj)
    return table


def summarize(results, out):
    groups = {"dev24":[], "replay8":[], "all":results}
    records = []
    for c in results:
        vid = c["video_id"]
        split = "replay8" if REFERENCES[vid][0] else "dev24"
        groups[split].append(c)
        for arm in ARMS:
            rows = [r for r in c["rows"] if r["arm"]==arm]
            m = c["resources"][arm]
            records.append(dict(video=vid,split=split,arm=arm,
                strict=sum(r["margin"]>0 for r in rows),correct=sum(r["correct"] for r in rows),
                mean_margin=float(np.mean([r["margin"] for r in rows])),
                write_ms=m["write_ms"], peak_mib=m["peak_bytes"]/2**20,
                temporal_grids=m["temporal_grids"], anchor_overlap=m["anchor_overlap"],
                duplicates=m["duplicate_slots"], **{f"window_{i}":v for i,v in enumerate(m["counts"])}))
    with (out/"per_video.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    summary = {}
    for name, cases in groups.items():
        if not cases:
            continue
        arms = {}
        for arm in ARMS:
            rows = [r for c in cases for r in c["rows"] if r["arm"]==arm]
            resources = [c["resources"][arm] for c in cases]
            arms[arm] = dict(n=len(rows),strict=sum(r["margin"]>0 for r in rows),
                ties=sum(r["margin"]==0 for r in rows),correct=sum(r["correct"] for r in rows),
                mean_margin=float(np.mean([r["margin"] for r in rows])),
                median_write_ms=float(np.median([m["write_ms"] for m in resources])),
                peak_mib=max(m["peak_bytes"] for m in resources)/2**20)
        summary[name] = dict(videos=len(cases),arms=arms)
    if len(groups["dev24"]) == 24:
        summary["dev24"]["paired"] = paired(groups["dev24"])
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
                primary="dev24 strict segmented vs global, video-clustered",
                timing="shared encode incl preprocessing + independent selection and pooling; no offload or read")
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
        for offset, (q, items) in enumerate(videos.items()):
            path = out/f"case_{q}.json"
            if path.exists():
                result = json.loads(path.read_bytes())
                validate(result, q, items)
            else:
                print("Evaluating", q, flush=True)
                torch.cuda.reset_peak_memory_stats()
                result = evaluate(q, items, model, processor, sub, option_ids, offset)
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
