"""C19: cross raw content and visual mRoPE sources on a fixed layout.

Use the middle offset's sequence slots, keeping all 1900 anchors fixed.
Pair extras by within-window rank. The diagonal uses aligned features and
positions. Off-diagonals are diagnostic interventions, not deployable arms.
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
from research.visual_memory.c17_quota_offset import NEW, PHASES, REFERENCES, make_plans

QUOTAS = ("equal", "derived")
NATURAL = tuple("raw_"+a for a in NEW)
DIGESTS = {
    "068rdc75mHM": "dfb7ae2f1d0776f89efcba87fe5323dbdc6f18a0de651e4bc28dbcf19858533a",
    "0bwyCF0HteE": "3b8212446e5f835a9ae9a6093734dcb1344ed7a28b653a8f4c903c4cfaffd3a0",
    "0eJvnKwGThw": "52d14405813311ee4f8124d5f6b3ebf15e40e3851157aa4daa8f39075581be68",
    "0iED5BojTMI": "c2ca6e72a41e4ec177cd205fe8966a8af795ee2ee6f8ef6516188cf1cf78e7cf",
    "0k2ey_okQ4E": "8bdb785bec6f8c40154e60f09291a46907514ba3bf43e544dc50524db8527277",
    "0kRsiSdDFYg": "05688f75259952b93cc8f1131d81571bdb411d87ec7bd41806d18adc04489e1f",
    "1evyOuQz-jM": "4ff0abeab25f0e34d35915a42cd2169bef5404673b206a1b934851ec39c867ad",
    "1NH5dJ9VRvU": "79ec03e633580f09de76debf0365fa4a6917372b60368b23acc30f3d253a7c36",
    "1NYQf_OXDqI": "1d7ff21ab660bb7d7bba1688ca242b2ae06a5cef1c89c002b87851ce63409ea4",
    "1O1TfTrEnss": "76bd3e620e006ad68e1f6fc9987605e591d62e82692de968f54488141081177d",
    "1wzgMHrkrys": "fbda12fc3de6004d38c364eb1e90875cb0088888aa5536fd67db8772634800a7",
    "25Pt1AZO9EM": "8b5d595c2145c112f4aa077f9f0164dfc6c40e31d0799e52cb7dc7e6530544d8",
    "2LDriAWltwM": "f774b4a9b192b06375dd5539058be2f1ff0582ad3f04005618138dcaf98ce11e",
    "3HEYqZgC4ko": "cc4e49607c1929902044738b5ee341ee85fbf581b02f183778117bab61f17a7f",
    "3MJNKd10kxM": "e396a66dce69a8e310481992f4940214d5f4b318e0ea8909bcdb75a26b3ec4d1",
    "4iC9Qi3y9q8": "6d09717fa92d8af157719f80ee1cbebffdda79fdb82c225d08df8824d9392595",
    "4IenX7OHumk": "ccfbbf763c816db9a8b473e1529c6ce85bc39555b3b67b0f01dfa17739531519",
    "5i5Be73ESUc": "a639bf088563c341dcf578430a53a1a48943647774ac2a9721dfbd7755b793df",
    "5iA7wZfxglE": "dcda5d0a3ad2a44585e21f213d87d2498c67ed4fdeeaf3183a5b11f58d830b2a",
    "5KlS-p5eYH8": "cf12934013c25b621007aebc322ecd888ead5c4406d9c83a594c7f8d12edb21d",
    "5LU_XY0z2ZY": "8500fb42a830e933c7b14a291dc7cd0c8465b228d548292b15d70fd541b9b314",
    "5WIdIs3A9Ok": "d0df6051234fe2c36189e17e4d457ab1cb6a93b9835f6eac8cce06d08d974706",
    "5y5_VyEwZhc": "abe37068e5c47810394e375535990e0e62d4e685eee9de179115f1375701c8a2",
    "5Z2_uRf7ckY": "b03b0bd95b849008661f1550fb3f0850f5db92b331bac48a2c11e4892ca8245e",
    "6dmTmP4Dsw8": "7c31bd212353a5ccd8ea254f680204d2618960959f8480a0e34e809ef1dac97d",
    "6Pt3-NDxzRk": "684ba29026338ba6e474c2137c04fba5b9c4ed90e3eef3f5cd138d4665954d00",
    "74TEQfw6L60": "443ff274439e448c9e5b55c9d70be7894675c983088e7b60059735be57dbf31a",
    "7D-gxaie6UI": "051c66284d3fc346488d3e802780557c947e8b574c883891428717b275baab44",
    "7MFKy7DJsCY": "2408ced54b6e13e773d234bca9fc4df3cfd73b06d7a3925b61fe079d52b86580",
    "7tLtu3QT2OI": "a37a35c57814d753d4c6dfe7cee04eba79e1829ef66ff42d3b4f656ec5c0989d",
    "7TydWUguPRU": "2f60cace40fa775058a1d92255791b899052ef2aea42fdcfc003ccc0715d5bf2",
    "8IZvEF4Ui10": "adb26e0fe2b75e1c0fca3482f3e01f982d65f2f43cfd1ce18794a3af922127b7",
}


def signature(case):
    rows = sorted((r["question_id"], r["shift"], r["arm"], r["answer"],
                   r["logits"], r["position_hash"]) for r in case["rows"] if r["arm"] in NATURAL)
    payload = [case["grid"], case["indices"][BASE], [case["indices"][a] for a in NEW], rows]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def cell(quota, content, coords):
    # The central diagonal coincides exactly with its natural-order anchor.
    if content == coords == 2:
        return f"raw_{quota}_2"
    return f"{quota}_c{content}_p{coords}"


def interventions(seg, plans):
    anchor = plans[BASE]
    specs = {"raw_"+a: (plans[a], plans[a]) for a in NEW}
    for quota in QUOTAS:
        layout = plans[quota+"_2"]
        vacant = ~np.isin(layout, anchor)
        if vacant.sum() != 1600 or not np.array_equal(layout[~vacant], anchor):
            raise ValueError("Invalid anchor layout")
        aligned = {}
        for p in PHASES:
            selected = plans[f"{quota}_{p}"]
            if (len(selected) != 3500 or selected[0] < 0 or selected[-1] >= len(seg)
                    or np.any(np.diff(selected) <= 0)):
                raise ValueError("Invalid source slots")
            extra = np.setdiff1d(selected, anchor)
            # Sorted windows and equal quotas imply a rank-preserving pairing.
            if not np.array_equal(seg[extra], seg[layout[vacant]]):
                raise ValueError("Cross-window pairing")
            aligned[p] = layout.copy()
            aligned[p][vacant] = extra
            np.testing.assert_array_equal(np.sort(aligned[p]), selected)
        for i in PHASES:
            for j in PHASES:
                specs[cell(quota,i,j)] = aligned[i], aligned[j]
    return specs


def evaluate(vid, items, model, processor, sub, option_ids):
    import torch

    feats, grid, seconds = encode_video([{"frame_paths": items[0]["frame_paths"]}],
                                      model, processor, sub, vision_prompt="Describe this video.")
    n = len(feats)
    grids = int(grid[0,0])
    seg = segments(n, grids)
    hw = base._infer_post_merge_hw(n, grid)
    anchor = np.sort(base.select_streaming_zero_probe(
        feats, timestamps=base._build_timestamps_from_grid(n, grid), budget=1900, decay=1.0,
        spatial_block_size=2 if hw is not None else 0, spatial_grid_hw=hw,
        intra_frame_dedup_order="forward"))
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
        # Boolean slicing would sort indices; explicitly restore slot order.
        packed_pos[:, :, vis[keep]] = pos[:, :, np.flatnonzero(vis)[idx]]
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
    specs = interventions(seg, plans)
    for arm,(source,coords) in specs.items():
        features = feats.index_select(0, torch.as_tensor(source, device=device))
        for q, shift in prompts:
            score(q, shift, arm, coords, features)
        del features
        if arm == NATURAL[-1]:
            if signature(case) != DIGESTS[vid]:
                raise ValueError(f"{vid}: C18 anchor mismatch")
            print(vid, "C18 raw anchors verified", flush=True)
    return case


def validate(case, vid, items):
    rows = case["rows"]
    if case["video_id"] != vid or signature(case) != DIGESTS[vid]:
        raise ValueError(f"{vid}: C18 anchor mismatch")
    grid = case["grid"]
    seg = segments(int(np.prod(grid))//4, grid[0][0])
    plans = make_plans(seg, np.asarray(case["indices"][BASE]))
    for a, idx in plans.items():
        if (len(idx) != (1900 if a == BASE else 3500) or np.any(np.diff(idx)<=0)
                or idx.tolist() != case["indices"][a]):
            raise ValueError("Invalid source indices")
    arms = interventions(seg, plans)
    answers = {str(i["question_id"]): i["answer"] for i in items}
    expected = {(q,s,a) for q in answers for s in range(4) for a in arms}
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
    if expected or len(case["rows"]) != 264:
        raise ValueError("Incomplete C19 video")
    hashes = {(r["question_id"],r["shift"],r["arm"]):r["position_hash"] for r in rows}
    for q in answers:
        for s in range(4):
            for quota in QUOTAS:
                for j in PHASES:
                    if len({hashes[q,s,cell(quota,i,j)] for i in PHASES}) != 1:
                        raise ValueError("Content-only intervention changed positions")


def contrasts(case, quotas=QUOTAS):
    by = {(r["question_id"], r["shift"], r["arm"]):r for r in case["rows"]}
    groups = {k:[] for k in ("content","coords","joint","order","natural")}
    def add(group, a, b):
        groups[group].append((a["pred"] != b["pred"],
                              abs(a["margin"]-b["margin"]),
                              int(b["margin"]>0)-int(a["margin"]>0)))

    for q,shift in sorted({(q,s) for q,s,a in by}):
        for quota in quotas:
            def row(i,j):
                return by[q,shift,cell(quota,i,j)]
            for i in PHASES:
                natural = by[q,shift,f"raw_{quota}_{i}"]
                ref = row(i,i)
                if i != 2:
                    add("order", natural, ref)
                for j in PHASES:
                    if i == j:
                        continue
                    # Compare both interventions to the same aligned diagonal.
                    add("content", ref, row(j,i))
                    add("coords", ref, row(i,j))
                    if i < j:
                        add("joint", ref, row(j,j))
                        add("natural", natural, by[q,shift,f"raw_{quota}_{j}"])
    metrics = {}
    for name, values in groups.items():
        flip, absolute, change = np.asarray(values).T
        metrics[name+"_flip_pct"] = float(100*flip.mean())
        metrics[name+"_abs_margin_change"] = float(absolute.mean())
        if name in ("order","content","coords"):
            metrics[name+"_strict_delta_pp"] = float(100*change.mean())
    metrics["flip_gap_pp"] = metrics["content_flip_pct"]-metrics["coords_flip_pct"]
    return metrics


def summarize(results, out):
    records = []
    for case in results:
        vid = case["video_id"]
        split = "replay8" if REFERENCES[vid][0] else "dev24"
        for label, quotas in (("both",QUOTAS),("equal",("equal",)),("derived",("derived",))):
            records.append(dict(video=vid,split=split,quota=label,**contrasts(case,quotas)))
    with (out/"per_video.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    summary = {}
    for split in ("dev24","replay8"):
        rows = [r for r in records if r["split"]==split]
        if not rows:
            continue
        def averages(subset):
            return {k:float(np.mean([r[k] for r in subset])) for k in subset[0]
                    if k not in ("video","split","quota")}
        stats = {label:averages([r for r in rows if r["quota"]==label])
                 for label in ("both",*QUOTAS)}
        primary = [r for r in rows if r["quota"]=="both"]
        stats["videos"] = len(primary)
        if split=="dev24" and len(primary)==24:
            # One paired value per video, never treat swaps as independent.
            gaps = np.array([r["flip_gap_pp"] for r in primary])
            rng = np.random.default_rng(19)
            boot = rng.choice(gaps,size=(10000,len(gaps))).mean(1)
            null = (rng.choice([-1,1],size=(100000,len(gaps)))*gaps).mean(1)
            stats["flip_gap_ci95"] = np.quantile(boot,[.025,.975]).tolist()
            stats["flip_gap_p"] = (1+int((abs(null)>=abs(gaps.mean())-1e-10).sum()))/100001
            stats["leave_one_out_pp"] = [(float(gaps.sum())-float(x))/23 for x in
                                         (gaps.max(),gaps.min())]
            excluded, = [c["video_id"] for c in results if any(
                r["question_id"]=="779-2" for r in c["rows"])]
            stats["excluding_video_779"] = averages([r for r in primary if r["video"]!=excluded])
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
                budget=3500, extra=1600, merge_enabled=False, layout_offset=0.5, window_frames=64,
                offsets=[0.25,0.5,0.75], reference="e65523f",
                primary="dev24 content-only minus coordinate-only prediction flip rate in pp, video paired")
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
