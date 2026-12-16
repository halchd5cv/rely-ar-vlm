"""C20: bidirectional local vs distributed content sensitivity at fixed C19 slots.

Two endpoints differ in 1600 raw features. Each partition covers those slots
once. Select groups only in offline analysis on shift 0, averaging tied maxima.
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
from research.visual_memory.c17_quota_offset import REFERENCES, make_plans

from research.visual_memory import c19_content_position as c19

KEYS = (BASE, "equal_1", "equal_2", "equal_3")
ENDPOINTS = ("equal_c1_p2", "equal_c3_p2")
FAMILIES = ("local", "spread")
DIGESTS = {
    "068rdc75mHM": "9996d5a824ac871df7ba4f486f7faf5cb33c8dbf3e71758968ef1d9632f7f974",
    "0bwyCF0HteE": "79e3567aa1133435bc07311eb85e1326571b11564c9aa6ae4ae546f220a579fa",
    "0eJvnKwGThw": "7d412ad6ccc5c0adf46805ec501bb81765fab6936a64c2fb95ea9ecddc9f6d6e",
    "0iED5BojTMI": "312649aa0caa82fed1ec98e5da5291e9c82246bec05d53336b07056bd5881c9a",
    "0k2ey_okQ4E": "a09973ab6e69ce022a9445bdc8eba84136ddfb5527de23d6f88acd5949dffd08",
    "0kRsiSdDFYg": "2cb6aa2a802a1372c7af6b9c8069e76b41031fef2c4993a6b38b00b61611275a",
    "1evyOuQz-jM": "aa85c0cb79f90bcfedb64ba8333c211309e69d3fd45e21783cd2e8e3765db083",
    "1NH5dJ9VRvU": "13638d8a42c5d983b2981b3b0559e8bd18fbb4fef971a4e3c5a8d265149cca34",
    "1NYQf_OXDqI": "3a62a7f7350f65de894076a8e2c4948efd6b1eb9d8b7bcefd60277c1d76c6583",
    "1O1TfTrEnss": "0d920e217be1a84c140bb910e68e4b6d5e2d5c133e4875b9dbfb1938cdeba24f",
    "1wzgMHrkrys": "01da30df3270cedf33e31563da04f40638a33d1281e9094c877a7da79c3ece53",
    "25Pt1AZO9EM": "2dd7cdb49d640e34924d00c764842ee4bceff47be3c4421ea538a56d99553343",
    "2LDriAWltwM": "6c282493ff243d5c90760c1310d174282908e74cff64a4e91d0563bb9f366a9b",
    "3HEYqZgC4ko": "f2bdf8b6776bc3e92f78940213a34abece6c68f67e57123d5dace5a96c6a03c4",
    "3MJNKd10kxM": "71d3e7ff3d0a88ebff34fc641170f7c25a151ad27ffa9e3491631d0e87ea11f0",
    "4iC9Qi3y9q8": "5f0a57e841096dabb0fc55cfc072b7ba6c29e172a15766bfc785d6e13edc07e7",
    "4IenX7OHumk": "e3958d75bc349b7e3a775e8cf88e5138caac37e75eb3e0662812b128adc1e66c",
    "5i5Be73ESUc": "167f319deb0c9e6a29f7b7529bf5c79fd644a16c0eeb74f3306d3a9b644fab44",
    "5iA7wZfxglE": "2ffc829d559fe547147b03605e96b991bc85b1af82d749d5500611cd76b1cf1b",
    "5KlS-p5eYH8": "b6a7ef3e184a502313c34b6a642fa1c1de1bf94b1b3582d7a7469b2074e3db4d",
    "5LU_XY0z2ZY": "df98a003683f42c2a356faf5c30464e1c2ea66955d0d6d225b6d212ed0f902da",
    "5WIdIs3A9Ok": "a50fb41cc2accb2c515c06f4241c31f63404a64f3734cc1f18840a9b633a5f0e",
    "5y5_VyEwZhc": "a99d861942fe153c988fdbcdf1c5aa3c2a520e625200190ba8bd2c478654ef03",
    "5Z2_uRf7ckY": "bf99e23c9530db58fc74dc97a6767278bfe7cbc059e51206b6cc2c9196710102",
    "6dmTmP4Dsw8": "08f7d5f9e488835b2e2e2f33d8fa470a7f2bacb504fb38f91110349ad8d7adca",
    "6Pt3-NDxzRk": "1d86a10ded3dd98e382d5e02c07c1160efdecf3afe1bf06b14bd2044ec24be46",
    "74TEQfw6L60": "064fa185b956bb38fe2795ab2eb409f4eed4541239eeb66464e0b0b404c44d2f",
    "7D-gxaie6UI": "880adfbaedc09badf2b4bec041e0cd4fc7233553cb7644994fac0ba1c8d1117d",
    "7MFKy7DJsCY": "889eb05c89a90bf4a65b748718447e0560113c86f2b12ca0374421591fcd2042",
    "7tLtu3QT2OI": "c1bcf4cb86c691230a4020ba28cdac16e2478497186e5cff7ada4cc217be31f4",
    "7TydWUguPRU": "8da2b3416b801c2f729adc2671e62dafd69f229b233caab96f5f503cca241b06",
    "8IZvEF4Ui10": "629170c60fc26d9f5e2bfd3f7c8ef6af3466dd5de81a5515e67072fc109da965",
}


def signature(case):
    rows = sorted((r["question_id"], r["shift"], r["arm"], r["answer"],
                   r["logits"], r["position_hash"]) for r in case["rows"] if r["arm"] in ENDPOINTS)
    payload = [case["grid"], [case["indices"][k] for k in KEYS], rows]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def masks(seg, plans):
    layout = plans["equal_2"]
    slots = np.flatnonzero(~np.isin(layout, plans[BASE]))
    if len(slots) != 1600 or not np.array_equal(seg[layout[slots]], np.repeat(np.arange(8),200)):
        raise ValueError("Expected 200 extra slots in each of eight windows")
    local = slots.reshape(8,200)
    # Within each consecutive block of eight allocate one slot per control.
    # This avoids a fixed stride aliasing spatial position in the vision grid.
    rng = np.random.default_rng(20)
    spread = np.stack([rng.permutation(block) for block in slots.reshape(-1,8)]).T
    return dict(local=local, spread=spread)


def interventions(seg, plans):
    aligned = c19.interventions(seg, plans)
    specs = {name:aligned[name] for name in ENDPOINTS}
    groups = masks(seg, plans)
    for direction, name in enumerate(ENDPOINTS):
        src, coords = specs[name]
        donor, other = specs[ENDPOINTS[1-direction]]
        if not np.array_equal(coords,other) or np.count_nonzero(src!=donor)!=1600:
            raise ValueError("C19 endpoints are not a matched pair")
        for family in FAMILIES:
            for i, slots in enumerate(groups[family]):
                swapped = src.copy()
                swapped[slots] = donor[slots]
                if np.unique(swapped).size != 3500 or np.count_nonzero(swapped!=src)!=200:
                    raise ValueError("Invalid source swap")
                specs[f"{direction}_{family}_{i}"] = swapped, coords
    return specs


def schedule(seg, plans, intersection, deletion=False, budget_test=False):
    if budget_test:
        from research.visual_memory.c27_budget import schedule_groups
        return schedule_groups(c19.interventions(seg, plans), masks(seg, plans))
    specs = interventions(seg, plans)
    if deletion:
        from research.visual_memory.c25_deletion import deletion_schedule
        return deletion_schedule(specs, masks(seg, plans))
    if not intersection:
        return {a:(src,pos,range(4)) for a,(src,pos) in specs.items()}
    from research.visual_memory.c21_intersection import grid_schedule
    return grid_schedule(specs, masks(seg, plans), ENDPOINTS)


def evaluate(vid, items, model, processor, sub, option_ids, intersection=False, deletion=False, budget_test=False):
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
    specs = schedule(seg, plans, intersection, deletion, budget_test)
    if deletion:
        from research.visual_memory.c25_deletion import run
        def forward(q, shift, arm):
            src, coords, _ = specs[arm]
            features = feats.index_select(0, torch.as_tensor(src, device=device))
            score(q, shift, arm, coords, features)
            return rows[-1]["logits"]
        run(case, sorted({q for q,s in prompts}), specs, forward, torch.cuda.synchronize)
        return case
    for arm,(source,coords,shifts) in specs.items():
        if intersection and arm == "0_cell_0_0":
            check_screen(case)
        features = feats.index_select(0, torch.as_tensor(source, device=device))
        for q, shift in prompts:
            if shift in shifts:
                score(q, shift, arm, coords, features)
        del features
        if arm == ENDPOINTS[-1]:
            if signature(case) != DIGESTS[vid]:
                raise ValueError(f"{vid}: C19 anchor mismatch")
            print(vid, "C19 raw anchors verified", flush=True)
    return case


def check_screen(case):
    from research.visual_memory.c21_intersection import SCREEN_DIGESTS, screen_digest
    if screen_digest(case) != SCREEN_DIGESTS[case["video_id"]]:
        raise ValueError("C20 screen mismatch")


def validate(case, vid, items, intersection=False, deletion=False, budget_test=False):
    rows = case["rows"]
    if case["video_id"] != vid or signature(case) != DIGESTS[vid]:
        raise ValueError(f"{vid}: C19 anchor mismatch")
    grid = case["grid"]
    seg = segments(int(np.prod(grid))//4, grid[0][0])
    plans = make_plans(seg, np.asarray(case["indices"][BASE]))
    for a, idx in plans.items():
        if (len(idx) != (1900 if a == BASE else 3500) or np.any(np.diff(idx)<=0)
                or idx.tolist() != case["indices"][a]):
            raise ValueError("Invalid source indices")
    arms = schedule(seg, plans, intersection, deletion, budget_test)
    answers = {str(i["question_id"]): i["answer"] for i in items}
    expected = {(q,s,a) for q in answers for a,(_,_,shifts) in arms.items() for s in shifts}
    for r in case["rows"]:
        q, s, a = r["question_id"], r["shift"], r["arm"]
        if (q,s,a) not in expected:
            raise ValueError("Unexpected or duplicated row")
        expected.remove((q,s,a))
        x = np.asarray(r["logits"])
        gt = (LETTERS.index(answers[q]) + s) % 4
        if (x.shape != (4,) or not np.isfinite(x).all() or r["answer"] != answers[q]
                or r["correct"] != int(x.argmax() == gt) or r["pred"] != LETTERS[(int(x.argmax())-s)%4]
                or r["margin"] != x[gt]-np.delete(x,gt).max() or r["tokens"] != len(arms[a][0])):
            raise ValueError("Inconsistent score or token count")
    if expected or len(answers) != 3:
        raise ValueError("Incomplete video")
    if deletion:
        from research.visual_memory.c25_deletion import validate_deletion
        check_screen(case)
        validate_deletion(case, answers)
        return
    if budget_test:
        from research.visual_memory.c27_budget import validate_positions
        validate_positions(rows, answers)
        return
    if intersection:
        check_screen(case)
    hashes = {(r["question_id"],r["shift"],r["arm"]):r["position_hash"] for r in rows}
    for q in answers:
        for s in range(4):
            if len({hashes[q,s,a] for a in arms if s in arms[a][2]}) != 1:
                raise ValueError("Content swap changed position IDs")


def analyze_video(case):
    rows = {(r["question_id"],r["shift"],r["arm"]):r for r in case["rows"]}
    records = []
    for q in sorted({key[0] for key in rows}):
        for family in FAMILIES:
            # One joint screening decision across both swap directions.
            # The same top-of-eight rule is applied to the distributed controls.
            screen = [sum(abs(rows[q,0,f"{j}_{family}_{i}"]["margin"]-rows[q,0,a]["margin"])
                          for j,a in enumerate(ENDPOINTS))/2 for i in range(8)]
            for i in range(8):
                changes = []
                for j,a in enumerate(ENDPOINTS):
                    for shift in (1,2,3):
                        x = rows[q,shift,a]
                        y = rows[q,shift,f"{j}_{family}_{i}"]
                        delta = int(y["margin"]>0)-int(x["margin"]>0)
                        tie = any(r["logits"].count(max(r["logits"]))>1 for r in (x,y))
                        flip = x["pred"]!=y["pred"]
                        changes.append((abs(y["margin"]-x["margin"]),flip,delta>0,delta<0,tie,flip and not tie))
                values = np.array(changes)
                records.append(dict(video=case["video_id"], question=q, family=family, group=i,
                                    screen=screen[i], selected=int(screen[i]==max(screen)),
                                    held_abs_margin=float(values[:,0].mean()),
                                    flips=int(values[:,1].sum()), fixed=int(values[:,2].sum()),
                                    broken=int(values[:,3].sum()), tied=int(values[:,4].sum()),
                                    clean_flips=int(values[:,5].sum())))
    return records


def video_metrics(records):
    metrics = {}
    for family in FAMILIES:
        subset = [r for r in records if r["family"]==family]
        for label in ("top","all"):
            groups = [[r for r in subset if r["question"]==q and (label=="all" or r["selected"])]
                      for q in sorted({r["question"] for r in subset})]
            for metric in ("held_abs_margin","flips","fixed","broken","tied","clean_flips"):
                means = [np.mean([r[metric] for r in group]) for group in groups]
                scale = 1 if metric=="held_abs_margin" else 100/6
                suffix = "" if scale==1 else "_pct"
                metrics[f"{family}_{label}_{metric}{suffix}"] = float(np.mean(means)*scale)
    for metric in ("held_abs_margin","flips_pct"):
        metrics["top_gap_"+metric] = metrics["local_top_"+metric]-metrics["spread_top_"+metric]
        metrics["local_lift_"+metric] = metrics["local_top_"+metric]-metrics["local_all_"+metric]
    return metrics


def summarize(results,out):
    records, videos = [], []
    for case in results:
        v = case["video_id"]
        split = "replay8" if REFERENCES[v][0] else "dev24"
        groups = analyze_video(case)
        records.extend(dict(split=split,**r) for r in groups)
        videos.append(dict(video=v,split=split,**video_metrics(groups)))
    for name,data in (("groups",records),("per_video",videos)):
        with (out/f"{name}.csv").open("w",newline="",encoding="utf8") as f:
            w = csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    summary = {}
    for split in ("dev24","replay8"):
        rows = [r for r in videos if r["split"]==split]
        if not rows:
            continue
        stats = {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("video","split")}
        gap = np.array([r["top_gap_held_abs_margin"] for r in rows])
        stats.update(videos=len(rows),local_higher=int((gap>0).sum()),spread_higher=int((gap<0).sum()))
        if split=="dev24" and len(rows)==24:
            rng = np.random.default_rng(20)
            boot = rng.choice(gap,size=(10000,24)).mean(1)
            null = (rng.choice([-1,1],size=(100000,24))*gap).mean(1)
            stats["gap_ci95"] = np.quantile(boot,[.025,.975]).tolist()
            stats["gap_p"] = (1+int((abs(null)>=abs(gap.mean())-1e-10).sum()))/100001
            stats["leave_one_out_range"] = [float((gap.sum()-x)/23) for x in (gap.max(),gap.min())]
        summary[split] = stats
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--budget-test", action="store_true", help="Run C27")
    modes.add_argument("--deletion", action="store_true", help="Run C25")
    modes.add_argument("--intersection", action="store_true", help="Run C21")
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
                offsets=[0.25,0.5,0.75], reference="518e9e5", swapped=200, mask_seed=20,
                screen_shift=0, held_shifts=[1,2,3], screen_uses_labels=True,
                primary="dev24 held absolute margin change, top local minus top spread, video paired")
    analyze = summarize
    if args.intersection:
        from research.visual_memory import c21_intersection as c21
        analyze = c21.summarize
        meta.update(reference="8cc6dde", swapped=25, screen_swapped=200,
                    grid_sha256=hashlib.sha256(Path(c21.__file__).read_bytes()).hexdigest(),
                    primary="dev24 held absolute margin change, intersection minus mean of row and column controls, video paired")
    if args.deletion:
        from research.visual_memory import c25_deletion as c25
        analyze = c25.summarize
        meta.update(reference="8cc6dde", selector="C24 direction 0, equal ties",
                    screen_uses_labels=False, deleted=25, held_budget=3475,
                    deletion_sha256=hashlib.sha256(Path(c25.__file__).read_bytes()).hexdigest(),
                    primary="dev24 held accuracy pp, delete matched control minus delete selected, paired by video",
                    random_control="exact uniform expectation over all 64 cells")
    if args.budget_test:
        from research.visual_memory import c27_budget as c27
        analyze = c27.summarize
        meta.update(reference="847eaa7", screen_shift=None, screen_uses_labels=False,
                    swapped=0, deleted=200, held_budget=3300, candidates_per_family=8,
                    budget_sha256=hashlib.sha256(Path(c27.__file__).read_bytes()).hexdigest(),
                    primary="dev24 per-family hindsight best minus uniform accuracy pp, fixed cell over shifts 1-3",
                    oracle_uses_labels=True)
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
                validate(result, q, items, args.intersection, args.deletion, args.budget_test)
            else:
                print("Evaluating", q, flush=True)
                torch.cuda.reset_peak_memory_stats()
                result = evaluate(q, items, model, processor, sub, option_ids, args.intersection, args.deletion, args.budget_test)
                result["peak_bytes"] = torch.cuda.max_memory_allocated()
                validate(result, q, items, args.intersection, args.deletion, args.budget_test)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
                tmp.replace(path)
            results.append(result)
            print(f"[{len(results)}/{len(videos)}] {q}: {len(result['rows'])} scores", flush=True)
    summary = analyze(results, out)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(summary["dev24"], indent=2))


if __name__ == "__main__":
    main()
