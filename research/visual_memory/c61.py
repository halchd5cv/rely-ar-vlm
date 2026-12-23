"""C61: paired block-order and local repetition interventions on C60 frames."""
import json
import os
import random
import sys
from itertools import groupby
from pathlib import Path

import numpy as np

from research.visual_memory import c58, c60, c60_data as oracle
from research.visual_memory.c58 import b, checkpoint, data

SOURCE = "c60_oracle_46341283537e"
RUN_SHA = "006800f5798a22760d554b2436f9f1a0f4b4a4edccf30043f5c84f7ff42bda9d"
CASES_SHA = "a41d3c35d0930678e17c51027a769b9dc45799325cff5f8ad4651359a41cde57"
INDEX_SHA = "c02df275c5d375417a84319fc0d8c0e9f9a8c5425074ba55bff9121f891dcc22"
FRAMES_SHA = "27d68992f5b9ee49280a6e89f55efcb48ef5e41044f3d8578db82c5fc157bfa7"
ARMS = ("N", "R", "NS", "RS", "C")
PAIRS = (("N","NS"), ("N","R"), ("R","C"), ("N_order","R_order"))


def digest(obj):
    return b.digest(json.dumps(obj, sort_keys=True).encode())


def plan(q, sample, targets):
    native, cached = sample["native"], sample["cached"]
    n = len(native)
    if not (76 <= n <= 100 and n%4 == 0 and n == len(cached) == len(targets)
            and cached == sorted(cached) and native == sorted(native)):
        raise ValueError("Invalid C60 sequence "+q)
    # Lower median within each run, before shuffling. No answer or option order.
    reps = []
    for _, run in groupby(range(n), key=cached.__getitem__):
        positions = list(run)
        reps.extend([positions[(len(positions)-1)//2]]*len(positions))
    repeat = [native[i] for i in reps]
    blocks = list(range(n//4))
    orders = []
    for seed in range(3):
        order = blocks.copy()
        random.Random(f"C61/{q}/{seed}").shuffle(order)
        orders.append(order)
    seq = {"N":[native], "R":[repeat], "C":[cached]}
    for arm in ("N","R"):
        frames = seq[arm][0]
        seq[arm+"S"] = [[f for i in order for f in frames[4*i:4*i+4]] for order in orders]
        for order, shuffled in zip(orders, seq[arm+"S"]):
            if (sorted(order)!=blocks or sorted(shuffled)!=sorted(frames)
                    or any(shuffled[4*j:4*j+4]!=frames[4*i:4*i+4] for j,i in enumerate(order))):
                raise ValueError("Block drift "+q)
    times = {"N":sample["native_ms"], "C":sample["cached_ms"],
             "R":[sample["native_ms"][i] for i in reps]}
    stats = dict(frames=n, tokens=n*30, collisions=len(set(cached))-len(set(repeat)),
                 fixed_block_fraction=float(np.mean(np.asarray(orders)==blocks)))
    for a, ms in times.items():
        frames = seq[a][0]
        stats[a+"_unique"] = len(set(frames))
        stats[a+"_mae_ms"] = float(np.mean(np.abs(np.subtract(ms,targets))))
        # Count repeated block memberships beyond the first block of each frame.
        stats[a+"_cross_block"] = len({(i//4,f) for i,f in enumerate(frames)})-len(set(frames))
    return seq, dict(orders=orders, representatives=reps, stats=stats)


def prepare(cache):
    # Read only. Never call a downloader or a video decoder, even on cache miss.
    raw = (cache/data.QA).read_bytes()
    groups, ann = data.cohort(raw), oracle.annotations(raw)
    hashes, indices = {}, {}
    root = cache/"c60_oracle_v1"
    for vid, items in groups.items():
        hashes[vid] = data.reserve.data31.frame_digest(data.frames.paths(cache,vid))
        index = indices[vid] = checkpoint(root/vid,"index")
        files = [root/vid/f"{i}.jpg" for i in sorted(set(index["native"]))]
        if (hashes[vid]!=json.loads((cache/vid/"frames.sha256").read_bytes())
                or data.reserve.data31.frame_digest(files)!=index["digest"]):
            raise ValueError("Damaged frame cache "+vid)
        for item in items:
            q = item["question_id"]
            targets = ann[q]["targets"]
            plan(q,oracle.sampling(index,targets),targets)
    if digest(hashes)!=FRAMES_SHA or digest(indices)!=INDEX_SHA:
        raise ValueError("C61 requires the frozen C60 frame caches")
    print("C61 READY: 31 videos, 154 questions, both caches verified", flush=True)
    return groups, hashes


def previous(src, meta):
    if not (src/"run.json").exists():
        return {}
    run = checkpoint(src,"run")
    if b.digest((src/"run.json").read_bytes())!=RUN_SHA:
        raise ValueError("Unexpected C60 run")
    if run!=dict(meta,commit=run["commit"]):
        return {}
    cases = {vid:checkpoint(src,"case_"+vid) for vid in meta["frames"]}
    if digest(cases)!=CASES_SHA:
        raise ValueError("C60 prediction drift")
    return cases


def evaluator(out, meta):
    cache = Path(os.getenv("DATA_ROOT","/root/autodl-tmp/datasets"))/"c58_herbench"
    root = cache/"c60_oracle_v1"
    ann = oracle.annotations((cache/data.QA).read_bytes())
    old = previous(out.parent/SOURCE,meta)
    config = dict(source=CASES_SHA if old else None)
    if checkpoint(out,"reuse",lambda:config)!=config:
        raise ValueError("Resume source changed")
    print("C61 N/C:", SOURCE if old else "recompute", flush=True)

    def evaluate(vid, items, runtime):
        index = checkpoint(root/vid,"index")
        records = {}
        for item in items:
            q = item["question_id"]
            targets = ann[q]["targets"]
            sample = oracle.sampling(index,targets)
            seq, control = plan(q,sample,targets)
            prompts = c58.prompts(item["question"],item["options"])
            logits = {}
            if old:
                r = old[vid]["records"][q]
                if r["sampling"]!=sample:
                    raise ValueError("C60 sample drift "+q)
                logits = {"N":[r["logits"]["native"]], "C":[r["logits"]["cached"]]}
            for a in ARMS:
                if a in logits:
                    continue
                logits[a] = []
                for frames in seq[a]:
                    paths = [items[0]["frame_paths"][i] if a=="C" else str(root/vid/f"{i}.jpg")
                             for i in frames]
                    encoded = c60.encode(paths,runtime)
                    logits[a].append([c60.score(prompts[i],runtime,encoded) for i in range(5)])
                    del encoded
            records[q] = dict(logits=logits,control=control)
        return dict(video=vid,index=index,records=records)
    return evaluate


def summarize(people, groups):
    # Compute paired order effects before resampling, keeping each person intact.
    extended = {}
    for person, videos in people.items():
        extended[person] = [np.vstack((v,v[0]-v[2],v[1]-v[3])) for v in videos]
    names = ARMS+("N_order","R_order")
    result = c58.paired_summary(extended,groups,names,PAIRS,{})
    result.pop("different_masks")
    for k in names[-2:]:
        result["accuracy"].pop(k)
    result["participant_deltas"] = {}
    for person, videos in extended.items():
        x = np.mean(videos,axis=0)[:,0]
        result["participant_deltas"][person] = {
            a+"-"+ref:float(x[names.index(a)]-x[names.index(ref)]) for a,ref in PAIRS}
    return result


def audit(out):
    raw = (out/data.QA).read_bytes()
    groups, ann = data.cohort(raw), oracle.annotations(raw)
    people, stats, indices = {}, [], {}
    for vid, items in groups.items():
        case = checkpoint(out,"case_"+vid)
        indices[vid] = case["index"]
        if case["video"]!=vid or set(case["records"])!={i["question_id"] for i in items}:
            raise ValueError("Case drift "+vid)
        scores = []
        for item in items:
            q = item["question_id"]
            targets = ann[q]["targets"]
            seq, control = plan(q,oracle.sampling(indices[vid],targets),targets)
            r = case["records"][q]
            logits = r["logits"]
            if r["control"]!=control or set(logits)!=set(ARMS):
                raise ValueError("Control drift "+q)
            stats.append(control["stats"])
            gt = data.LETTERS.index(item["answer"])
            row = []
            for a in ARMS:
                if np.shape(logits[a])!=(len(seq[a]),5,5):
                    raise ValueError("Missing seed or rotation "+q)
                row.append(np.mean([c58.credit(v,(gt+i)%5) for seed in logits[a]
                                    for i,v in enumerate(seed)],axis=0))
            scores.append(row)
        people.setdefault(vid.split("-")[0],[]).append(np.mean(scores,axis=0))
    if digest(indices)!=INDEX_SHA or digest(checkpoint(out,"run")["frames"])!=FRAMES_SHA:
        raise ValueError("Frame provenance drift")
    result = summarize(people,groups)
    result["question_means"] = {k:float(np.mean([s[k] for s in stats])) for k in stats[0]}
    result["reuse"] = checkpoint(out,"reuse")
    return result


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["--audit"]:
        if audit(out)!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("Summary drift")
        print("C61 verified")
    elif sys.argv[2:] in ([], ["--prepare"]):
        c58.run(out,bool(sys.argv[2:]),prepare_data=prepare,prepare_evaluator=evaluator,
                audit_fn=audit,commit_var="C61_COMMIT")
    else:
        raise ValueError("Unknown arguments")
