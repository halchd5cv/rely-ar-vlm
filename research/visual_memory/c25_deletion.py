"""C25: equal-budget deletion after a label-free, timed C24 screen."""
import csv
import time

import numpy as np

from research.visual_memory import c20_localization as c


def deletion_schedule(specs, groups):
    arms = {a:(src,pos,range(4) if a in c.ENDPOINTS else (0,))
            for a,(src,pos) in specs.items()}
    for i,k in np.ndindex(8,8):
        slots = np.intersect1d(groups["local"][i], groups["spread"][k])
        if len(slots) != 25:
            raise ValueError("Invalid cell")
        for j,a in enumerate(c.ENDPOINTS):
            src,pos = specs[a]
            # Remove identical slots from features and original T33 coordinates.
            arms[f"{j}_drop_{i}_{k}"] = np.delete(src,slots),np.delete(pos,slots),(1,2,3)
    return arms


def select(fetch):
    cache = {}

    def get(a):
        if a not in cache:
            cache[a] = np.asarray(fetch(a),float)
        return cache[a]

    def top(j,family,indices):
        base = get(c.ENDPOINTS[j])
        delta = np.array([get(f"{j}_{family}_{i}")-base for i in indices])
        dist = np.linalg.norm(delta-delta.mean(axis=1,keepdims=True),axis=1)
        return [i for i,x in zip(indices,dist) if x == dist.max()]

    winners = [top(0,f,range(8)) for f in c.FAMILIES]
    for i,f in enumerate(c.FAMILIES):
        if len(winners[i]) > 1:
            winners[i] = top(1,f,winners[i])
    return dict(rows=winners[0],cols=winners[1],calls=len(cache))


def run(case, questions, specs, forward, sync):
    # Time actual adaptive selection separately from extra calls for the C20 audit.
    case["selection"] = {}
    for q in questions:
        sync()
        start = time.perf_counter()
        selected = select(lambda a: forward(q,0,a))
        sync()
        selected["seconds"] = time.perf_counter()-start
        case["selection"][q] = selected
    seen = {(r["question_id"],r["arm"]) for r in case["rows"]}
    for a,(_,_,shifts) in specs.items():
        if 0 in shifts:
            for q in questions:
                if (q,a) not in seen:
                    forward(q,0,a)
    c.check_screen(case)
    for a in c.ENDPOINTS:
        for q in questions:
            for s in (1,2,3):
                forward(q,s,a)
    if c.signature(case) != c.DIGESTS[case["video_id"]]:
        raise ValueError("C19 anchor mismatch")
    sync()
    start = time.perf_counter()
    for a,(_,_,shifts) in specs.items():
        if 0 not in shifts:
            for q in questions:
                for s in shifts:
                    forward(q,s,a)
    sync()
    case["deletion_seconds"] = time.perf_counter()-start


def validate_deletion(case, answers):
    rows = {(r["question_id"],r["shift"],r["arm"]):r for r in case["rows"]}
    if len(rows)!=1272 or set(case["selection"])!=set(answers):
        raise ValueError("Incomplete deletion run")
    for q in answers:
        expected = select(lambda a:rows[q,0,a]["logits"])
        saved = case["selection"][q]
        if any(saved[k]!=v for k,v in expected.items()):
            raise ValueError("Screen replay mismatch")
        for s in (1,2,3):
            positions = [{rows[q,s,f"{j}_drop_{i}_{k}"]["position_hash"] for j in (0,1)}
                         for i,k in np.ndindex(8,8)]
            if any(len(pair)!=1 for pair in positions) or len(set.union(*positions))!=64:
                raise ValueError("Deletion position mismatch")


def analyze_video(case):
    rows = {(r["question_id"],r["shift"],r["arm"]):r for r in case["rows"]}
    v = case["video_id"]
    split = "replay8" if c.REFERENCES[v][0] else "dev24"
    for q,sel in case["selection"].items():
        u,w = [np.isin(np.arange(8),idx)/len(idx) for idx in (sel["rows"],sel["cols"])]
        # Equal weight to every tied pair. Matched deletions retain the selected cell.
        hit = np.outer(u,w)
        matched = (np.outer(u,1-w)+np.outer(1-u,w))/14
        rec = dict(video=v,split=split,question=q,calls=sel["calls"],screen_s=sel["seconds"],
                   deletion_s=case["deletion_seconds"]/1152)
        for key,scale in (("correct",100),("margin",1)):
            def value(a):
                return scale*np.mean([rows[q,s,a][key] for s in (1,2,3)])
            grid = np.array([[np.mean([value(f"{j}_drop_{i}_{k}") for j in (0,1)])
                              for k in range(8)] for i in range(8)])
            rec[key+"_full"] = np.mean([value(a) for a in c.ENDPOINTS])
            rec[key+"_drop_selected"] = (hit*grid).sum()
            rec[key+"_drop_matched"] = (matched*grid).sum()
            rec[key+"_drop_random"] = grid.mean()
            rec[key+"_gain"] = ((matched-hit)*grid).sum()
            rec[key+"_vs_random"] = (matched*grid).sum()-grid.mean()
        yield rec


def summarize(results,out):
    records = [r for case in results for r in analyze_video(case)]
    with (out/"questions.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {}
    for split in ("dev24","replay8"):
        group = [r for r in records if r["split"]==split]
        videos = sorted({r["video"] for r in group})
        n = len(videos)
        if not n:
            continue
        stats = summary[split] = dict(videos=n)
        rng = np.random.default_rng(25)
        sample = rng.integers(n,size=(10000,n))
        for key in list(group[0])[3:]:
            x = np.array([np.mean([r[key] for r in group if r["video"]==v]) for v in videos])
            stats[key] = float(x.mean())
            if n==24 and key.endswith(("_gain","_vs_random")):
                stats[key+"_ci95"] = np.quantile(x[sample].mean(1),[.025,.975]).tolist()
            if n==24 and key=="correct_gain":
                null = (rng.choice([-1,1],size=(100000,n))*x).mean(1)
                stats["p"] = (1+int((abs(null)>=abs(x.mean())-1e-10).sum()))/100001
                stats["positive"] = int((x>1e-10).sum())
    return summary
