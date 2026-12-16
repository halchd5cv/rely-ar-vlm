"""C27: delete 200 extra slots, compare eight choices within each family."""
import csv

import numpy as np

from research.visual_memory.c20_localization import ENDPOINTS, FAMILIES, REFERENCES


def schedule_groups(specs, groups):
    arms = {a:(*specs[a],range(4)) for a in ENDPOINTS}
    for family in FAMILIES:
        for i,slots in enumerate(groups[family]):
            for j,a in enumerate(ENDPOINTS):
                src,pos = specs[a]
                # Keep original coordinates for every surviving slot.
                arms[f"{j}_drop_{family}_{i}"] = np.delete(src,slots),np.delete(pos,slots),(1,2,3)
    return arms


def validate_positions(rows, answers):
    hashes = {(r["question_id"],r["shift"],r["arm"]):r["position_hash"] for r in rows}
    for q in answers:
        for s in (1,2,3):
            pairs = [{hashes[q,s,f"{j}_drop_{family}_{i}"] for j in (0,1)}
                     for family in FAMILIES for i in range(8)]
            if any(len(pair)!=1 for pair in pairs) or len(set.union(*pairs))!=16:
                raise ValueError("Unexpected C27 deletion coordinates")


def metrics(x,base):
    # [endpoint, candidate, shift]. Hindsight only. One choice across all shifts.
    means = x.mean(axis=2)
    best = means.max(axis=1)
    changed = x != base
    return dict(full=100*base.mean(), random=100*x.mean(), best=100*best.mean(),
                worst=100*means.min(axis=1).mean(), gain_pp=100*(best-means.mean(axis=1)).mean(),
                shared_best=100*means.mean(axis=0).max(),
                change_pct=100*changed.mean(), affected_pct=100*int(changed.any()),
                improvable_pct=100*int(np.any(best>base.mean(axis=2).ravel())))


def analyze_video(case, *, reference25=False):
    """For local C25 comparison, vary one grid axis at a time, averaging 8 panels."""
    rows = {(r["question_id"],r["arm"],r["shift"]):r["correct"] for r in case["rows"]}
    v = case["video_id"]
    split = "replay8" if REFERENCES[v][0] else "dev24"
    for q in sorted({key[0] for key in rows}):
        base = np.array([[[rows[q,a,s] for s in (1,2,3)]] for a in ENDPOINTS])
        for family in FAMILIES:
            panels = []
            for k in range(8 if reference25 else 1):
                def arm(j,i):
                    if not reference25:
                        return f"{j}_drop_{family}_{i}"
                    row,col = (i,k) if family=="local" else (k,i)
                    return f"{j}_drop_{row}_{col}"
                x = np.array([[[rows[q,arm(j,i),s] for s in (1,2,3)]
                               for i in range(8)] for j in (0,1)])
                panels.append(metrics(x,base))
            yield dict(video=v,split=split,question=q,family=family,
                       **{key:np.mean([p[key] for p in panels]) for key in panels[0]})


def summarize(results,out):
    records = [r for case in results for r in analyze_video(case)]
    with (out/"questions.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    summary = {}
    for split in ("dev24","replay8"):
        videos = sorted({r["video"] for r in records if r["split"]==split})
        if not videos:
            continue
        stats = summary[split] = dict(videos=len(videos))
        sample = np.random.default_rng(27).integers(len(videos),size=(10000,len(videos)))
        for family in FAMILIES:
            group = [r for r in records if r["split"]==split and r["family"]==family]
            stats[family] = {}
            for key in list(group[0])[4:]:
                x = np.array([np.mean([r[key] for r in group if r["video"]==v]) for v in videos])
                stats[family][key] = float(x.mean())
                if len(videos)==24 and key in ("gain_pp","affected_pct"):
                    stats[family][key+"_ci95"] = np.quantile(x[sample].mean(1),[.025,.975]).tolist()
    return summary
