"""C31 per-video accounting. Accuracy and paired differences use percentage points."""
import csv

import numpy as np


def per_video(case):
    scores = {(r["arm"],r["question_id"],r["shift"]):r for r in case["rows"]}
    keys = sorted({(q,s) for a,q,s in scores})
    def correct(arm):
        return np.array([scores[arm,q,s]["correct"] for q,s in keys])
    full = correct("full")
    for arm,p in case["profiles"].items():
        rows = [scores[arm,q,s] for q,s in keys]
        cap = rows[0]["tokens"]
        y = correct(arm)
        cost = case["encode_s"]+p["write_s"]
        qa = case["prompt_s"]+p["query_s"]
        yield dict(video=case["video"],split=case["split"],arm=arm,tokens=cap,
                   keep_pct=100*cap/case["n"],accuracy=100*y.mean(),
                   strict_accuracy=100*np.mean([r["margin"]>0 for r in rows]),
                   margin=np.mean([r["margin"] for r in rows]),
                   fixed_vs_full=int((y>full).sum()),broken_vs_full=int((y<full).sum()),
                   encode_s=case["encode_s"],write_s=p["write_s"],question_s=qa,
                   lm_ms=np.mean([r["lm_ms"] for r in rows]),
                   estimated_single_s=cost+qa,estimated_three_s=cost+3*qa,
                   peak_gib=max(case["encoder_peak"],p["peak_bytes"])/2**30,
                   post_encoder_peak_gib=p["peak_bytes"]/2**30)


def summarize(cases,out,status):
    rows = [r for case in cases for r in per_video(case)]
    with (out/"per_video.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(reserve_status=status)
    for split in sorted({r["split"] for r in rows}):
        data = {(r["video"],r["arm"]):r for r in rows if r["split"]==split}
        videos = sorted({v for v,a in data})
        arms = sorted({a for v,a in data})
        n = len(videos)
        rng = np.random.default_rng(31)
        sample = rng.integers(n,size=(10000,n))
        stats = result[split] = dict(videos=n,questions=3*n,means={},paired={})
        def values(a,k):
            return np.array([data[v,a][k] for v in videos])
        for a in arms:
            stats["means"][a] = {k:float(values(a,k).mean()) for k in list(rows[0])[3:]}
            if not a.startswith("coverage_merge_"):
                continue
            cap = a.split("_")[-1]
            for ref in ["full"]+[b for b in arms if b!=a and b.endswith("_"+cap)]:
                diff = {}
                for key in ("accuracy","strict_accuracy","margin","estimated_three_s","peak_gib"):
                    x = values(a,key)-values(ref,key)
                    diff[key] = float(x.mean())
                    if n>=2:
                        diff[key+"_ci95"] = np.quantile(x[sample].mean(1),[.025,.975]).tolist()
                    if key=="accuracy":
                        diff["wins"] = int((x>1e-9).sum())
                        diff["losses"] = int((x< -1e-9).sum())
                        if split=="reserve" and ref=="stream_merge_3500" and n>=2:
                            null = (rng.choice([-1,1],size=(100000,n))*x).mean(1)
                            diff["p"] = (1+int((abs(null)>=abs(x.mean())-1e-10).sum()))/100001
                stats["paired"][a+" minus "+ref] = diff
    return result
