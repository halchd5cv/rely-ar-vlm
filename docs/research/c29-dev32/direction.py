"""C29: signed shift-zero swap response vs held deletion, per endpoint."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0,str(repo))
from research.visual_memory.c20_localization import ENDPOINTS, FAMILIES, REFERENCES
root = repo/"research/results/baselines_2026"


def margin(z,k):
    return z[k]-max(z[:k]+z[k+1:])


def screen(scores,family):
    # Only shift-zero logits. Keep the original semantic option even if it loses.
    signed,absolute = [],[]
    for j,a in enumerate(ENDPOINTS):
        z = scores[a]
        k = z.index(max(z))
        swaps = [scores[f"{j}_{family}_{i}"] for i in range(8)]
        signed.append([margin(y,k)-margin(z,k) for y in swaps])
        dx = np.array(swaps)-z
        absolute.append(np.linalg.norm(dx-dx.mean(axis=1,keepdims=True),axis=1))
    return np.array(signed),np.mean(absolute,axis=0)


def analyze(v):
    old,new = [json.loads((root/f"{run}_dev32/case_{v}.json").read_bytes()) for run in ("c20","c27")]
    assert old["indices"]==new["indices"] and old["grid"]==new["grid"]
    rows = {(r["question_id"],r["arm"],r["shift"]):r for r in new["rows"]}
    assert len(rows)==312
    for r in old["rows"]:
        if r["arm"] in ENDPOINTS:
            assert rows[r["question_id"],r["arm"],r["shift"]]==r
    for q in sorted({k[0] for k in rows}):
        scores = {r["arm"]:r["logits"] for r in old["rows"]
                  if r["question_id"]==q and r["shift"]==0}
        assert len(scores)==34
        for f in FAMILIES:
            signed,absolute = screen(scores,f)
            for j,a in enumerate(ENDPOINTS):
                z = scores[a]
                orig = z.index(max(z))
                masks = dict(random=np.ones(8),low=absolute==absolute.min(),high=absolute==absolute.max(),
                             top=signed[j]==signed[j].max(),bottom=signed[j]==signed[j].min())
                for s in (1,2,3):
                    x = rows[q,a,s]
                    k = (orig+s)%4
                    data = []
                    for i in range(8):
                        y = rows[q,f"{j}_drop_{f}_{i}",s]
                        dm = y["margin"]-x["margin"]
                        dp = margin(y["logits"],k)-margin(x["logits"],k)
                        credit = int(y["margin"]>=0)/y["logits"].count(max(y["logits"]))
                        data.append([dp,dm,dm>0,dm<0,y["correct"],credit])
                    rec = dict(video=v,question=q,split="replay8" if REFERENCES[v][0] else "dev24",
                               family=f,endpoint=j,shift=s,correct=x["correct"],
                               orig_correct=rows[q,a,0]["correct"],orig_tie=int(z.count(max(z))>1),same_pred=int(x["pred"]==rows[q,a,0]["pred"]),
                               signed_range=float(np.ptp(signed[j])))
                    for name,mask in masks.items():
                        values = np.average(data,axis=0,weights=mask)
                        for metric,value in zip(("pred","gold","up","down","acc","credit"),values):
                            rec[name+"_"+metric] = value
                    yield rec


def summarize(group):
    stats = {}
    for correct in (0,1):
        g = [r for r in group if r["correct"]==correct]
        part = stats["right" if correct else "wrong"] = dict(n=len(g))
        for arm in ("random","low","high","top","bottom"):
            part[arm] = {k:float(np.mean([r[arm+"_"+k] for r in g])) for k in ("gold","up","down")}
            part[arm]["flipped"] = float(sum(abs(r[arm+"_acc"]-correct) for r in g))
    for correct in (0,1):
        g = [r for r in group if r["orig_correct"]==correct]
        stats["original_"+str(correct)] = dict(
            n=len(g), top_minus_bottom_gold=float(np.mean([r["top_gold"]-r["bottom_gold"] for r in g])),
            top_minus_bottom_pp=100*float(np.mean([r["top_acc"]-r["bottom_acc"] for r in g])))
    videos = sorted({r["video"] for r in group})
    sample = np.random.default_rng(29).integers(len(videos),size=(10000,len(videos)))
    for name in ("random","top","bottom"):
        stats[name+"_accuracy"] = 100*float(np.mean([r[name+"_acc"] for r in group]))
    for left,right in (("top","bottom"),("top","random"),("bottom","random")):
        for key in ("pred","gold","acc","credit"):
            scale = 100 if key in ("acc","credit") else 1
            x = np.array([np.mean([r[left+"_"+key]-r[right+"_"+key] for r in group
                                   if r["video"]==v])*scale for v in videos])
            stats[f"{left}_{right}_{key}"] = [float(x.mean()),*np.quantile(x[sample].mean(1),[.025,.975]).tolist()]
    stats["orig_tie_pct"] = 100*float(np.mean([r["orig_tie"] for r in group]))
    stats["same_pred_pct"] = 100*float(np.mean([r["same_pred"] for r in group]))
    stats["flat_pct"] = 100*float(np.mean([r["signed_range"]==0 for r in group]))
    return stats


def main():
    for run in ("c20","c27"):
        for line in (out.parent/f"{run}-dev32"/"SHA256SUMS").read_text().splitlines():
            digest,name = line.split()
            assert hashlib.sha256((root/f"{run}_dev32"/name).read_bytes()).hexdigest()==digest
    records = [r for v in sorted(REFERENCES) for r in analyze(v)]
    assert len(records)==1152
    with (out/"diagnostics.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    ref = json.loads((out.parent/"c28-dev32/summary.json").read_bytes())
    summary = {}
    for split in ("dev24","replay8"):
        for f in FAMILIES:
            name = split+"_"+f
            g = [r for r in records if r["split"]==split and r["family"]==f]
            stats = summary[name] = summarize(g)
            for arm in ("random","low","high"):
                for status,label in (("right","broken"),("wrong","fixed")):
                    assert np.isclose(stats[status][arm]["flipped"],ref[name][arm+"_"+label])
            print(name)
            for k,val in stats.items():
                if k in ("right","wrong") and split=="dev24":
                    print(k,val["n"],{a:np.round(list(b.values()),4).tolist() for a,b in val.items() if a!="n"})
                if k in ("top_bottom_pred","top_bottom_gold","top_bottom_acc","top_random_acc",
                         "bottom_random_acc","top_random_credit","random_accuracy","top_accuracy",
                         "bottom_accuracy","flat_pct","orig_tie_pct","same_pred_pct"):
                    print(k,np.round(val,5))
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
