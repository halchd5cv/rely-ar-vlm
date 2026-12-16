"""C28: C20 shift-zero screen, C27 held deletion, tied choices equally weighted."""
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


def select(scores, family):
    delta = np.array([[scores[f"{j}_{family}_{i}"]-scores[a]
                       for j,a in enumerate(ENDPOINTS)] for i in range(8)])
    z = delta-delta.mean(axis=2,keepdims=True)
    sensitivity = np.linalg.norm(z,axis=2).mean(axis=1)
    return [np.flatnonzero(sensitivity==f(sensitivity)).tolist() for f in (min,max)]


def analyze(v, ref, check):
    old,new = [json.loads((root/f"{run}_dev32/case_{v}.json").read_bytes()) for run in ("c20","c27")]
    assert old["indices"]==new["indices"] and old["grid"]==new["grid"]
    rows = {(r["question_id"],r["arm"],r["shift"]):r for r in new["rows"]}
    assert len(rows)==312
    for r in old["rows"]:
        if r["arm"] in ENDPOINTS:
            assert rows[r["question_id"],r["arm"],r["shift"]]==r
    for q in sorted({k[0] for k in rows}):
        scores = {r["arm"]:np.array(r["logits"],float) for r in old["rows"]
                  if r["question_id"]==q and r["shift"]==0}
        assert len(scores)==34
        for f,key in zip(FAMILIES,("rows","cols")):
            low,high = select(scores,f)
            assert high==json.loads(ref[v,q][key])
            split = "replay8" if REFERENCES[v][0] else "dev24"
            rec = dict(video=v,question=q,split=split,family=f,low=low,high=high)
            # Six comparisons per question: two endpoints x three held rotations.
            data = np.zeros((8,6))
            for j,a in enumerate(ENDPOINTS):
                for s in (1,2,3):
                    x = rows[q,a,s]
                    for i in range(8):
                        y = rows[q,f"{j}_drop_{f}_{i}",s]
                        assert y["tokens"]==3300
                        delta = y["correct"]-x["correct"]
                        credit = int(y["margin"]>=0)/y["logits"].count(max(y["logits"]))
                        dm = y["margin"]-x["margin"]
                        data[i] += [100*y["correct"]/6,delta>0,delta<0,100*credit/6,dm/6,abs(dm)/6]
            for label,idx in (("low",low),("high",high),("random",list(range(8)))):
                for name,val in zip(("accuracy","fixed","broken","tie_credit","margin_change","abs_change"),
                                    data[idx].mean(axis=0)):
                    rec[label+"_"+name] = val
            assert np.isclose(rec["random_accuracy"],float(check[v,q,f]["random"]))
            for label in ("low","high"):
                rec[label+"_gain"] = rec[label+"_accuracy"]-rec["random_accuracy"]
                rec[label+"_tie_gain"] = rec[label+"_tie_credit"]-rec["random_tie_credit"]
                assert np.isclose(rec[label+"_accuracy"]-float(check[v,q,f]["full"]),
                                  100*(rec[label+"_fixed"]-rec[label+"_broken"])/6)
            rec["low_minus_high"] = rec["low_accuracy"]-rec["high_accuracy"]
            yield rec


def summarize(group,n):
    videos = sorted({r["video"] for r in group})
    assert len(videos)==n and len(group)==3*n
    rng = np.random.default_rng(28)
    sample = rng.integers(n,size=(10000,n))
    stats = {k+"_ties":sum(len(r[k])>1 for r in group) for k in ("low","high")}
    for k in list(group[0])[6:]:
        x = np.array([np.mean([r[k] for r in group if r["video"]==v]) for v in videos])
        stats[k] = float(sum(r[k] for r in group) if k.endswith(("_fixed","_broken")) else x.mean())
        if k.endswith("_gain") or k=="low_minus_high":
            stats[k+"_ci95"] = np.quantile(x[sample].mean(1),[.025,.975]).tolist()
        if k=="low_gain":
            stats["positive"] = int((x>1e-9).sum())
            stats["negative"] = int((x< -1e-9).sum())
            if n==24:
                null = (rng.choice([-1,1],size=(100000,n))*x).mean(1)
                stats["p"] = (1+int((abs(null)>=abs(x.mean())-1e-10).sum()))/100001
    return stats


def main():
    for run in ("c20","c27"):
        for line in (out.parent/f"{run}-dev32"/"SHA256SUMS").read_text().splitlines():
            digest,name = line.split()
            assert hashlib.sha256((root/f"{run}_dev32"/name).read_bytes()).hexdigest()==digest
    with (out.parent/"c22-dev32/questions.csv").open() as f:
        ref = {(r["video"],r["question"]):r for r in csv.DictReader(f)}
    with (root/"c27_dev32/questions.csv").open() as f:
        check = {(r["video"],r["question"],r["family"]):r for r in csv.DictReader(f)}
    records = [r for v in sorted(REFERENCES) for r in analyze(v,ref,check)]
    assert len(records)==192
    with (out/"questions.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    summary = {}
    for split,n in (("dev24",24),("replay8",8)):
        for family in FAMILIES:
            group = [r for r in records if r["split"]==split and r["family"]==family]
            stats = summary[split+"_"+family] = summarize(group,n)
            print(split,family,{k:np.round(x,5).tolist() for k,x in stats.items()
                                if split=="dev24" or k in ("low_accuracy","random_accuracy","low_gain_ci95")})
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
