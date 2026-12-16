"""C30 offline reliability, rotation transfer and fixed deletion policies."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0,str(repo))
sys.path.insert(0,str(out.parent/"c29-dev32"))
from direction import ENDPOINTS, FAMILIES, REFERENCES, screen
root = repo/"research/results/baselines_2026"
arms = ("random","top","bottom","confidence","stable","both","oracle","best_pair")


def signals(z, j):
    x = np.asarray(z[ENDPOINTS[j]])
    k = x.argmax()
    p = 1/np.exp(x-x.max()).sum()
    same = np.mean([np.argmax(z[f"{j}_{f}_{i}"])==k for f in FAMILIES for i in range(8)])
    return dict(gap=x[k]-np.delete(x,k).max(),prob=p,retention=same,
                confidence=int(p>=.5),stable=int(same==1),both=int(p>=.5 and same==1))


def video(v,ref):
    raw = [json.loads((root/f"{run}_dev32/case_{v}.json").read_bytes()) for run in ("c20","c25","c27")]
    assert raw[0]["indices"]==raw[1]["indices"]==raw[2]["indices"]
    old,small,large = [{(r["question_id"],r["arm"],r["shift"]):r for r in case["rows"]} for case in raw]
    assert (len(old),len(small),len(large))==(408,1272,312)
    for key in old:
        if key[1] in ENDPOINTS:
            assert old[key]==small[key]==large[key]
    for q in sorted({key[0] for key in old}):
        z = {a:r["logits"] for (p,a,s),r in old.items() if p==q and s==0}
        assert len(z)==34
        for j,a in enumerate(ENDPOINTS):
            sig = signals(z,j)
            ranks = [screen(z,f)[0][j] for f in FAMILIES]
            x = old[q,a,0]
            rec = dict(video=v,question=q,endpoint=j,split="replay8" if REFERENCES[v][0] else "dev24",
                       **sig,original=x["correct"],tied=int(x["logits"].count(max(x["logits"]))>1))
            for s in (1,2,3):
                base = old[q,a,s]
                stamp = dict(**rec,shift=s,held=base["correct"],consistent=int(base["pred"]==x["pred"]))
                for mode in ("local","spread","cell"):
                    if mode=="cell":
                        options = [small[q,f"{j}_drop_{i}_{k}",s] for i,k in np.ndindex(8,8)]
                        # Cartesian product of the extreme rows and columns, equal ties.
                        masks = [np.outer(ranks[0]==fn(ranks[0]),ranks[1]==fn(ranks[1])).ravel()
                                 for fn in (max,min)]
                    else:
                        options = [large[q,f"{j}_drop_{mode}_{i}",s] for i in range(8)]
                        rank = ranks[FAMILIES.index(mode)]
                        masks = [rank==fn(rank) for fn in (max,min)]
                    vals = np.array([[y["correct"],int(y["margin"]>=0)/y["logits"].count(max(y["logits"])),
                                      y["margin"]-base["margin"]] for y in options])
                    hi,lo = [vals[mask].mean(0) for mask in masks]
                    policies = dict(random=vals.mean(0),top=hi,bottom=lo)
                    if mode!="cell":
                        r = ref[v,q,j,s,mode]
                        for label,y in policies.items():
                            assert np.allclose(y,[float(r[label+"_"+k]) for k in ("acc","credit","gold")])
                    for name in ("confidence","stable","both","oracle"):
                        take_high = sig[name] if name!="oracle" else x["correct"]
                        policies[name] = hi if take_high else lo
                    record = dict(**stamp,mode=mode)
                    for name,y in policies.items():
                        for metric,value in zip(("acc","credit","margin"),y):
                            record[name+"_"+metric] = value
                    yield record


def interval(x,w):
    return [float(x.mean()), *np.quantile(w@x/len(x),[.025,.975]).tolist()]


def auc(x,y,w):
    # Positive = correct (or same prediction). Half credit for tied scores.
    n = w.shape[1]
    d = x[:,None]-x[None,:]
    valid = y[:,None]*(1-y[None,:])
    def counts(matrix):
        return matrix.reshape(n,-1,n,len(y)//n).sum(axis=(1,3))
    num,den = counts(valid*((d>0)+.5*(d==0))),counts(valid)
    a = ((w@num)*w).sum(1)
    b = ((w@den)*w).sum(1)
    return num.sum()/den.sum(),np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)


def summarize(group):
    videos = sorted({r["video"] for r in group})
    n = len(videos)
    rng = np.random.default_rng(30)
    w = rng.multinomial(n,np.full(n,1/n),size=10000)
    stats = {}
    def arr(data,key):
        return np.array([r[key] for r in data],float)
    data = [r for r in group if r["mode"]=="local"]
    assert [r["video"] for r in data]==[v for v in videos for _ in range(18)]
    for key in ("original","held","consistent","stable","confidence","both","tied"):
        stats[key] = 100*arr(data,key).mean()
    for target in ("original","held","consistent"):
        g = [r for r in data if target!="original" or r["shift"]==1]
        result = stats["auc_"+target] = {}
        for name in ("gap","prob","retention"):
            point,boot = auc(arr(g,name),arr(g,target),w)
            result[name] = [point,*np.nanquantile(boot,[.025,.975]).tolist()]
            if name=="gap":
                base,ref = point,boot
            if name=="retention":
                result["vs_gap"] = [point-base,*np.nanquantile(boot-ref,[.025,.975]).tolist()]
    for mode in ("local","spread","cell"):
        rows = [r for r in group if r["mode"]==mode]
        stats[mode] = {}
        def by_video(key):
            return arr(rows,key).reshape(n,6,3)
        for name in arms:
            if name=="best_pair":
                # Hindsight diagnostic, fixed direction across all three rotations.
                choose = by_video("top_acc").mean(2)>=by_video("bottom_acc").mean(2)
                acc = np.where(choose[:,:,None],by_video("top_acc"),by_video("bottom_acc"))
            else:
                acc = by_video(name+"_acc")
            gains = 100*(acc-by_video("random_acc")).mean((1,2))
            result = stats[mode][name] = dict(accuracy=100*acc.mean(),gain=interval(gains,w),
                    wins=int((gains>1e-9).sum()),losses=int((gains< -1e-9).sum()))
            if name!="best_pair":
                result["credit_gain"] = interval(100*(by_video(name+"_credit")-by_video("random_credit")).mean((1,2)),w)
                result["margin"] = interval(by_video(name+"_margin").mean((1,2)),w)
    return stats


def main():
    for run in ("c20","c25","c27"):
        for line in (out.parent/f"{run}-dev32"/"SHA256SUMS").read_text().splitlines():
            digest,name = line.split()
            assert hashlib.sha256((root/f"{run}_dev32"/name).read_bytes()).hexdigest()==digest
    with (out.parent/"c29-dev32/diagnostics.csv").open() as f:
        ref = {(r["video"],r["question"],int(r["endpoint"]),int(r["shift"]),r["family"]):r for r in csv.DictReader(f)}
    rows = [r for v in sorted(REFERENCES) for r in video(v,ref)]
    assert len(rows)==1728
    with (out/"outcomes.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    results = {s:summarize([r for r in rows if r["split"]==s]) for s in ("dev24","replay8")}
    (out/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    for s,stats in results.items():
        print(s)
        for k,v in stats.items():
            if k in ("local","spread","cell"):
                print(k,{a:np.round(d["gain"],3).tolist() for a,d in v.items() if a!="random"})
            elif isinstance(v,dict):
                print(k,{a:np.round(d,3).tolist() for a,d in v.items()})
            else:
                print(k,round(v,2))


if __name__=="__main__":
    main()
