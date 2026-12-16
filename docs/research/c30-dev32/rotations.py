"""Stress tests: rotate screening prompts, never evaluate the screening shift."""
import csv
import json


import numpy as np
from reliability import ENDPOINTS, REFERENCES, root, out, signals, screen, interval


def evaluate(v):
    old,new = [json.loads((root/f"{run}_dev32/case_{v}.json").read_bytes()) for run in ("c20","c27")]
    rows = {(r["question_id"],r["arm"],r["shift"]):r for r in new["rows"]}
    for q in sorted({key[0] for key in rows}):
        for t in range(4):
            scores = {r["arm"]:r["logits"] for r in old["rows"] if r["question_id"]==q and r["shift"]==t}
            rank = screen(scores,"spread")[0]
            for j,a in enumerate(ENDPOINTS):
                sig = signals(scores,j)
                hi,lo = [rank[j]==fn(rank[j]) for fn in (max,min)]
                for s in (1,2,3):
                    if s==t:
                        continue
                    options = [rows[q,f"{j}_drop_spread_{i}",s] for i in range(8)]
                    vals = np.array([[int(y["answer"]==y["pred"]),
                                      int(y["margin"]>=0)/y["logits"].count(max(y["logits"]))] for y in options])
                    selected = vals[hi if sig["both"] else lo].mean(0)
                    conf = vals[hi if sig["confidence"] else lo,0].mean()
                    yield dict(video=v,question=q,endpoint=j,screen=t,held=s,
                               gain=100*(selected[0]-vals[:,0].mean()),
                               credit=100*(selected[1]-vals[:,1].mean()),
                               vs_conf=100*(selected[0]-conf))


def main():
    records = [r for v in sorted(REFERENCES) for r in evaluate(v)]
    assert len(records)==1728
    with (out/"rotations.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    summary={}
    for split,n in (("dev24",24),("replay8",8)):
        videos = sorted(v for v in REFERENCES if bool(REFERENCES[v][0])==(n==8))
        weights = np.random.default_rng(30).multinomial(n,np.full(n,1/n),size=10000)
        for t in (0,1,2,3,"other"):
            data = [r for r in records if (r["screen"]!=0 if t=="other" else r["screen"]==t)]
            stats = summary[f"{split}_{t}"] = {}
            for key in ("gain","credit","vs_conf"):
                x = np.array([np.mean([r[key] for r in data if r["video"]==v]) for v in videos])
                stats[key] = interval(x,weights)
                if key=="gain":
                    stats["wins"] = int((x>1e-9).sum())
                    stats["losses"] = int((x< -1e-9).sum())
                    stats["omit_best"] = (x.sum()-x.max())/(n-1)
            if t==0:
                baseline = json.loads((out/"summary.json").read_bytes())[split]["spread"]["both"]
                assert np.allclose(stats["gain"],baseline["gain"])
                assert np.allclose(stats["credit"],baseline["credit_gain"])
            print(split,t,{k:np.round(x,3).tolist() for k,x in stats.items()})
    (out/"rotations.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

