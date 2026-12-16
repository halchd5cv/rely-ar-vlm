"""C25 archive validation, independent matched contrasts and tie sensitivity."""
import csv, hashlib, json, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0,str(repo))
from research.visual_memory import c20_localization as c, c21_intersection as b, c25_deletion as d

root = repo/"research/results/baselines_2026"
src = root/"c25_dev32"
for line in (out/"SHA256SUMS").read_text().splitlines():
    sha,name = line.split()
    assert hashlib.sha256((src/name).read_bytes()).hexdigest() == sha
meta = json.loads((src/"run.json").read_bytes())
assert meta["commit"]=="847eaa7" and meta["targets"]==sorted(c.REFERENCES)
assert meta["manifest_sha256"]==c.DEV32_MANIFEST_SHA256
for key,mod in [("script",c),("deletion",d)]:
    assert meta[key+"_sha256"]==hashlib.sha256(Path(mod.__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
with (out.parent/"c24-dev32/questions.csv").open() as f:
    ref = {(r["video"],r["question"]):r for r in csv.DictReader(f) if r["direction"]=="0"}
with (src/"questions.csv").open() as f:
    reported = {(r["video"],r["question"]):r for r in csv.DictReader(f)}
assert len(ref)==len(reported)==96
cases,records = [],[]
for v in meta["targets"]:
    name = f"case_{v}.json"
    case = json.loads((src/name).read_bytes())
    old = json.loads((root/"c20_dev32"/name).read_bytes())
    items = [r for r in old["rows"] if r["arm"]==c.ENDPOINTS[0] and r["shift"]==0]
    c.validate(case,v,items,deletion=True)
    assert case["indices"]==old["indices"] and case["grid"]==old["grid"]
    rows = {(r["question_id"],r["shift"],r["arm"]):r for r in case["rows"]}
    for r in old["rows"]:
        if not r["shift"] or r["arm"] in c.ENDPOINTS:
            assert rows[r["question_id"],r["shift"],r["arm"]]==r
    for rec in d.analyze_video(case):
        q = rec["question"]
        for k,x in rec.items():
            val = reported[v,q][k]
            assert x==val if isinstance(x,str) else np.isclose(x,float(val))
        sel = case["selection"][q]
        refq = ref[v,q]
        assert sel["calls"]==int(refq["cost"]) and rec["split"]==refq["split"]
        idx = [json.loads(refq[k]) for k in ("rows","cols")]
        assert idx==[sel["rows"],sel["cols"]]
        grid = np.zeros((8,8,5))
        for i,k in np.ndindex(8,8):
            for j,a in enumerate(c.ENDPOINTS):
                for s in (1,2,3):
                    x,y = rows[q,s,a],rows[q,s,f"{j}_drop_{i}_{k}"]
                    credit = int(y["margin"]>=0)/y["logits"].count(max(y["logits"]))
                    grid[i,k] += [100*y["correct"],y["margin"],100*credit,
                                  abs(x["margin"]-y["margin"]),100*(x["pred"]!=y["pred"])]
        for n,key in enumerate(("correct","margin","tie_credit","abs_change","flip_pct")):
            g = grid[:,:,n]/6
            res = b.contrasts(g,*idx)
            hit,control = res["hit"],(res["same_row"]+res["same_col"])/2
            if n<2:
                assert np.allclose([hit,control,g.mean(),control-hit],
                                   [rec[key+"_"+k] for k in ("drop_selected","drop_matched","drop_random","gain")])
            else:
                rec[key+"_selected"] = hit
                rec[key+"_matched"] = control
                rec[key+"_gap"] = control-hit
        records.append(rec)
    cases.append(case)
with TemporaryDirectory() as t:
    assert d.summarize(cases,Path(t))==json.loads((src/"summary.json").read_bytes())
with (out/"audit_questions.csv").open("w",newline="") as f:
    w = csv.DictWriter(f,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
for split in ("dev24","replay8"):
    rr = [r for r in records if r["split"]==split]
    print(split)
    for key in ("correct_gain","tie_credit_gap","abs_change_selected","abs_change_matched","abs_change_gap","flip_pct_selected","flip_pct_matched"):
        x = np.array([np.mean([r[key] for r in rr if r["video"]==v]) for v in sorted({r["video"] for r in rr})])
        boot = np.random.default_rng(25).choice(x,size=(10000,len(x))).mean(1)
        print(key,round(x.mean(),5),(x>1e-9).sum(),(x< -1e-9).sum(),np.quantile(boot,[.025,.975]),"omit max",(x.sum()-x.max())/(len(x)-1))
