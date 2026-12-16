"""C27 validation and eight-way comparison with the C25 grid."""
import csv, hashlib, json, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0,str(repo))
from research.visual_memory import c20_localization as c, c27_budget as b

root = repo/"research/results/baselines_2026"
src = root/"c27_dev32"
for run in ("c25","c27"):
    for line in (out.parent/f"{run}-dev32"/"SHA256SUMS").read_text().splitlines():
        sha,name = line.split()
        assert hashlib.sha256((root/f"{run}_dev32"/name).read_bytes()).hexdigest()==sha
meta = json.loads((src/"run.json").read_bytes())
assert meta["commit"]=="a437a70" and meta["targets"]==sorted(c.REFERENCES)
assert meta["manifest_sha256"]==c.DEV32_MANIFEST_SHA256
for key,mod in [("script",c),("budget",b)]:
    assert meta[key+"_sha256"]==hashlib.sha256(Path(mod.__file__).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
with (src/"questions.csv").open() as f:
    reported = {(r["video"],r["question"],r["family"]):r for r in csv.DictReader(f)}
assert len(reported)==192
cases,records=[],[]
for v in meta["targets"]:
    name=f"case_{v}.json"
    case=json.loads((src/name).read_bytes())
    old=json.loads((root/"c25_dev32"/name).read_bytes())
    items=[r for r in old["rows"] if r["arm"]==c.ENDPOINTS[0] and r["shift"]==0]
    c.validate(case,v,items,budget_test=True)
    assert case["indices"]==old["indices"] and case["grid"]==old["grid"]
    assert len(case["rows"])==312
    assert [r for r in case["rows"] if r["arm"] in c.ENDPOINTS]==sorted(
        [r for r in old["rows"] if r["arm"] in c.ENDPOINTS],
        key=lambda r:(c.ENDPOINTS.index(r["arm"]),r["question_id"],r["shift"]))
    entries = {(r["question_id"],r["arm"],r["shift"]):r for r in case["rows"]}
    prior = {(r["question"],r["family"]):r for r in b.analyze_video(old,reference25=True)}
    for r in b.analyze_video(case):
        q,fam=r["question"],r["family"]
        ref=reported[v,q,fam]
        for k,x in r.items():
            assert x==ref[k] if isinstance(x,str) else np.isclose(x,float(ref[k]))
        def score(j,i,s):
            x=entries[q,f"{j}_drop_{fam}_{i}",s]
            assert x["tokens"]==3300
            return int(x["pred"]==x["answer"])
        x=np.array([[[score(j,i,s) for s in (1,2,3)] for i in range(8)] for j in range(2)])
        assert np.isclose(r["best"],100*x.sum(2).max(1).sum()/6)
        assert np.isclose(r["worst"],100*x.sum(2).min(1).sum()/6)
        held=[]
        for s in range(3):
            train=np.delete(x,s,axis=2).sum(2)
            held.extend(np.average(x[:,:,s],axis=1,weights=train==train.max(axis=1,keepdims=True)))
        base=prior[q,fam]
        assert np.isclose(r["full"],base["full"])
        r["cross_gain"]=100*np.mean(held)-r["random"]
        for key in ("gain_pp","affected_pct","change_pct","random","best","worst"):
            r["small_"+key]=base[key]
            r["delta_"+key]=r[key]-base[key]
        records.append(r)
    cases.append(case)
with TemporaryDirectory() as t:
    assert b.summarize(cases,Path(t))==json.loads((src/"summary.json").read_bytes())
with (out/"paired.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
summary={}
for split in ("dev24","replay8"):
    subset=[r for r in records if r["split"]==split]
    videos=sorted({r["video"] for r in subset})
    sample=np.random.default_rng(27).integers(len(videos),size=(10000,len(videos)))
    print(split,"affected union",len({(r["video"],r["question"]) for r in subset if r["affected_pct"]}))
    for family in (*c.FAMILIES,"local_minus_spread"):
        stats=summary[split+"_"+family]={}
        for key in list(records[0])[4:]:
            arr=np.array([[np.mean([r[key] for r in subset if r["video"]==v and r["family"]==f]) for v in videos] for f in c.FAMILIES])
            x=arr[0]-arr[1] if family=="local_minus_spread" else arr[c.FAMILIES.index(family)]
            stats[key]=float(x.mean())
            stats[key+"_ci"]=np.quantile(x[sample].mean(1),[.025,.975]).tolist()
        print(family,{k:np.round(stats[k],4).tolist() for k in ("small_gain_pp","small_affected_pct","small_change_pct","delta_gain_pp","delta_gain_pp_ci","delta_affected_pct_ci","cross_gain","cross_gain_ci","gain_pp_ci")})
(out/"paired.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
