import csv
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0,str(repo))
from research.visual_memory import c31_benchmark as b, c31_report as report

root = repo/"research/results/baselines_2026"
src = root/"c31_benchmark"
for line in (out/"SHA256SUMS").read_text().splitlines():
    sha,name = line.split()
    assert hashlib.sha256((src/name).read_bytes()).hexdigest()==sha
meta = json.loads((src/"run.json").read_bytes())
assert meta["commit"]=="87162e9" and meta["targets"]==sorted(b.REFERENCES)
assert len(set(meta["frame_hashes"].values()))==32
for name,sha in meta["code"].items():
    assert hashlib.sha256((repo/"research/visual_memory"/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==sha
cases = []
audit = []
for v in meta["targets"]:
    name = f"case_{v}.json"
    case = json.loads((src/name).read_bytes())
    old = json.loads((root/"c18_dev32"/name).read_bytes())
    prev = {(r["arm"],r["question_id"],r["shift"]):r for r in old["rows"]}
    items = [r for r in old["rows"] if r["arm"]=="equal_2" and r["shift"]==0]
    split = "replay8" if b.REFERENCES[v][0] else "dev24"
    b.validate(case,v,split,items)
    assert case["indices"]["coverage_3500"]==old["indices"]["equal_2"]
    scores = {}
    for r in case["rows"]:
        a,q,s = r["arm"],r["question_id"],r["shift"]
        scores[a,q,s] = int(r["answer"]==r["pred"])
        if a in ("coverage_3500","coverage_merge_3500"):
            ref = prev["equal_2" if "merge" in a else "raw_equal_2",q,s]
            assert r["logits"]==ref["logits"] and r["position_hash"]==ref["position_hash"]
    for arm in case["profiles"]:
        keys = sorted((q,s) for a,q,s in scores if a==arm)
        acc = np.array([scores[arm,q,s] for q,s in keys])
        other = np.array([scores["stream_merge_3500",q,s] for q,s in keys])
        audit.append(dict(video=v,split=split,arm=arm,correct=int(acc.sum()),
                          fixed_vs_stream3500=int((acc>other).sum()),broken_vs_stream3500=int((acc<other).sum())))
    cases.append(case)
with TemporaryDirectory() as tmp:
    summary = report.summarize(cases,Path(tmp),meta["reserve"]["status"])
    assert summary==json.loads((src/"summary.json").read_bytes())
    with (src/"per_video.csv").open() as a,(Path(tmp)/"per_video.csv").open() as f:
        assert list(csv.reader(a))==list(csv.reader(f))
with (out/"audit.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(audit[0]))
    w.writeheader()
    w.writerows(audit)
print(sum(len(case["rows"]) for case in cases))
stats = summary["dev24"]
for a,m in stats["means"].items():
    group=[r for r in audit if r["split"]=="dev24" and r["arm"]==a]
    assert np.isclose(sum(r["correct"] for r in group)/288*100,m["accuracy"])
    if a=="coverage_merge_3500":
        print(m,[(r["fixed_vs_stream3500"],r["broken_vs_stream3500"]) for r in group if r["fixed_vs_stream3500"]+r["broken_vs_stream3500"]])
for k,p in stats["paired"].items():
    if k.startswith("coverage_merge_3500") or "minus stream_merge" in k:
        print(k,np.round([p["accuracy"],*p["accuracy_ci95"]],3))
print("speed",1-stats["means"]["coverage_merge_3500"]["estimated_three_s"]/stats["means"]["full"]["estimated_three_s"])
