"""Recompute C13 diagnostics from the archived logits and C12 controls."""
import csv
import hashlib
import io
import json
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0, str(repo))
from research.visual_memory import c13_evidence_recovery as c

root = repo / "research/results/baselines_2026"
d = root / "c13_dev8"
prev = root / "c11_c12_v2_dev32"
for line in (out / "SHA256SUMS").read_text().splitlines():
    digest, filename = line.split()
    assert hashlib.sha256((d / filename).read_bytes()).hexdigest() == digest
meta = json.loads((d/"run.json").read_bytes())
assert meta["commit"] == "b546c25" and meta["manifest_sha256"] == c.DEV32_MANIFEST_SHA256
assert meta["script_sha256"] == hashlib.sha256(Path(c.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
assert sorted(meta["targets"]) == sorted(c.ANCHORS)
old = {}
for path in prev.glob("video_*.jsonl"):
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["mode"] == "T33" and r["arm"] in ("full", c.BASE):
            old[r["question_id"], r["shift"], r["arm"]] = r
common = list(csv.DictReader(io.StringIO((prev/"common_T33.csv").read_text())))
assert {(r["question"],int(r["shift"])) for r in common if int(r["shift"])} == c.SHARED_HELD
assert {r["question"] for r in common} == set(c.ANCHORS)
results, details = [], []
for q in meta["targets"]:
    obj = json.loads((d/f"case_{q}.json").read_bytes())
    results.append(obj)
    items = [r for r in old.values() if r["video_id"] == obj["video_id"] and r["shift"] == 0 and r["arm"] == "full"]
    c.validate(obj, q, items)
    rows = obj["rows"]
    assert len(rows) == 101
    by = {(r["question_id"], r["shift"], r["arm"]):r for r in rows}
    n = int(np.prod(obj["grid"]))//4
    seg = c.segments(n, obj["grid"][0][0])
    idx = np.asarray(obj["kept"])
    assert np.bincount(seg[idx],minlength=8).tolist() == obj["retained_counts"]
    drops = [by[q,0,"full"]["margin"]-by[q,0,f"screen_{i}"]["margin"] for i in range(8)]
    assert drops == obj["screen_margin_drops"]
    best, ctrl = c.choose(drops)
    assert (best,ctrl) == (obj["selected"],obj["control"])
    plans = c.make_plans(seg,idx,best,ctrl)
    assert np.setdiff1d(idx,plans["evict"]).tolist() == obj["evicted"]
    for name in ("target","control"):
        assert np.setdiff1d(plans["add_"+name],idx).tolist() == obj["inserted"][name]
    for (question,shift,arm),r in by.items():
        assert r["answer"] == old[question,shift,"full"]["answer"]
        assert r["pred"] == "ABCD"[(int(np.argmax(r["logits"]))-shift)%4]
        if arm in ("full",c.BASE):
            assert old[question,shift,arm]["logits"] == r["logits"]
            assert old[question,shift,arm]["position_hash"] == r["position_hash"]
            assert r["tokens"] == (n if arm == "full" else 1900)
        elif arm in plans:
            assert r["tokens"] == len(plans[arm])
        else:
            assert r["tokens"] == n*7//8
    means = {a:np.mean([by[q,s,a]["margin"] for s in range(1,4)])
             for a in ("full", c.BASE, "omit_target","omit_control",*c.ARMS)}
    details.append(dict(question=q,window=best,control=ctrl,screen_ties=drops.count(max(drops)),
                        omitted_gap=means["omit_control"]-means["omit_target"],
                        swap_vs_control=means["swap_target"]-means["swap_control"],
                        swap_vs_base=means["swap_target"]-means[c.BASE],
                        add_vs_base=means["add_target"]-means[c.BASE],
                        sampled_fraction=c.K/(n//8-obj["retained_counts"][best])))
with TemporaryDirectory() as tmp:
    summary = c.summarize(results,Path(tmp))
    assert summary == json.loads((d/"summary.json").read_bytes())
    assert (Path(tmp)/"held.csv").read_text() == (d/"held.csv").read_text()
with (out/"per_video.csv").open("w",encoding="utf8",newline="") as f:
    w = csv.DictWriter(f,fieldnames=list(details[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(details)
# Exploratory sign symmetry sensitivity; each video contributes once.
for col in ("omitted_gap","swap_vs_control","swap_vs_base","add_vs_base"):
    x = np.array([a[col] for a in details])
    flips = np.array(list(product([-1,1], repeat=len(x))))
    print(col, x.round(3), x.mean(), np.mean(abs(flips@x)>=abs(x.sum())-1e-9))
held = list(csv.DictReader(io.StringIO((d/"held.csv").read_text())))
for name,sub in {
    "target":[a for a in held if a["group"]=="target"],
    "shared":[a for a in held if a["shared_held"]=="True"],
    "other_six":[a for a in held if a["group"]=="target" and a["question"] not in ("700-2","875-3")],
    "full_only":[a for a in held if a["group"]=="target" and float(a["full_margin"])>0 and float(a[c.BASE+"_margin"])<=0],
    "sibling":[a for a in held if a["group"]=="sibling"],
}.items():
    print(name,len(sub))
    for arm in ("full", c.BASE,*c.ARMS):
        diff = [float(a[arm+"_margin"])-float(a[c.BASE+"_margin"]) for a in sub]
        print(arm,round(np.mean(diff),4),sum(float(a[arm+"_margin"])>0 for a in sub),
              sum(a[arm+"_correct"]=="1" for a in sub))
