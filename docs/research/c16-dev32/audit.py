"""Validate C16 against C12 and C15, then inspect dev24 paired sensitivity."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0, str(repo))
from research.visual_memory import c16_coverage as c

root = repo/"research/results/baselines_2026"
d = root/"c16_dev32"
for line in (out/"SHA256SUMS").read_text().splitlines():
    digest, filename = line.split()
    assert hashlib.sha256((d/filename).read_bytes()).hexdigest() == digest
meta = json.loads((d/"run.json").read_bytes())
assert meta["commit"] == "b340c38" and meta["manifest_sha256"] == c.DEV32_MANIFEST_SHA256
assert meta["script_sha256"] == hashlib.sha256(Path(c.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
assert meta["targets"] == sorted(c.REFERENCES)
items = {}
for p in (root/"c11_c12_v2_dev32").glob("video_*.jsonl"):
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r["mode"]=="T33" and r["arm"]=="full" and r["shift"]==0:
            items.setdefault(r["video_id"],[]).append(r)
cases, questions = [], []
for v in meta["targets"]:
    obj = json.loads((d/f"case_{v}.json").read_bytes())
    c.validate(obj,v,items[v])
    cases.append(obj)
    idx = obj["indices"]
    for arm in ("global","segmented"):
        assert set(idx[c.BASE]) <= set(idx[arm])
        assert len(set(idx[arm])) == 3500
    assert obj["resources"]["segmented"]["extra_counts"] == [200]*8
    if c.REFERENCES[v][0]:
        continue
    by = {(r["question_id"],r["shift"],r["arm"]):r for r in obj["rows"]}
    for q in sorted({k[0] for k in by}):
        row = dict(video=v,question=q)
        for arm in c.ARMS:
            margins = [by[q,s,arm]["margin"] for s in range(4)]
            row[arm] = sum(x>0 for x in margins)
            row[arm+"_held"] = sum(x>0 for x in margins[1:])
            row[arm+"_mean"] = np.mean(margins)
        questions.append(row)
with TemporaryDirectory() as tmp:
    rebuilt = c.summarize(cases,Path(tmp))
    orig = json.loads((d/"summary.json").read_bytes())
    assert rebuilt.keys()==orig.keys()
    for split in rebuilt:
        assert rebuilt[split]["videos"]==orig[split]["videos"]
        for a in c.ARMS:
            for k,x in rebuilt[split]["arms"][a].items():
                np.testing.assert_allclose(x,orig[split]["arms"][a][k],rtol=1e-10)
    assert rebuilt["dev24"]["paired"]==orig["dev24"]["paired"]
    assert (Path(tmp)/"per_video.csv").read_text()==(d/"per_video.csv").read_text()
with (out/"dev24_questions.csv").open("w",encoding="utf8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(questions[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(questions)
for a in c.ARMS:
    print(a, "held",sum(r[a+"_held"] for r in questions))
for a,b in [("segmented","global"),("segmented","direct"),("segmented",c.BASE)]:
    delta=np.array([r[a]-r[b] for r in questions])
    video=delta.reshape(24,3).sum(1)
    for x in (video,delta):
        print(a,b,"win/tie/loss",sum(x>0),sum(x==0),sum(x<0))
    print("leave one video range pp",100*(video.sum()-video.max())/276,100*(video.sum()-video.min())/276)
    print([(r["question"],int(x)) for r,x in zip(questions,delta) if x])
dev=[o for o in cases if not c.REFERENCES[o["video_id"]][0]]
for a in c.MATCHED:
    st=[o["resources"][a] for o in dev]
    print(a,"grid/overlap/window std",np.mean([s["temporal_grids"] for s in st]),
          np.mean([s["anchor_overlap"] for s in st]),np.mean([np.std(s["counts"]) for s in st]))
print("mean shared additional slots",np.mean([len(set(o["indices"]["global"])&set(o["indices"]["segmented"]))-1900 for o in dev]))
