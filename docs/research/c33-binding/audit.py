"""Recompute C33 scores and validate the two historical references offline."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0, str(repo))
from research.visual_memory import c33_binding as c

root = repo / "research/results/baselines_2026"
src = root / "c33_binding_f3275d4"


def read(name):
    return json.loads((src / (name + ".json")).read_bytes())


run = read("run")
summary = read("summary")
assert not run["smoke"] and run["commit"] == "f3275d4" and run["seeds"] == list(c.SEEDS)
assert run["protocol"] == c.b.digest(Path(c.__file__).read_bytes().replace(b"\r\n", b"\n"))
assert set(summary) == set(c.VIDEOS)
rows = []
for q in c.VIDEOS:
    ref = c.reference(root, q)
    assert run["frame_hashes"][q] == ref["frames"]
    slots = read(q + "_slots")
    idx = slots["stc_gaussian_3500"]["positions"]
    assert c.b.digest(json.dumps(idx).encode()) == ref["indices"]
    times, left, right = c.regions(q)
    size = c.HEIGHT[q] * 10
    full = list(range(size * 256))
    dropped = {t * size + j for t in times for j in left + right}
    expected = dict(full=full, full_drop=[i for i in full if i not in dropped],
                    stc_gaussian_3500=idx, text=[])
    for name, indices in expected.items():
        assert slots[name] == dict(positions=indices, sources=indices)
    for seed in c.SEEDS:
        for arm, (pos, features) in c.plan(q, np.array(idx), seed).items():
            assert slots[f"{seed}_{arm}"] == dict(positions=pos.tolist(), sources=features.tolist())
    assert len(slots) == 22 and len(summary[q]) == 3
    for probe in c.questions(dict(question_id=q)):
        key = probe["question_id"]
        obj = read(q + "_" + key)
        stats = summary[q][key]
        assert all(obj[k] == v for k, v in probe.items() if k != "question_id")
        results = obj["results"]
        assert set(results) == set(slots) == set(stats["arms"])
        if q == key:
            assert not any(c.replay(q, results, obj["answer"], ref).values())
        gt = "ABCD".index(obj["answer"])
        gaps = {}
        for name, result in results.items():
            x = np.asarray(result["logits"])
            assert x.shape == (4, 4) and np.isfinite(x).all() and len(result["positions"]) == 4
            aligned = x[np.arange(4)[:, None], (np.arange(4)[:, None] + np.arange(4)) % 4]
            gap = float(aligned[:, gt].mean() - np.delete(aligned.mean(0), gt).max())
            pred = "".join("ABCD"[(int(r.argmax()) - i) % 4] for i, r in enumerate(x))
            strict = int((aligned[:,gt] > np.delete(aligned, gt, axis=1).max(1)).sum())
            values = dict(gap=gap, pred=pred, correct=pred.count(obj["answer"]), strict=strict)
            assert values == stats["arms"][name] and all(result[k] == v for k,v in values.items())
            gaps[name] = gap
            rows.append(dict(case=q, probe=key, arm=name, **values))
        for seed in c.SEEDS:
            def m(k):
                return gaps[f"{seed}_{k}"]
            assert results[f"{seed}_ab"]["positions"] == results[f"{seed}_mismatch"]["positions"]
            assert stats["by_seed"][str(seed)] == dict(
                interaction=m("ab")-m("a")-m("b")+m("none"),
                over_single=m("ab")-max(m("a"),m("b")), over_sham=m("ab")-m("sham"),
                over_mismatch=m("ab")-m("mismatch"), over_none=m("ab")-m("none"))
        for k,v in stats["mean"].items():
            assert np.isclose(v,np.mean([d[k] for d in stats["by_seed"].values()]))
assert len(rows)*4 == 528
with (out/"audit.csv").open("w",newline="",encoding="utf8") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print("Verified",len(rows)*4,"scores, 2 frame digests, all masks and 4 historical arms")
