"""Recompute C11 from the 360 four-way scores. Run from the repository root."""
import csv
import json
import re
import sys
from itertools import product
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[2]))
from research.visual_memory import c11_local_merge as c
from research.visual_memory.c3_conditional_recovery import plans
from research.visual_memory.c9_common3300 import winners

for line in (out / "SHA256SUMS").read_text(encoding="utf8").splitlines():
    digest, rel = line.split(maxsplit=1)
    if c.sha((out.parents[2] / rel).read_bytes()) != digest:
        raise ValueError(f"Checksum mismatch: {rel}")

d = c.ROOT / "c11_883_20261215T120638Z"
run = json.loads((d / "run.json").read_bytes())
assert (run["commit"], run["video"], run["manifest_sha256"], run["reference_sha256"]) == (
    "f878633", c.VIDEO, c.DEV32_MANIFEST_SHA256, c.REF_HASH)
grid, idx = c.frozen_indices()
with np.load(d / "indices.npz") as z:
    for k, x in dict(grid=grid, **idx).items():
        np.testing.assert_array_equal(z[k], x)

arms = ["full"] + [k+"_"+kind for k in idx for kind in ("raw", "merge")]
answers = {"883-1": "A", "883-2": "D", "883-3": "B"}
hashes = json.loads((d / "feature_hashes.json").read_bytes())
assert set(hashes) == set(arms) and len(set(hashes.values())) == len(arms)
assert all(re.fullmatch("[0-9a-f]{64}", x) for x in hashes.values())
rows = list(map(json.loads, (d / "predictions.jsonl").read_bytes().splitlines()))
by_key = {(r["question"], r["mode"], r["shift"], r["arm"]): r for r in rows}
assert len(rows) == len(by_key) == 360
for q, m, s, arm in product(answers, c.MODES, range(4), arms):
    r = by_key[q, m, s, arm]
    scores = np.asarray(r["logits"])
    assert scores.shape == (4,) and np.isfinite(scores).all()
    pred = "ABCD"[(int(scores.argmax()) - s) % 4]
    aligned = np.roll(scores, -s)
    label = "ABCD".index(answers[q])
    assert r["answer"] == answers[q] and r["pred"] == pred
    assert r["correct"] == int(pred == answers[q])
    assert r["margin"] == aligned[label] - np.delete(aligned, label).max()
    assert re.fullmatch("[0-9a-f]{64}", r["position_hash"])
    if arm.endswith("_raw"):
        assert r["position_hash"] == by_key[q, m, s, arm[:-3]+"merge"]["position_hash"]
    if m == "orig":
        assert r["position_hash"] != by_key[q, "T33", s, arm]["position_hash"]

summary = json.loads((d / "summary.json").read_bytes())
peak_bytes = summary.pop("peak_allocated_bytes")
assert c.summarize(rows) == summary
strict = c.summarize([dict(r, correct=int(r["margin"] > 0)) for r in rows])
assert strict["region_gate"] == summary["region_gate"] == {"raw": True, "merge": True}
with (out / "held.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["question","mode","arm","pred_123","correct","strict","ties","mean_margin"])
    for q, m, arm in product(answers, c.MODES, arms):
        rr = [by_key[q,m,s,arm] for s in (1,2,3)]
        margins = np.array([r["margin"] for r in rr])
        writer.writerow([q,m,arm,"".join(r["pred"] for r in rr),sum(r["correct"] for r in rr),
                         (margins > 0).sum(),(margins == 0).sum(),round(margins.mean(),6)])

added = [set(idx[k])-set(idx["base"]) for k in c.REGIONS]
patterns = {int(slot): "".join(str(int(slot in a)) for a in added) for slot in sorted(set.union(*added))}
slots = [s for s, pattern in patterns.items() if pattern in ("01110","10001")]
print("Post-hoc matches", {s:patterns[s] for s in slots})
checksums = {p:h for h,p in (line.split() for line in
             (out.parent/"c9-anatomy/sdpa/SHA256SUMS").read_text().splitlines())}
c9_overlap = {}
max_logit_diff = {}
for m in c.MODES:
    path = d.parent / "cycle2_c9_paired_sdpa" / m / "video_13.npz"
    assert c.sha(path.read_bytes()) == checksums[path.relative_to(out.parents[2]).as_posix()]
    with np.load(path) as z:
        assert str(z["video_id"]) == c.VIDEO
        np.testing.assert_array_equal(z["idx_cand_3800"], idx["base"])
        j = list(z["question_ids"]).index(c.TARGET)
        g, = winners(z["screen"][j], z["answers"][j])
        plan = plans(15360, z["idx_cand_1900"], c.VIDEO)[g]
        included = [int(x) for x in sorted(set(slots).intersection(plan))]
        c9_overlap[m] = {"segment": int(g), "included_post_hoc_slots": included,
                         "selected_credit": z["selected_credit"][j].tolist()}
        print(m, "C9 segment", g, "included", included, z["selected_credit"][j])
        max_logit_diff[m] = {}
        for k, arm in [("teacher","full"), ("cand","base_merge")]:
            delta = [float(np.max(np.abs(z[k][i,s]-by_key[str(q),m,s,arm]["logits"])))
                     for i,q in enumerate(z["question_ids"]) for s in range(4)]
            max_logit_diff[m][arm] = max(delta)
            print(m, arm, "max absolute logit change vs C9", max(delta))
effects_payload = {
    "anchor": summary["anchor"],
    "region_gate": summary["region_gate"],
    "effects": summary["effects"],
    "strict_effects": strict["effects"],
    "peak_GiB": peak_bytes / 2**30,
    "post_hoc_slots": {str(s): patterns[s] for s in slots},
    "c9_segment1_overlap": c9_overlap,
    "max_abs_logit_diff_vs_c9": max_logit_diff,
}
(out / "effects.json").write_text(json.dumps(effects_payload, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
print("Strict sensitivity", strict["effects"])
