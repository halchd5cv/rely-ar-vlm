"""Offline replay of C35 selection, paired scores and video-level statistics."""
import json
from pathlib import Path
import sys

import numpy as np
from research.visual_memory import c35_stability as run, c35_design as design


def audit(root):
    meta = json.loads((root/"run.json").read_bytes())
    smoke = meta["smoke"]
    seeds = design.SEEDS[:1] if smoke else design.SEEDS
    targets = {v:t for v,t in run.inputs.TARGETS.items()
               if not smoke or v in run.prior.c.VIDEOS.values()}
    if meta["targets"]!=targets or meta["seeds"]!=list(seeds):
        raise ValueError("Wrong cohort or seeds")
    if {p.stem[5:] for p in root.glob("case_*.json")}!=set(targets):
        raise ValueError("Incomplete or extra cases")
    cases = []
    total = 0
    for v,t in targets.items():
        path = root/f"case_{v}.json"
        if run.checksum(root,v)!=json.loads(path.with_suffix(".sha256").read_bytes()):
            raise ValueError(f"Corrupt case {v}")
        case = json.loads(path.read_bytes())
        if case["video"]!=v or case["split"]!=t["split"] or sorted(case["scores"])!=t["questions"]:
            raise ValueError("Mismatched split or questions")
        if run.b.digest(json.dumps(case["stc"]).encode())!=t["stc"]:
            raise ValueError("Changed anchor")
        sim = np.load(root/f"cos_{v}.npy",allow_pickle=False)
        arms = design.plans(sim,np.array(case["stc"]),seeds)
        if {k:run.fingerprint(pair) for k,pair in arms.items()}!=case["arms"]:
            raise ValueError("Selection drift")
        for q,row in case["scores"].items():
            if row.keys()!=arms.keys():
                raise ValueError("Incomplete arm list")
            answer = case["answers"][q]
            for key,result in row.items():
                expected = run.prior.c.metric(result["logits"],answer)
                expected.update(run.prior.paired(result,row["stc"],answer))
                if any(result[k]!=x for k,x in expected.items()) or len(result["positions"])!=4:
                    raise ValueError(f"Score mismatch {q} {key}")
                if key.startswith(("high_","low_")) and result["positions"]!=row["stc"]["positions"]:
                    raise ValueError("Changed fixed-slot positions")
                total += 4
        cases.append(case)
    if not smoke:
        saved = json.loads((root/"summary.json").read_bytes())
        for key, row in design.summary(cases).items():
            for metric, value in row.items():
                np.testing.assert_allclose(saved[key][metric],value,atol=1e-10,rtol=0)
    print("Verified",len(cases),"videos and",total,"scores")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
