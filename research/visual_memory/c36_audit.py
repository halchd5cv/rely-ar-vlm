"""Read-only C36 audit, independent of the GPU and original video files."""
import json
from pathlib import Path
import sys

import numpy as np
from research.visual_memory import c36_decision as run, c36_design as design


def compare(saved, actual):
    if isinstance(actual, dict):
        if saved.keys()!=actual.keys():
            raise ValueError("Unexpected result keys")
        for key,value in actual.items():
            compare(saved[key],value)
    elif isinstance(actual,str):
        if saved!=actual:
            raise ValueError("Choice changed")
    else:
        np.testing.assert_allclose(saved,actual,atol=1e-10,rtol=0)


def audit(root):
    meta = json.loads((root/"run.json").read_bytes())
    smoke = meta["smoke"]
    seeds = design.SEEDS[:2] if smoke else design.SEEDS
    targets = {v:t for v,t in run.inputs.TARGETS.items()
               if not smoke or v in run.prior.c.VIDEOS.values()}
    if meta["targets"]!=targets or meta["seeds"]!=list(seeds) or meta["prompts"]!=list(design.PROMPTS):
        raise ValueError("Wrong cohort, prompts or seeds")
    if {p.stem[5:] for p in root.glob("case_*.json")}!=set(targets):
        raise ValueError("Incomplete or extra cases")
    cases = []
    total = calls = 0
    for v,t in targets.items():
        path = root/f"case_{v}.json"
        if run.checksum(root,v)!=json.loads(path.with_suffix(".sha256").read_bytes()):
            raise ValueError(f"Corrupt case {v}")
        case = json.loads(path.read_bytes())
        if case["video"]!=v or case["split"]!=t["split"] or sorted(case["scores"])!=t["questions"]:
            raise ValueError("Mismatched split or questions")
        idx = case["masks"]["stc"]
        if run.b.digest(json.dumps(idx).encode())!=t["stc"]:
            raise ValueError("Changed anchor")
        sim = np.load(root/f"cos_{v}.npy",allow_pickle=False)
        masks = design.candidates(np.array(idx),256*sim.shape[1],seeds)
        if list(masks)!=list(case["masks"]) or any(a.tolist()!=case["masks"][k] for k,a in masks.items()):
            raise ValueError("Candidate drift")
        probes = case["probes"]
        if [p["prompt"] for p in probes]!=meta["prompts"] or any(set(p["positions"])!=set(masks) for p in probes):
            raise ValueError("Incomplete probes")
        count = len(probes)*len(masks)
        if case["probe_cost"]["calls"]!=count:
            raise ValueError("Missing overhead")
        calls += count
        visual = run.visual_loss(sim,masks)
        compare(case["visual"],visual)
        compare(case["selection"],design.select(probes,visual,list(masks)))
        for q,row in case["scores"].items():
            if row.keys()!=masks.keys():
                raise ValueError("Incomplete arm list")
            answer = case["answers"][q]
            for key,result in row.items():
                expected = run.prior.c.metric(result["logits"],answer)
                expected.update(run.prior.paired(result,row["stc"],answer))
                if any(result[k]!=x for k,x in expected.items()) or len(result["positions"])!=4:
                    raise ValueError(f"Score mismatch {q} {key}")
                total += 4
        cases.append(case)
    expected = {"smoke":True} if smoke else design.summary(cases)
    compare(json.loads((root/"summary.json").read_bytes()),expected)
    print("Verified",len(cases),"videos,",total,"QA scores,",calls,"probe forwards")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
