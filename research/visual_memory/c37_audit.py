"""Regenerate candidates, refit both students and recompute C37 paired tests."""
from pathlib import Path
import json
import sys

import numpy as np
from research.visual_memory import c37_distill as run, c37_design as design
from research.visual_memory.c36_audit import compare


def read_case(root,v,spec):
    path = root/f"case_{v}.json"
    if run.checksum(root,v)!=json.loads(path.with_suffix(".sha256").read_bytes()):
        raise ValueError(f"Corrupt case {v}")
    case = json.loads(path.read_bytes())
    if case["video"]!=v or case["split"]!=spec["split"]:
        raise ValueError("Split mismatch")
    idx = case["masks"]["stc"]
    if run.b.digest(json.dumps(idx).encode())!=spec["stc"]:
        raise ValueError("Changed STC mask")
    sim = np.load(root/f"cos_{v}.npy",allow_pickle=False)
    masks = design.candidates(np.array(idx),sim)
    if list(masks)!=list(case["masks"]) or any(a.tolist()!=case["masks"][k] for k,a in masks.items()):
        raise ValueError("Candidate drift")
    probes = case["probes"]
    if [p["prompt"] for p in probes]!=list(run.teacher.PROMPTS) or any(set(p["positions"])!=set(masks) for p in probes):
        raise ValueError("Incomplete probes")
    if case["costs"]["calls"]!=len(probes)*len(masks):
        raise ValueError("Probe count")
    features = design.describe(sim,masks)
    if list(features)!=list(case["features"]):
        raise ValueError("Feature order")
    compare(case["features"],features)
    compare(case["teacher"],run.teacher.distances(probes,list(masks)))
    return case


def audit(root):
    meta = json.loads((root/"run.json").read_bytes())
    targets = design.cohort(meta["smoke"])
    if meta["targets"]!=targets or meta["prompts"]!=list(run.teacher.PROMPTS):
        raise ValueError("Frozen cohort mismatch")
    if {p.stem[5:] for p in root.glob("case_*.json")}!=set(targets):
        raise ValueError("Missing or extra cases")
    train = {}
    for v in sorted(set(targets)&set(design.TRAIN)):
        case = read_case(root,v,targets[v])
        if case["scores"] or case["answers"] or case["choice"] is not None:
            raise ValueError("Training must be label-free")
        train[v] = (case["features"],case["teacher"])
    saved = json.loads((root/"student.json").read_bytes())
    refit = design.fit(train)
    if saved["train"]!=refit["train"] or saved["features"]!=refit["features"]:
        raise ValueError("Training set or feature schema changed")
    np.testing.assert_allclose(saved["weights"],refit["weights"],rtol=0,atol=1e-10)
    cases = {}
    total = 0
    for v in sorted(set(targets)&set(design.TEST)):
        case = read_case(root,v,targets[v])
        compare(case["choice"],design.choose(case["features"],saved))
        if sorted(case["scores"])!=targets[v]["questions"]:
            raise ValueError("Missing questions")
        for q,row in case["scores"].items():
            if row.keys()!=case["masks"].keys():
                raise ValueError("Missing candidate scores")
            answer = case["answers"][q]
            for key,result in row.items():
                expected = run.lm.prior.c.metric(result["logits"],answer)
                expected.update(run.lm.prior.paired(result,row["stc"],answer))
                if any(result[k]!=x for k,x in expected.items()) or len(result["positions"])!=4:
                    raise ValueError(f"Score mismatch {q} {key}")
                total += 4
        cases[v] = case
    compare(json.loads((root/"summary.json").read_bytes()),
            {"smoke":True} if meta["smoke"] else design.summary(cases))
    print("Verified",len(train),"training videos,",len(cases),"transfer videos,",total,"QA scores")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
