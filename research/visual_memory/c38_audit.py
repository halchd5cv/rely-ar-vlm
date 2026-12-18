"""Rebuild all C38 masks and paired comparisons from the saved Gram matrices."""
import json
from pathlib import Path
import sys

import numpy as np
from research.visual_memory import c38_distribution as run, c38_design as design
from research.visual_memory.c36_audit import compare


def audit(root):
    meta = json.loads((root/"run.json").read_bytes())
    targets = design.cohort(meta["smoke"])
    if meta["targets"]!=targets or meta["revision"]!=design.MLVU["revision"]:
        raise ValueError("Wrong cohort")
    if set(meta["frame_hashes"])!=set(targets) or len(set(meta["frame_hashes"].values()))!=len(targets):
        raise ValueError("Invalid frame provenance")
    if {p.stem[5:] for p in root.glob("case_*.json")}!=set(targets):
        raise ValueError("Missing or extra cases")
    cases = {}
    total = 0
    for v,spec in targets.items():
        path = root/f"case_{v}.json"
        if run.checksum(root,v)!=json.loads(path.with_suffix(".sha256").read_bytes()):
            raise ValueError(f"Corrupt checkpoint {v}")
        case = json.loads(path.read_bytes())
        if case["video"]!=v or case["task"]!=spec.get("task","video_mme"):
            raise ValueError("Task mismatch")
        if run.b.digest(json.dumps(case["answers"],sort_keys=True).encode())!=design.MLVU["answer_sha"][v]:
            raise ValueError(f"Answer drift {v}")
        if set(case["answers"])!=set(case["scores"]):
            raise ValueError("Question mismatch")
        idx = np.array(case["masks"]["stc"])
        if "stc" in spec and (run.b.digest(json.dumps(idx.tolist()).encode())!=spec["stc"]
                             or meta["frame_hashes"][v]!=spec["frames"]):
            raise ValueError("Historical anchor mismatch")
        gram = np.load(root/f"cos_{v}.npy",allow_pickle=False)
        main,stats = design.exchange(gram,idx)
        masks,diagnostics = design.controls(idx,gram,main,stats)
        compare(case["diagnostics"],diagnostics)
        if case["masks"]!={k:a.tolist() for k,a in masks.items()}:
            raise ValueError("Candidate drift")
        first = {}
        aliases = {k:first.setdefault(a.tobytes(),k) for k,a in masks.items()}
        if case["aliases"]!=aliases:
            raise ValueError("Incorrect reuse")
        for q,row in case["scores"].items():
            if row.keys()!=masks.keys():
                raise ValueError("Missing scores")
            answer = case["answers"][q]
            for key,result in row.items():
                if result!=row[aliases[key]]:
                    raise ValueError("Identical selections scored differently")
                expected = run.lm.prior.c.metric(result["logits"],answer)
                expected.update(run.lm.prior.paired(result,row["stc"],answer))
                if any(result[k]!=x for k,x in expected.items()) or len(result["positions"])!=4:
                    raise ValueError(f"Score mismatch {q} {key}")
            total += 4*len(first)
        cases[v] = case
    compare(json.loads((root/"summary.json").read_bytes()),
            {"smoke":True} if meta["smoke"] else design.summary(cases))
    print("Verified",len(cases),"videos,",total,"distinct QA forwards")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
