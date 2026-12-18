"""Read-only offline audit. Inputs are self-contained apart from the pinned code."""
import json
from pathlib import Path
import sys
import numpy as np
from research.visual_memory import c34_abd as run


def validate(rows, answer):
    for row in rows.values():
        metrics = run.c.metric(row["logits"], answer)
        if any(row[key] != value for key, value in metrics.items()) or len(row["positions"]) != 4:
            raise ValueError("Score mismatch")


def audit(root):
    meta = json.loads((root/"run.json").read_bytes())
    smoke = meta["smoke"]
    targets = {v:t for v,t in run.inputs.TARGETS.items() if not smoke or v in run.c.VIDEOS.values()}
    if meta["targets"] != targets:
        raise ValueError("Wrong cohort")
    cases = []
    total = 0
    for v,spec in targets.items():
        path = root/f"case_{v}.json"
        if run.b.digest(path.read_bytes()) != json.loads(path.with_suffix(".sha256").read_bytes()):
            raise ValueError("Case digest mismatch")
        case = json.loads(path.read_bytes())
        masks = case["indices"]
        expected = 62 if spec["split"] == "dev24" or v == "rSnQR7vGqMY" else 17
        if smoke:
            expected = 4 if spec["split"] == "dev24" else 3
        if len(masks)!=expected or run.b.digest(json.dumps(masks["stc3500"]).encode()) != spec["stc"]:
            raise ValueError(f"Arm count or STC mismatch: {v}")
        questions = [q for q in spec["questions"] if not smoke or q in run.inputs.FACTS]
        if sorted(case["scores"]) != questions or case["split"] != spec["split"]:
            raise ValueError("Question mismatch")
        for q,rows in case["scores"].items():
            if rows.keys()!=masks.keys():
                raise ValueError("Missing arm")
            answer = case["answers"][q]
            validate(rows,answer)
            for row in rows.values():
                if any(row[k]!=x for k,x in run.paired(row,rows["full"],answer).items()):
                    raise ValueError("Pairing mismatch")
            total += 4*len(rows)
        if v in run.c.VIDEOS.values():
            a = case["A"]
            if len(a["probes"])!=3 or a["hashes"]["original"]!=spec["frames"]:
                raise ValueError("Missing evidence checks")
            for probe in a["probes"]:
                rows = a["scores"][probe["question_id"]]
                validate(rows,probe["answer"])
                for key in ("full","stc3500"):
                    for name in a["hashes"]:
                        if rows[name+"_"+key]["positions"] != rows["original_"+key]["positions"]:
                            raise ValueError("Mask changed positions")
                total += len(rows)*4
        cases.append(dict(split=case["split"],scores=case["scores"]))
    if not smoke:
        summary = run.d.summarize(cases)
        if summary != json.loads((root/"summary.json").read_bytes()):
            raise ValueError("Summary mismatch")
    print("Verified videos",len(cases),"scores",total)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
