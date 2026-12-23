"""C59: measure compression loss on the fixed C58 HERBench cohort."""
import json
import sys
from pathlib import Path

import numpy as np

from research.visual_memory import c58
from research.visual_memory.c58 import b, c57, checkpoint, data

BASE = ("full", "stc", "tde65_single")
ARMS = BASE + c58.ARMS
PAIRS = (("stc", "full"), ("tde65_single", "full"), ("tde65_single", "stc")) + tuple(
    (arm, ref) for arm in c58.ARMS for ref in BASE)
SOURCE = "c58_abd_ae0dff4f7233"
RUN_SHA = "df8a3dc4c7fde0b41c2dd17819e4a2137912200b125210e8361d28fb71f2cb3d"
ROWS_SHA = "0bb412a1fd382be964ac1108f3d2702a2f59d1b0624b936bd20bbb5349c33a86"


def masks(plan, qid, prior=None):
    abd, keys = c58.masks(plan, qid)
    # C58's fg_single uses the same TDE65 temporal medoids as C57.
    # Restore original spatial priority for the TDE65 Single baseline.
    priority = np.asarray(plan["priority"])
    idx = c58.c44_design._pack(keys["fg_single"], np.asarray(plan["core"]), len(priority)//256, priority)
    keys["tde65_single"] = keys["fg_single"]
    result = dict(full=np.arange(len(priority)), stc=np.asarray(plan["stc"]), tde65_single=idx)
    if prior is None:
        result.update(abd)
    else:
        for arm, selection in abd.items():
            if c57.c55.mask_fingerprint(selection) != prior["mask_hashes"][qid][arm]:
                raise ValueError("C58 selection drift "+qid+" "+arm)
    return result, keys


def check_source_rows(cases):
    rows = {"case_"+vid+".json":[r for r in case["rows"] if r["arm"] in c58.ARMS]
            for vid,case in cases.items()}
    if b.digest(json.dumps(rows, sort_keys=True).encode()) != ROWS_SHA:
        raise ValueError("Unexpected C58 predictions")


def evaluator(out, meta):
    src = out.parent/SOURCE
    reuse = False
    if (src/"run.json").exists():
        if b.digest((src/"run.json").read_bytes()) != RUN_SHA:
            raise ValueError("Unexpected C58 run")
        source = checkpoint(src, "run")
        if meta["frames"] != source["frames"]:
            raise ValueError("C58 frame mismatch")
        reuse = source == dict(meta, commit=source["commit"])
    if checkpoint(out, "reuse", lambda:reuse) != reuse:
        raise ValueError("Resume source changed")
    if reuse:
        cases = {v:checkpoint(src, "case_"+v) for v in meta["frames"]}
        check_source_rows(cases)
    print("Reusing verified C58 predictions" if reuse else "Running all six arms", flush=True)

    def evaluate(vid, items, runtime):
        prior = cases[vid] if reuse else None
        case = c57.evaluate_video(vid, items, runtime, mask_fn=lambda p,q:masks(p,q,prior),
                                  assoc_arms=c58.ARMS, letters=data.LETTERS, make_prompts=c58.prompts)
        if reuse:
            if case["grid"] != prior["grid"]:
                raise ValueError("Grid drift "+vid)
            case["rows"].extend(prior["rows"])
            for q, original in prior["mask_hashes"].items():
                case["mask_hashes"][q].update(original)
        return case
    return evaluate


def audit(out):
    groups = data.cohort((out/data.QA).read_bytes())
    cases = {vid:checkpoint(out, "case_"+vid) for vid in groups}
    reuse = checkpoint(out, "reuse")
    if reuse:
        check_source_rows(cases)
    for vid,case in cases.items():
        full = c57.c55.mask_fingerprint(np.arange(case["n"]))
        if case["n"] != 15360 or any(h["full"] != full for h in case["mask_hashes"].values()):
            raise ValueError("Full mask drift "+vid)
    result = c58.summarize(cases, groups, arms=ARMS, pairs=PAIRS)
    result["reused_c58"] = reuse
    result["abd"] = c58.summarize(
        {vid:dict(case, rows=[r for r in case["rows"] if r["arm"] in c58.ARMS])
         for vid,case in cases.items()}, groups)
    return result


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["--audit"]:
        if audit(out) != json.loads((out/"summary.json").read_bytes()):
            raise ValueError("C59 summary drift")
        print("C59 verified")
    else:
        c58.run(out, False, prepare_evaluator=evaluator, audit_fn=audit, commit_var="C59_COMMIT")
