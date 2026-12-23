"""C58: isolate ordering (A-B) and positive-admission filtering (B-D)."""
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

from research.visual_memory import c39_links, c44_design, c56_design, c57, c58_data as data
from research.visual_memory.c42 import b, checkpoint

ARMS = ("A", "B", "D")
PAIRS = (("A", "B"), ("B", "D"))


def masks(plan, qid):
    reps = c39_links.medoids(np.asarray(plan["sim"]))
    s = c44_design.deconfound_salience(plan["salience"][qid], plan["salience"]["blind"], alpha=.65)
    sel = c56_design.bilateral_choose(plan["fg_sim"], s, reps, bridge=True)
    keys = dict(fg_single=sel["single"], A=sel["ours"], B=sel["bridge"], D=sel["matched"])
    priority = np.asarray(plan["fg_priority"])
    core = np.asarray(plan["core"])
    result = {}
    for arm in ARMS:
        if len(set(keys[arm])) != 32 or set(sel["single"])-set(keys[arm]) != set(sel["single"])-set(keys["A"]):
            raise ValueError("Mismatched deletions "+qid)
        idx = c44_design._pack(keys[arm], core, len(priority)//256, priority)
        if len(idx) != 3500 or not np.all(np.diff(idx)>0) or idx[0]<0 or idx[-1]>=len(priority):
            raise ValueError("Invalid mask "+qid)
        result[arm] = idx
    return result, keys


def prompts(question, options):
    result = {}
    for shift in range(5):
        lines = [f"{letter}. {options[(i-shift)%5]}" for i,letter in enumerate(data.LETTERS)]
        result[shift] = "\n".join([question, *lines, "Answer with just one letter (A, B, C, D or E)."])
    return result


def credit(logits, gt):
    v = np.asarray(logits)
    if v.shape != (5,) or not np.isfinite(v).all():
        raise ValueError("Invalid five-way logits")
    top = v == v.max()
    return [float(top[gt])/top.sum(), int(top[gt] and top.sum()==1), int(v.argmax()==gt)]


def summarize(cases, groups, *, arms=ARMS, pairs=PAIRS):
    # Equal weight per participant, then per video, question and rotation.
    people = {}
    distinct = {a+"-"+b:0 for a,b in pairs}
    for vid, items in groups.items():
        case = cases[vid]
        answers = {x["question_id"]:x["answer"] for x in items}
        expected = set(itertools.product(answers, arms, range(5)))
        scores = {arm:[] for arm in arms}
        seen = {}
        for q in answers:
            for a, ref in pairs:
                hashes = case["mask_hashes"][q]
                distinct[a+"-"+ref] += int(hashes[a] != hashes[ref])
        for row in case["rows"]:
            q, arm, shift = row["question_id"], row["arm"], row["shift"]
            expected.remove((q, arm, shift))
            h = case["mask_hashes"][q][arm]
            budget = case["n"] if arm == "full" else 3500
            if (row["video_id"] != vid or row["answer"] != answers[q] or row["tokens"] != budget
                    or row["mask_hash"] != h or seen.setdefault((q,h,shift), row["logits"]) != row["logits"]):
                raise ValueError("Case drift "+vid)
            gt = (data.LETTERS.index(answers[q])+shift)%5
            scores[arm].append(credit(row["logits"], gt))
        if expected:
            raise ValueError("Missing rows "+vid)
        people.setdefault(vid.split("-")[0], []).append([np.mean(scores[a], axis=0) for a in arms])
    return paired_summary(people, groups, arms, pairs, distinct)


def paired_summary(people, groups, arms, pairs, distinct):
    values = np.array([np.mean(v, axis=0) for v in people.values()])
    acc = dict(zip(arms, values.mean(0).tolist()))
    signs = np.array(list(itertools.product((-1,1), repeat=len(people))))
    draws = np.random.default_rng(58).integers(len(people), size=(10000,len(people)))
    comparisons = {}
    for a, ref in pairs:
        delta = values[:,arms.index(a),0]-values[:,arms.index(ref),0]
        p = np.mean(np.abs(signs @ delta) >= abs(delta.sum())-1e-12)
        comparisons[a+"-"+ref] = dict(delta=float(delta.mean()), p=float(p),
            ci95=np.percentile(delta[draws].mean(1), [2.5,97.5]).tolist())
    for k,p in c57._holm_adjust({k:v["p"] for k,v in comparisons.items()}).items():
        comparisons[k]["holm_p"] = p
    return dict(participants=len(people), videos=len(groups), questions=sum(map(len,groups.values())),
                order=["tie_fraction","strict","argmax"], accuracy=acc, comparisons=comparisons,
                different_masks=distinct)


def audit(out):
    groups = data.cohort((out/data.QA).read_bytes())
    cases = {vid:checkpoint(out, "case_"+vid) for vid in groups}
    return summarize(cases, groups)


def run(out, prepare_only, *, prepare_evaluator=None, audit_fn=audit, commit_var="C58_COMMIT", prepare_data=data.prepare):
    cache = Path(os.getenv("DATA_ROOT", "/root/autodl-tmp/datasets"))/"c58_herbench"
    groups, hashes = prepare_data(cache)
    if prepare_only:
        return
    import torch
    import transformers
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(58)
    path = os.getenv("MODEL_PATH", "/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(revision=data.REV, frames=hashes, model=path, commit=os.environ[commit_var],
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                numpy=np.__version__, transformers=transformers.__version__)
    if checkpoint(out, "run", lambda:meta) != meta:
        raise ValueError("Resume configuration changed")
    evaluate = prepare_evaluator(out, meta) if prepare_evaluator else None
    (out/data.QA).write_bytes((cache/data.QA).read_bytes())
    proc = transformers.AutoProcessor.from_pretrained(path)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map={"":0}, attn_implementation="sdpa").eval()
    tokens = {k:proc.tokenizer.encode(k, add_special_tokens=False) for k in data.LETTERS}
    if any(len(v)!=1 for v in tokens.values()) or len({v[0] for v in tokens.values()})!=5:
        raise ValueError("Invalid answer tokens")
    runtime = model, proc, c57.bm.base._resolve_qwen_vl_submodules(model), {k:v[0] for k,v in tokens.items()}
    with torch.inference_mode():
        for i,(vid,items) in enumerate(groups.items(),1):
            print(i, len(groups), vid, flush=True)
            items[0]["frame_paths"] = data.frames.paths(cache,vid)
            if evaluate is None:
                checkpoint(out,"case_"+vid, lambda:c57.evaluate_video(
                    vid,items,runtime,mask_fn=masks,assoc_arms=ARMS,letters=data.LETTERS,make_prompts=prompts))
            else:
                checkpoint(out,"case_"+vid, lambda:evaluate(vid,items,runtime))
    result = audit_fn(out)
    b.save(out/"summary.json",result)
    print(result)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["--audit"]:
        if audit(out) != json.loads((out/"summary.json").read_bytes()):
            raise ValueError("C58 summary drift")
        print("C58 verified")
    elif sys.argv[2:] in ([], ["--prepare"]):
        run(out, bool(sys.argv[2:]))
    else:
        raise ValueError("Unknown arguments")
