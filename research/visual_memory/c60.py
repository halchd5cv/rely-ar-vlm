"""C60: event localization, sampling resolution and text chronology controls."""
import json
import os
import sys
from pathlib import Path

import numpy as np

from research.visual_memory import c58, c60_data as oracle
from research.visual_memory.c58 import b, c57, checkpoint, data

ARMS = ("full", "uniform", "cached", "native", "bare", "shuffled", "ordered")
PAIRS = (("cached","uniform"), ("cached","full"), ("native","cached"), ("native","uniform"),
         ("native","full"), ("ordered","shuffled"), ("ordered","bare"), ("full","bare"))
SOURCE = "c59_baselines_5ec19023703d"
RUN_SHA = "220b3c1a971ca0027a0948e7392e4f7ee68f4bd081da09f908333df600180c55"
FULL_SHA = "a647b063f5fe6f72d0074590f499bf6677141c49c08df4d7cc1e6303662822d0"


PREVIOUS = "c60_oracle_8ed90f353800"
PREVIOUS_SHA = "4a3d093df2b7c1adce38168f30e5e1a4f9af69c2247dffda572d3a10b81735eb"


def previous_rows(src, meta):
    if not (src/"run.json").exists():
        return {}
    run = checkpoint(src, "run")
    if run != dict(meta, commit=run["commit"]):
        return {}
    cases = {"case_"+v+".json":checkpoint(src,"case_"+v) for v in meta["frames"]}
    payload = {"run.json":run, **cases}
    if b.digest(json.dumps(payload, sort_keys=True).encode()) != PREVIOUS_SHA:
        raise ValueError("C60 six-arm source drift")
    return {case["video"]:case["records"] for case in cases.values()}


def reusable(record, sample):
    # Actual timestamps may change which cached frames are nearest.
    return {a:v for a,v in record["logits"].items() if a!="native"
            and (a not in ("uniform","cached") or record["sampling"][a]==sample[a])}


def full_rows(src, meta):
    if not (src/"run.json").exists():
        return {}
    if b.digest((src/"run.json").read_bytes()) != RUN_SHA:
        raise ValueError("Unexpected C59 source")
    source = checkpoint(src, "run")
    if source != dict(meta, commit=source["commit"]):
        return {}
    rows = {"case_"+vid+".json":[r for r in checkpoint(src,"case_"+vid)["rows"] if r["arm"]=="full"]
            for vid in meta["frames"]}
    if b.digest(json.dumps(rows, sort_keys=True).encode()) != FULL_SHA:
        raise ValueError("C59 Full drift")
    return rows


def encode(paths, runtime):
    result = c57.bm.encode_video([dict(frame_paths=paths)], *runtime[:3], vision_prompt="Describe this video.")
    if len(result[0]) != len(paths)*30 or int(result[1][0,0]) != len(paths)//2:
        raise ValueError("Unexpected visual budget")
    return result


def score(text, runtime, encoded):
    import torch
    model, proc, sub, options = runtime
    if encoded is None:
        chat = proc.apply_chat_template([{"role":"user", "content":[{"type":"text","text":text}]}],
                                        tokenize=False, add_generation_prompt=True)
        ids = torch.tensor([proc.tokenizer.encode(chat, add_special_tokens=False)], device=model.device)
        hidden = sub["language_model"](input_ids=ids, use_cache=False).last_hidden_state
        logits = sub["lm_head"](hidden[:,-1:])[0,0].float()
        return [float(logits[options[k]]) for k in data.LETTERS]
    feats, grid, seconds = encoded
    tid = int(model.config.video_token_id)
    base = c57.bm.base
    ids = base._build_prompt_ids_from_video_meta(processor=proc, tokenizer=proc.tokenizer,
        video_tid=tid, prompt_text=text, total_vis=len(feats), device=feats.device)
    raw = base._compute_video_rope_position_ids(sub["get_rope_index"], input_ids=ids,
        attention_mask=torch.ones_like(ids), video_grid_thw=grid, second_per_grid_ts=seconds,
        mm_token_type_ids=base._video_type_ids(ids, tid)).cpu().numpy()
    pos = c57.bm.apply_teacher_positions(raw, (ids[0]==tid).cpu().numpy(), "T33")
    logits, _ = base._run_lm_prefill_with_vis_embeds(submods=sub, input_ids=ids, video_tid=tid,
        vis_embeds=feats, keep_mask=torch.ones_like(ids[0],dtype=torch.bool),
        position_ids=torch.as_tensor(pos,device=ids.device), compact_pos=False, option_token_ids=options)
    return [logits[k] for k in data.LETTERS]


def evaluator(out, meta):
    cache = Path(os.getenv("DATA_ROOT","/root/autodl-tmp/datasets"))/"c58_herbench"
    raw = (cache/data.QA).read_bytes()
    ann = oracle.annotations(raw)
    root, indices = oracle.prepare(cache, data.cohort(raw), ann)
    old = previous_rows(out.parent/PREVIOUS, meta)
    prior = {} if old else full_rows(out.parent/SOURCE, meta)
    config = dict(reuse=bool(old or prior), previous=PREVIOUS_SHA if old else None,
                  frames={v:i["digest"] for v,i in indices.items()})
    if checkpoint(out,"oracle",lambda:config) != config:
        raise ValueError("C60 source changed")
    print("C60 reuse:", PREVIOUS if old else SOURCE if prior else "none", flush=True)

    def evaluate(vid, items, runtime):
        paths = items[0]["frame_paths"]
        full = None if old or prior else encode(paths, runtime)
        reused = {(r["question_id"],r["shift"]):r["logits"] for r in prior.get("case_"+vid+".json",[])}
        records = {}
        for item in items:
            q = item["question_id"]
            sample = oracle.sampling(indices[vid], ann[q]["targets"])
            logits = reusable(old[vid][q], sample) if old else {}
            for arm in ARMS:
                if arm in logits:
                    continue
                if arm=="full" and prior:
                    logits[arm] = [reused[q,i] for i in range(5)]
                    continue
                encoded = None
                question = item["question"]
                if arm=="full":
                    encoded = full
                elif arm in ("native","cached","uniform"):
                    files = [str(root/vid/f"{i}.jpg") if arm=="native" else paths[i] for i in sample[arm]]
                    encoded = encode(files, runtime)
                elif arm in ("ordered","shuffled"):
                    question = "Event log in sequence:\n"+"\n".join(ann[q][arm])+"\n\n"+question
                prompts = c58.prompts(question, item["options"])
                logits[arm] = [score(prompts[i],runtime,encoded) for i in range(5)]
                del encoded
            records[q] = dict(logits=logits, sampling=sample)
        return dict(video=vid, index=indices[vid], records=records)
    return evaluate


def audit(out):
    raw = (out/data.QA).read_bytes()
    ann, groups = oracle.annotations(raw), data.cohort(raw)
    config = checkpoint(out,"oracle")
    people, errors = {}, {"native":[], "cached":[]}
    for vid, items in groups.items():
        case = checkpoint(out,"case_"+vid)
        if (case["video"]!=vid or case["index"]["digest"]!=config["frames"][vid]
                or set(case["records"])!={x["question_id"] for x in items}):
            raise ValueError("Unexpected case "+vid)
        scores = []
        for item in items:
            q = item["question_id"]
            r = case["records"][q]
            targets = ann[q]["targets"]
            if r["sampling"]!=oracle.sampling(case["index"], targets) or set(r["logits"])!=set(ARMS):
                raise ValueError("Evidence drift "+q)
            for arm in errors:
                errors[arm].extend(np.abs(np.subtract(r["sampling"][arm+"_ms"],targets)))
            gt = data.LETTERS.index(item["answer"])
            if any(len(v)!=5 for v in r["logits"].values()):
                raise ValueError("Incomplete rotations "+q)
            scores.append([[c58.credit(v,(gt+i)%5) for i,v in enumerate(r["logits"][a])] for a in ARMS])
        people.setdefault(vid.split("-")[0],[]).append(np.mean(scores,axis=(0,2)))
    result = c58.paired_summary(people,groups,ARMS,PAIRS,{})
    result.pop("different_masks")
    result["mean_abs_time_error_ms"] = {k:float(np.mean(v)) for k,v in errors.items()}
    result["reused_full"] = config["reuse"]
    return result


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["--prepare"]:
        cache = Path(os.getenv("DATA_ROOT","/root/autodl-tmp/datasets"))/"c58_herbench"
        groups, _ = data.prepare(cache)
        oracle.prepare(cache,groups,oracle.annotations((cache/data.QA).read_bytes()))
        print("C60 READY")
    elif sys.argv[2:] == ["--audit"]:
        if audit(out) != json.loads((out/"summary.json").read_bytes()):
            raise ValueError("Summary drift")
        print("C60 verified")
    elif not sys.argv[2:]:
        c58.run(out,False,prepare_evaluator=evaluator,audit_fn=audit,commit_var="C60_COMMIT")
    else:
        raise ValueError("Unknown arguments")
