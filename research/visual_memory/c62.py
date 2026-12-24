"""C62: does post-encoder compression attenuate the effect of chronological order?"""
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

from research.visual_memory import c58, c60, c61
from research.visual_memory.c58 import c57, checkpoint, data

ARMS = ("full", "stc", "blind", "stem", "actions")
BLOCK = 120  # Four frames = two temporal grids of 60 spatial tokens each.
N = 128*BLOCK
BM = c57.bm


def prepare(cache):
    groups = data.cohort((cache/data.QA).read_bytes())
    hashes = {v:data.reserve.data31.frame_digest(data.frames.paths(cache,v)) for v in groups}
    if c61.digest(hashes)!=c61.FRAMES_SHA:
        raise ValueError("C58 frame drift")
    if len({i["question"] for items in groups.values() for i in items})!=1:
        raise ValueError("Expected one shared HERBench stem")
    print("C62 READY: 31 videos, 154 questions, C58 frames verified", flush=True)
    return groups, hashes


def orders(q):
    result = [list(range(128))]
    for seed in range(3):
        order = result[0].copy()
        random.Random(f"C62/{q}/{seed}").shuffle(order)
        result.append(order)
    return result


def layout(idx, order):
    # order[d] identifies the source block at destination d. Preserve all
    # intra-block offsets and pair the original embeddings with new T33 slots.
    if sorted(order)!=list(range(128)):
        raise ValueError("Invalid permutation")
    dest = np.argsort(order)[idx//BLOCK]*BLOCK + idx%BLOCK
    perm = np.argsort(dest)
    return idx[perm], dest[perm]


def single(reps, priority, core, query, blind):
    salience = c58.c44_design.deconfound_salience(query,blind,alpha=.65)
    keys = reps[np.argsort(-salience[reps],kind="stable")[:32]]
    return c58.c44_design._pack(keys,core,60,priority)


def check_masks(masks):
    if set(masks)!=set(ARMS):
        raise ValueError("Missing arm")
    for arm, idx in masks.items():
        if (idx.shape!=((N if arm=="full" else 3500),) or idx.dtype.kind not in "iu"
                or idx[0]<0 or idx[-1]>=N or not np.all(idx[1:]>idx[:-1])):
            raise ValueError("Invalid mask "+arm)


def prompts(item, runtime, encoded):
    return prompt_tensors(c58.prompts(item["question"],item["options"]).values(),runtime,encoded)


def prompt_tensors(texts, runtime, encoded):
    import torch
    model, proc, sub, _ = runtime
    feats, grid, seconds = encoded
    tid = int(model.config.video_token_id)
    base = BM.base
    result = []
    for text in texts:
        ids = base._build_prompt_ids_from_video_meta(processor=proc,tokenizer=proc.tokenizer,
            video_tid=tid,prompt_text=text,total_vis=N,device=feats.device)
        raw = base._compute_video_rope_position_ids(sub["get_rope_index"],input_ids=ids,
            attention_mask=torch.ones_like(ids),video_grid_thw=grid,second_per_grid_ts=seconds,
            mm_token_type_ids=base._video_type_ids(ids,tid)).cpu().numpy()
        vis = (ids[0]==tid).cpu().numpy()
        result.append((ids,vis,BM.apply_teacher_positions(raw,vis,"T33")))
    return result


def score(runtime, feats, texts, idx, order):
    return score_layout(runtime,feats,texts,*layout(idx,order))


def score_layout(runtime, feats, texts, source, dest):
    import torch
    model, _, sub, options = runtime
    bank = feats.index_select(0,torch.as_tensor(source,device=feats.device))
    rows = []
    for ids, vis, pos in texts:
        keep = ~vis
        keep[np.flatnonzero(vis)[dest]] = True
        packed = ids[:,torch.as_tensor(keep,device=ids.device)]
        logits, _ = BM.base._run_lm_prefill_with_vis_embeds(submods=sub,input_ids=packed,
            video_tid=int(model.config.video_token_id),vis_embeds=bank,
            keep_mask=torch.ones_like(packed[0],dtype=torch.bool),
            position_ids=torch.as_tensor(pos[:,:,keep].copy(),device=ids.device),
            compact_pos=False,option_token_ids=options)
        rows.append([float(logits[k]) for k in data.LETTERS])
    return rows


def evaluate(vid, items, runtime):
    import torch
    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    start = now()
    encoded = c60.encode(items[0]["frame_paths"],runtime)
    feats, grid, _ = encoded
    timing = {"encode":now()-start}
    start = now()
    stc = BM.select(feats,grid,"stc_gaussian",3500)
    core = BM.select(feats,grid,"stc_gaussian",2220)
    x = torch.nn.functional.normalize(feats.float(),dim=-1).reshape(256,60,-1)
    mean = torch.nn.functional.normalize(x.mean(1),dim=1)
    reps = c58.c39_links.medoids((mean@mean.T).cpu().numpy().astype(float))
    priority = (x*mean[:,None,:]).sum(-1).cpu().numpy().ravel()
    del x, mean
    timing["shared_plan"] = now()-start

    def probe(label, text):
        start = now()
        values = c57.pilot.relevance(text,runtime,*encoded,stc)
        timing[label] = now()-start
        return values

    blind = probe("blind",c57.design.BLIND_PROMPT)
    stem = probe("stem",items[0]["question"])
    fixed = dict(full=np.arange(N),stc=stc,blind=single(reps,priority,core,blind,blind),
                 stem=single(reps,priority,core,stem,blind))
    records = {}
    for item in items:
        q = item["question_id"]
        query = probe(q,item["retrieval"])
        masks = dict(fixed,actions=single(reps,priority,core,query,blind))
        check_masks(masks)
        texts = prompts(item,runtime,encoded)
        permutations = orders(q)
        logits = {}
        start = now()
        for a, idx in masks.items():
            logits[a] = [score(runtime,feats,texts,idx,order) for order in permutations]
        records[q] = dict(masks={a:i.tolist() for a,i in masks.items()},orders=permutations,
                          logits=logits,scoring_s=now()-start)
        print("C62",vid,q,flush=True)
    return dict(video=vid,seconds=timing,records=records)


def metrics(logits, answer):
    # First average rotations within each seed. Never treat seeds as more participants.
    if np.shape(logits)!=(4,5,5):
        raise ValueError("Incomplete order/rotation scores")
    gt = data.LETTERS.index(answer)
    values = np.array([[c58.credit(v,(gt+i)%5) for i,v in enumerate(rows)]
                       for rows in logits]).mean(1)
    return values[0], values[1:].mean(0)


def contrasts(scores):
    # Shape: arm x (ordered, shuffled) x metric. D_m = E_full - E_m.
    ordered, shuffled = scores[:,0], scores[:,1]
    return np.vstack((ordered,shuffled,ordered-shuffled))


def summarize(people, groups):
    names = ARMS+tuple(a+"_shuffle" for a in ARMS)+tuple(a+"_effect" for a in ARMS)
    pairs = (("full","full_shuffle"),)+tuple(("full_effect",a+"_effect") for a in ARMS[1:])
    result = c58.paired_summary(people,groups,names,pairs,{})
    result.pop("different_masks")
    result["effects"] = {a:result["accuracy"].pop(a+"_effect") for a in ARMS}
    result["participant_losses"] = {}
    for person, videos in people.items():
        effects = np.mean(videos,axis=0)[-len(ARMS):,0]
        result["participant_losses"][person] = dict(zip(ARMS[1:],(effects[0]-effects[1:]).tolist()))
    return result


def audit(out):
    groups = data.cohort((out/data.QA).read_bytes())
    if c61.digest(checkpoint(out,"run")["frames"])!=c61.FRAMES_SHA:
        raise ValueError("Unexpected frame source")
    people, rows = {}, {}
    flips = {a:dict.fromkeys(("11","10","01","00"),0) for a in ARMS[1:]}
    costs = {"blind":[], "stem":[], "actions":[]}
    for vid, items in groups.items():
        case = checkpoint(out,"case_"+vid)
        if case["video"]!=vid or set(case["records"])!={i["question_id"] for i in items}:
            raise ValueError("Case drift "+vid)
        for a in ("blind","stem"):
            costs[a].append(case["seconds"][a])
        scores, fixed = [], {}
        for item in items:
            q = item["question_id"]
            r = case["records"][q]
            costs["actions"].append(case["seconds"][q])
            masks = {a:np.asarray(idx) for a,idx in r["masks"].items()}
            check_masks(masks)
            if r["orders"]!=orders(q) or set(r["logits"])!=set(ARMS):
                raise ValueError("Order drift "+q)
            for a in ARMS[:-1]:
                if fixed.setdefault(a,r["masks"][a])!=r["masks"][a]:
                    raise ValueError("Question-dependent mask "+a)
            s = np.array([metrics(r["logits"][a],item["answer"]) for a in ARMS])
            scores.append(contrasts(s))
            rows[q] = dict(video=vid,ordered=s[:,0,0].tolist(),shuffled=s[:,1,0].tolist(),flip={})
            # Binary diagnostic only: strict win on at least 3 of 5 rotations.
            for i,a in enumerate(ARMS[1:],1):
                cell = str(int(s[0,0,1]>.5))+str(int(s[i,0,1]>.5))
                flips[a][cell] += 1
                rows[q]["flip"][a] = cell
        people.setdefault(vid.split("-")[0],[]).append(np.mean(scores,axis=0))
    result = summarize(people,groups)
    result["flips"] = {a:{k:[n,n/len(rows)] for k,n in counts.items()} for a,counts in flips.items()}
    result["probe_seconds_mean"] = {a:float(np.mean(v)) for a,v in costs.items()}
    return result,dict(arms=list(ARMS),questions=rows)


def review_template(out, raw):
    # Kept separate from logits, answer keys and selection. Inclusive 512-frame indices.
    groups = data.cohort(raw)
    with (out/"review.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video","qid","question","A","B","C","D","E","a0","a1","b0","b1",
                         "a_only","b_only","both","reason"])
        for vid, items in groups.items():
            for i in items:
                writer.writerow([vid,i["question_id"],i["question"],*i["options"],*([""]*8)])


def evidence_review(out, path):
    """Descriptive subset only. Human labels never enter the GPU evaluator."""
    _, flips = audit(out)
    selected, seen = {}, set()
    with path.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            q = row["qid"]
            r = flips["questions"][q]
            if q in seen or row["video"]!=r["video"]:
                raise ValueError("Invalid review key "+q)
            seen.add(q)
            flags = tuple(row[k] for k in ("a_only","b_only","both"))
            if not all(x in ("","0","1") for x in flags):
                raise ValueError("Expected 0/1 labels "+q)
            if flags!=("0","0","1"):
                continue
            a,b,c,d = (int(row[k]) for k in ("a0","a1","b0","b1"))
            if not (0<=a<=b<c<=d<512 and b//4<c//4):
                raise ValueError("Evidence must occupy separate blocks "+q)
            masks = checkpoint(out,"case_"+r["video"])["records"][q]["masks"]
            support = {}
            for arm, idx in masks.items():
                grids = np.asarray(idx)//60
                support[arm] = [int(np.sum((grids>=lo//2)&(grids<=hi//2))) for lo,hi in ((a,b),(c,d))]
            selected[q] = dict(r,intervals=[[a,b],[c,d]],grid_tokens=support)
    counts = {arm:{cell:sum(r["flip"][arm]==cell for r in selected.values())
                   for cell in ("11","10","01","00")} for arm in ARMS[1:]}
    return dict(review_sha=c58.b.digest(path.read_bytes()),arms=list(ARMS),
                n=len(selected),flips=counts,questions=selected)


def finish(out):
    result, rows = audit(out)
    c58.b.save(out/"flips.json",rows)
    return result


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if len(sys.argv)==4 and sys.argv[2]=="--review":
        result = evidence_review(out,Path(sys.argv[3]))
        c58.b.save(out/"reviewed.json",result)
        print("Reviewed two-clip questions:",result["n"])
    elif sys.argv[2:]==["--audit"]:
        for name,obj in zip(("summary","flips"),audit(out)):
            if json.loads((out/(name+".json")).read_bytes())!=obj:
                raise ValueError("Drift "+name)
        print("C62 verified")
    elif sys.argv[2:] in ([],["--prepare"]):
        c58.run(out,bool(sys.argv[2:]),prepare_data=prepare,prepare_evaluator=lambda out,meta:evaluate,
                audit_fn=finish,commit_var="C62_COMMIT")
        if not (out/"review.csv").exists():
            out.mkdir(parents=True,exist_ok=True)
            cache = Path(os.getenv("DATA_ROOT","/root/autodl-tmp/datasets"))/"c58_herbench"
            review_template(out,(cache/data.QA).read_bytes())
