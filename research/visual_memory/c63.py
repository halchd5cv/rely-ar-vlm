"""C63: human-localized spatial rescue and two-grid temporal counterfactuals."""
import json
import random
import sys
from pathlib import Path

import numpy as np

from research.visual_memory import c58, c60, c61, c62
from research.visual_memory.c58 import checkpoint, data

ROOT = Path(__file__).resolve().parents[2]/"docs/research/c63-evidence-swap"
MASK_SHA = "d6765c80341c5625a074ba70971b13c21287c932498ff480d411c607c7c663ac"
FRAME_SHA = "8bc20c4e201ce99df6d154e3f377852decf96765ce7d93517454abace125f529"
# Reviewed temporal grid, first spatial row/column, height, width (6 x 10).
BOXES = {
    "ASII_1521": ((24,2,3,2,3),(41,2,4,2,3)),
    "ASII_1828": ((94,4,4,2,3),(189,2,3,2,4)),
    "ASII_340": ((29,3,4,2,3),(214,4,4,2,4)),
    "ASII_495": ((39,3,4,2,3),(225,3,4,2,3)),
    "ASII_590": ((57,3,4,2,3),(87,3,4,2,3)),
    "ASII_593": ((58,3,4,2,3),(175,3,4,2,3)),
}
# Labels describe the reviewed images, with no original option letters or timestamps.
PROBES = {
    "ASII_495": ("Vacuuming the floor by the glass door", "Cleaning the floor edge by the radiator"),
    "ASII_1828": ("Scooping yoghurt with a spoon", "Tipping food from a dark tray into a bowl"),
    "ASII_340": ("Handling food in a white bowl", "Cutting an orange fruit with a knife"),
}
SEEDS = range(3)
TASKS = ("first","second","pair","pair_swap","long","long_swap")


def frozen():
    with np.load(ROOT/"masks.npz",allow_pickle=False) as f:
        flags = np.unpackbits(f["bits"],axis=-1)
    result = {}
    for q, rows in zip(sorted(BOXES),flags,strict=True):
        masks = dict(full=np.arange(c62.N))
        masks.update({a:np.flatnonzero(row) for a,row in zip(c62.ARMS[1:],rows,strict=True)})
        c62.check_masks(masks)
        result[q] = masks
    if c61.digest({q:{a:m.tolist() for a,m in masks.items()} for q,masks in result.items()})!=MASK_SHA:
        raise ValueError("C62 mask drift")
    return result


def groups_for(raw):
    groups = {}
    for vid,items in data.cohort(raw).items():
        selected = [i for i in items if i["question_id"] in BOXES]
        if selected:
            groups[vid] = selected
    if sum(map(len,groups.values()))!=6 or len(groups)!=5:
        raise ValueError("Unexpected C63 cohort")
    return groups


def prepare(cache):
    groups = groups_for((cache/data.QA).read_bytes())
    hashes = {v:data.reserve.data31.frame_digest(data.frames.paths(cache,v)) for v in groups}
    if c61.digest(hashes)!=FRAME_SHA:
        raise ValueError("C58 frame drift")
    for q,masks in frozen().items():
        for arm,idx in masks.items():
            for _,mask in variants(q,arm,idx):
                if len(idx)!=len(mask):
                    raise ValueError("Budget drift")
    print("C63 READY: 5 videos, 6 questions, C62 masks verified",flush=True)
    return groups, hashes


def region(box):
    g,r,c,h,w = box
    return {60*g+10*y+x for y in range(r,r+h) for x in range(c,c+w)}


def variants(q,arm,idx):
    """Hold removals fixed across targeted and random edits within each grid."""
    yield "base",idx
    if arm=="full":
        return
    kept = set(idx.tolist())
    for seed in SEEDS:
        edits = {}
        for label,box in zip("AB",BOXES[q]):
            rng = random.Random(f"C63/{q}/{arm}/{seed}/{label}")
            area = region(box)
            outside = set(range(box[0]*60,box[0]*60+60))-area
            missing = area-kept
            drop = set(rng.sample(sorted(outside & kept),len(missing)))
            control = set(rng.sample(sorted(outside-kept),len(missing)))
            edits[label] = (drop,missing,control)
        for label in ("A","B","AB"):
            for mode,j in (("restore",1),("random",2)):
                new = kept.copy()
                for part in label:
                    new.difference_update(edits[part][0])
                    new.update(edits[part][j])
                yield f"{mode}_{label}_{seed}",np.array(sorted(new))


def placement(q,idx,task):
    """Preserve spatial offsets. Only the two annotated grids move in long_swap."""
    a,b = [box[0] for box in BOXES[q]]
    grid = idx//60
    if task in ("first","second"):
        src = idx[grid==(a if task=="first" else b)]
        return src,src%60
    if task not in TASKS:
        raise ValueError(task)
    pair = task.startswith("pair")
    src = idx[(grid==a)|(grid==b)] if pair else idx
    g = src//60
    if task.endswith("_swap"):
        g = np.where(g==a,b,np.where(g==b,a,g))
    if pair:
        g = (g==b).astype(int)
    dest = g*60+src%60
    order = np.argsort(dest)
    return src[order],dest[order]


def binary_texts(q,single):
    stem = "Which action is shown?" if single else "Which action is shown earlier?"
    a,b = PROBES[q]
    return [f"{stem}\nA. {x}\nB. {y}\nAnswer with just one letter (A or B)."
            for x,y in ((a,b),(b,a))]


def temporal(q,key):
    return q in PROBES and (key=="base" or "_AB_" in key)


def evaluator(out,meta):
    frozen_masks = frozen()

    def evaluate(vid,items,runtime):
        encoded = c60.encode(items[0]["frame_paths"],runtime)
        if encoded[1].tolist()!=[[256,12,20]]:
            raise ValueError("Unexpected spatial layout")
        records = {}
        for item in items:
            q = item["question_id"]
            original = c62.prompts(item,runtime,encoded)
            if q in PROBES:
                texts = {s:c62.prompt_tensors(binary_texts(q,s),runtime,encoded) for s in (True,False)}
            records[q] = {}
            for arm,idx in frozen_masks[q].items():
                rows = {}
                for key,mask in variants(q,arm,idx):
                    row = dict(mask=c58.b.digest(mask.astype("<i4").tobytes()),
                               logits=c62.score_layout(runtime,encoded[0],original,mask,mask))
                    if temporal(q,key):
                        for task in TASKS:
                            raw = c62.score_layout(runtime,encoded[0],texts[task in ("first","second")],
                                                   *placement(q,mask,task))
                            row[task] = [v[:2] for v in raw]
                    rows[key] = row
                records[q][arm] = rows
                print(q,arm,len(rows),flush=True)
        return dict(video=vid,records=records)
    return evaluate


def binary_metrics(row):
    # Positive margin favors the correct semantic action under both label orders.
    result = {}
    for task in TASKS:
        v = np.asarray(row[task])
        if v.shape!=(2,2) or not np.isfinite(v).all():
            raise ValueError("Invalid binary scores")
        target = int(task=="second" or task.endswith("_swap"))
        margin = (v[:,target]-v[:,1-target])*np.array([1,-1])
        result[task] = float(margin.mean())
        result[task+"_pass"] = bool(np.all(margin>0))
    result["recognized"] = result["first_pass"] and result["second_pass"]
    for task in ("pair","long"):
        result[task+"_both"] = result[task+"_pass"] and result[task+"_swap_pass"]
    result["tracking"] = result["recognized"] and result["pair_both"]
    result["tracking_long"] = result["tracking"] and result["long_both"]
    return result


def summarize_arm(q,answer,arm,idx,rows):
    scores = {}
    for key,mask in variants(q,arm,idx):
        row = rows[key]
        binary = temporal(q,key)
        if (set(row)!={"mask","logits"}.union(TASKS if binary else ())
                or row["mask"]!=c58.b.digest(mask.astype("<i4").tobytes())
                or np.shape(row["logits"])!=(5,5)):
            raise ValueError("Input or rotation drift "+q)
        gt = data.LETTERS.index(answer)
        credit = np.mean([c58.credit(v,(gt+i)%5) for i,v in enumerate(row["logits"])],axis=0)
        scores[key] = dict(accuracy=float(credit[0]),correct=bool(credit[1]>.5))
        if binary:
            scores[key].update(binary_metrics(row))
    if set(scores)!=set(rows):
        raise ValueError("Unexpected conditions")
    result = dict(base=scores["base"])
    if q in PROBES:
        result["per_trial"] = {k:{m:s[m] for m in ("recognized","pair_both","long_both")}
                               for k,s in scores.items() if "recognized" in s}
    if arm=="full":
        return result
    result["missing"] = [len(region(box)-set(idx.tolist())) for box in BOXES[q]]
    for label in ("A","B","AB"):
        for mode in ("restore","random"):
            name = mode+"_"+label
            samples = [scores[name+"_"+str(i)] for i in SEEDS]
            result[name] = {k:float(np.mean([s[k] for s in samples])) for k in samples[0]}
        result["gain_"+label] = result["restore_"+label]["accuracy"]-result["random_"+label]["accuracy"]
    return result


def audit(out):
    groups = groups_for((out/data.QA).read_bytes())
    if c61.digest(checkpoint(out,"run")["frames"])!=FRAME_SHA:
        raise ValueError("Unexpected frame source")
    masks = frozen()
    results = {}
    for vid,items in groups.items():
        case = checkpoint(out,"case_"+vid)
        if case["video"]!=vid or set(case["records"])!={i["question_id"] for i in items}:
            raise ValueError("Case drift "+vid)
        for item in items:
            q = item["question_id"]
            record = case["records"][q]
            if set(record)!=set(c62.ARMS):
                raise ValueError("Arm drift "+q)
            results[q] = {a:summarize_arm(q,item["answer"],a,idx,record[a]) for a,idx in masks[q].items()}
    flips = {}
    for arm in c62.ARMS[1:]:
        counts = dict.fromkeys(("11","10","01","00"),0)
        for row in results.values():
            cell = "".join(str(int(row[a]["base"]["correct"])) for a in ("full",arm))
            counts[cell] += 1
        flips[arm] = counts
    return dict(questions=results,mask_sha=MASK_SHA,base_flips=flips)


def finish(out):
    result = audit(out)
    c58.b.save(out/"details.json",result["questions"])
    return summary(result)


def summary(result):
    return dict(mask_sha=MASK_SHA,base_flips=result["base_flips"],
                gains={q:{a:[row[a]["gain_"+label] for label in ("A","B","AB")]
                          for a in c62.ARMS[1:]} for q,row in result["questions"].items()},
                order_495={a:v["per_trial"] for a,v in result["questions"]["ASII_495"].items()})


if __name__=="__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:]==["--audit"]:
        result = audit(out)
        if (summary(result)!=json.loads((out/"summary.json").read_bytes())
                or result["questions"]!=json.loads((out/"details.json").read_bytes())):
            raise ValueError("Summary drift")
        print("C63 verified")
    elif sys.argv[2:] in ([],["--prepare"]):
        c58.run(out,bool(sys.argv[2:]),prepare_data=prepare,prepare_evaluator=evaluator,
                audit_fn=finish,commit_var="C63_COMMIT")
    else:
        raise ValueError("Unknown arguments")
