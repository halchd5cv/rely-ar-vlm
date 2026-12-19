"""C42 pilot. All answers and automatic verdicts remain available for blinded review."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from research.visual_memory import c41, c42_design as design
from research.visual_memory.c41 import b, checkpoint, data, ev

SPLIT = json.loads(Path(__file__).with_name("c42_split.json").read_bytes())
METHODS = ("single","pair","sham","diverse","contrast")
ARMS = ["stc"]+[f"{mode}_{m}" for mode in design.MODES for m in METHODS]


def validate(cohort,raw):
    c41.validate(cohort,raw)
    for entry in cohort:
        split = SPLIT[entry["video"]]
        if split["frames"]!=entry["frames"] or set(split["ids"])!={q["id"] for q in entry["items"]}:
            raise ValueError("Inputs differ from frozen C41 cohort")


def fingerprint(idx):
    return b.digest(idx.astype("<i8").tobytes())


def compare(rows,runtime,encoded):
    plan = ev.plans(encoded,runtime,rows)
    results = {}
    for row in rows:
        scores, cache = {}, {}
        for name,idx in design.masks(plan,row).items():
            h = fingerprint(idx)
            if h not in cache:
                response = ev.answer(row["question"],runtime,encoded,idx)
                cache[h] = dict(ev.grade(row,response,runtime),mask=h)
            scores[name] = cache[h]
        results[row["id"]] = scores
        print(row["id"],flush=True)
    return dict(plan=plan,scores=results)


def summarize(records):
    comparisons = [("full",arm) for arm in ARMS]+[("both","full"),("both","random"),
                    ("high","random"),("random","low"),("high","low"),("stc","random")]
    for mode in design.MODES:
        comparisons.extend([(mode+"_"+m,mode+"_contrast") for m in METHODS[:-1]])
        comparisons.append(("stc",mode+"_contrast"))
    comparisons.extend([("blind_"+m,"query_"+m) for m in METHODS])
    groups = {"all":records,"dual":[r for r in records if r["split"]!="other"],
              "strict":[r for r in records if r["split"]=="strict"]}
    report = {}
    for group,rows in groups.items():
        matrices = {}
        for left,right in comparisons:
            pairs = [(r["correct"][left],r["correct"][right]) for r in rows]
            table = c41.matrix(pairs)
            for x,y in ((1,0),(0,1)):
                table[f"{x}->{y}"] = [r["id"] for r,p in zip(rows,pairs) if p==(x,y)]
            matrices[left+"->"+right] = table
        common = [r["correct"] for r in rows if all(r["correct"][k] is not None for k in ["full",*ARMS])]
        shared = {k:c41.matrix([(s["full"],s[k]) for s in common]) for k in ARMS}
        report[group] = dict(n=len(rows),videos=len({r["video"] for r in rows}),matrices=matrices,
                             common_n=len(common),common_full_matrices=shared)
    return dict(groups=report,order=["correct","wrong"],records=records)


def audit(out):
    meta = json.loads((out/"run.json").read_bytes())
    if meta["split"] != SPLIT:
        raise ValueError("C41 split changed")
    validate(meta["cohort"],(out/"qa.json").read_bytes())
    records, review = [], {}
    for entry in meta["cohort"]:
        vid = entry["video"]
        case = checkpoint(out,"case_"+vid)
        if set(case["scores"])!=set(SPLIT[vid]["ids"]):
            raise ValueError("Question mismatch")
        plan = case["plan"]
        width = len(plan["priority"])//256
        for row in entry["items"]:
            q = row["id"]
            scores = case["scores"][q]
            masks = design.masks(plan,row)
            if set(scores)!=set(masks):
                raise ValueError("Arm mismatch")
            regions = ev.regions(row,width)
            evidence = np.unique(masks["both"]//width)
            sim = np.asarray(plan["sim"])[:,evidence].max(axis=1)
            retained, affinity, keys = {}, {}, {}
            for name,idx in masks.items():
                s = scores[name]
                if fingerprint(idx)!=s["mask"]:
                    raise ValueError("Selection drift")
                retained[name] = [len(np.intersect1d(idx,r)) for r in regions]
                if name in design.ORACLE[1:]:
                    affinity[name] = float(sim[np.setdiff1d(idx,masks["both"])//width].mean())
                key = b.digest((q+"\n"+s["response"]).encode())[:20]
                keys[name] = key
                review[key] = dict(question=row["question"],reference=row["reference"],
                                   response=s["response"],verdict=None)
            records.append(dict(row,video=vid,split=SPLIT[vid]["ids"][q],retained=retained,
                affinity=affinity,review_ids=keys,correct={k:ev.verdict(s) for k,s in scores.items()}))
    return summarize(records),dict(sorted(review.items()))


def reviewed(out,path):
    report,blind = audit(out)
    labels = json.loads(path.read_bytes())
    if set(labels)!=set(blind):
        raise ValueError("Review set mismatch")
    for k,v in labels.items():
        if dict(v,verdict=None)!=blind[k] or v["verdict"] not in (0,1,None):
            raise ValueError("Invalid review")
    for r in report["records"]:
        r["correct"] = {arm:labels[k]["verdict"] for arm,k in r["review_ids"].items()}
    return summarize(report["records"])


def run(out):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText,AutoProcessor
    cache = Path(os.getenv("DATA_ROOT","/root/autodl-tmp/datasets"))/"c41_d653521f5a6e"
    cohort = data.prepare(cache)
    raw = (cache/"qa.json").read_bytes()
    validate(cohort,raw)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    path = os.getenv("MODEL_PATH","/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(cohort=cohort,qa=data.QA,source=data.LOVR,gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),transformers=transformers.__version__,numpy=np.__version__,
                model=path,commit=os.environ["C42_COMMIT"],
                split=SPLIT,code={p.name:b.digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")})
    out.mkdir(parents=True,exist_ok=True)
    config = out/"run.json"
    if (not config.exists() and any(out.iterdir())) or (config.exists() and json.loads(config.read_bytes())!=meta):
        raise ValueError("Resume config changed")
    b.save(config,meta)
    (out/"qa.json").write_bytes(raw)
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(
        path,torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa").eval()
    runtime = (model,proc,b.base._resolve_qwen_vl_submodules(model),
               {x:int(proc.tokenizer.encode(x,add_special_tokens=False)[-1]) for x in "AB"})

    def encode(vid):
        encoded = b.encode_video([dict(frame_paths=data.paths(cache,vid))],*runtime[:3],
                                 vision_prompt="Describe this video.")
        if int(encoded[1][0,0])!=256 or len(encoded[0])%256 or len(encoded[0])<50*256:
            raise ValueError("Invalid visual grid")
        return encoded


    with torch.inference_mode():
        for i,entry in enumerate(cohort,1):
            vid = entry["video"]
            print(i,len(cohort),vid,flush=True)
            checkpoint(out,"case_"+vid,lambda:compare(entry["items"],runtime,encode(vid)))
    report, review = audit(out)
    b.save(out/"summary.json",report)
    b.save(out/"blind_review.json",review)
    for group,info in report["groups"].items():
        print(group,info["n"],{k:v["matrix"] for k,v in info["matrices"].items()
                              if k in ("high->low","blind_pair->blind_contrast","query_pair->query_contrast")})


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["--audit"]:
        for name,value in zip(("summary","blind_review"),audit(out)):
            if value!=json.loads((out/(name+".json")).read_bytes()):
                raise ValueError("Audit mismatch "+name)
        print("C42 verified")
    elif len(sys.argv)==4 and sys.argv[2]=="--review":
        b.save(out/"reviewed.json",reviewed(out,Path(sys.argv[3])))
    elif len(sys.argv)==2:
        run(out)
    else:
        raise ValueError("Unknown arguments")
