"""C43 selective pairing with C42 reference checks and blind review."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from research.visual_memory import c42, c43_design as design, c43_report as report
from research.visual_memory.c42 import SPLIT, b, checkpoint, data, ev, fingerprint, validate

# First C42 video, ordered by design.BASE. No raw answers in the source tree.
REFERENCE = dict(mask="7cca204a270926ff0d0716c99f6be0c2bfde61d0401141b0bd000b32fba7ddcb",
                 response="5c323ae49d68b4ed3e2fa37e1fc148cb0daacd82d5fcb940bec7ec43c18e216f",
                 margins="7c189aa8a27ef2bd7d873984606c9a1a311ef18e705e017c7cfcdf68153c8c3a")


def check_reference(scores):
    for field,expected in REFERENCE.items():
        values = [scores["lvs2022"][arm][field] for arm in design.BASE]
        if b.digest(json.dumps(values).encode())!=expected:
            raise ValueError("C42 first-video drift: "+field+" (check model, GPU and versions)")


def timed(fn):
    import torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    value = fn()
    torch.cuda.synchronize()
    return value,dict(seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated())


def compare(entry,runtime,encode):
    vid = entry["video"]
    encoded,encoding = timed(lambda:encode(vid))
    # Shared C41 plan includes the historical blind prompt. Time query passes separately.
    plan,shared = timed(lambda:ev.plans(encoded,runtime,[]))
    stc = np.asarray(plan["stc"])
    results,profiles = {},{}
    for row in entry["items"]:
        q = row["id"]
        relevance,prefill = timed(lambda:ev.pilot.relevance(row["question"],runtime,*encoded,stc))
        plan["salience"][q] = relevance.tolist()
        (masks,_),selection = timed(lambda:design.masks(plan,q))
        scores,cache,generation = {},{},{}
        for arm,idx in masks.items():
            h = fingerprint(idx)
            if h not in cache:
                response,generation[arm] = timed(lambda:ev.answer(row["question"],runtime,encoded,idx))
                scores[arm] = dict(ev.grade(row,response,runtime),mask=h)
                cache[h] = arm
            else:
                scores[arm] = scores[cache[h]]
                generation[arm] = dict(reused=cache[h])
        profiles[q] = dict(query=prefill,selection_all=selection,generation=generation)
        results[q] = scores
        print(q,flush=True)
    if "lvs2022" in results:
        check_reference(results)
    return dict(plan=plan,scores=results,timing=dict(encoding=encoding,shared=shared,items=profiles))


def audit(out):
    meta = json.loads((out/"run.json").read_bytes())
    if meta["split"]!=SPLIT:
        raise ValueError("Split changed")
    validate(meta["cohort"],(out/"qa.json").read_bytes())
    records,review = [],{}
    for entry in meta["cohort"]:
        vid = entry["video"]
        case = checkpoint(out,"case_"+vid)
        if set(case["scores"])!=set(SPLIT[vid]["ids"]):
            raise ValueError("Question mismatch")
        if "lvs2022" in case["scores"]:
            check_reference(case["scores"])
        for row in entry["items"]:
            q = row["id"]
            scores = case["scores"][q]
            masks,keys = design.masks(case["plan"],q)
            if set(scores)!=set(design.ARMS):
                raise ValueError("Arm mismatch")
            review_ids,seen = {},{}
            for arm,idx in masks.items():
                s = scores[arm]
                if fingerprint(idx)!=s["mask"] or seen.setdefault(s["mask"],s)!=s:
                    raise ValueError("Selection or duplicate output drift")
                key = b.digest((q+"\n"+s["response"]).encode())[:20]
                review_ids[arm] = key
                review[key] = dict(question=row["question"],reference=row["reference"],
                                   response=s["response"],verdict=None)
            records.append(dict(id=q,video=vid,split=SPLIT[vid]["ids"][q],review_ids=review_ids,
                evidence=report.evidence(keys,row["windows"]),keys=keys,
                correct={k:ev.verdict(s) for k,s in scores.items()}))
    return report.summarize(records),dict(sorted(review.items()))


def reviewed(out,path):
    auto,blind = audit(out)
    labels = json.loads(path.read_bytes())
    if set(labels)!=set(blind):
        raise ValueError("Review set mismatch")
    for k,v in labels.items():
        if dict(v,verdict=None)!=blind[k] or v["verdict"] not in (0,1,None):
            raise ValueError("Invalid review")
    for r in auto["records"]:
        r["correct"] = {arm:labels[k]["verdict"] for arm,k in r["review_ids"].items()}
    return report.summarize(auto["records"],manual=True)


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
                model=path,commit=os.environ["C43_COMMIT"],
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
        if cohort[0]["video"]!="iwXp1fT89-M":
            raise ValueError("C42 first video changed")
        warm = encode(cohort[0]["video"])
        ev.answer(cohort[0]["items"][0]["question"],runtime,warm,np.arange(3500))
        del warm
        for i,entry in enumerate(cohort,1):
            vid = entry["video"]
            print(i,len(cohort),vid,flush=True)
            case = checkpoint(out,"case_"+vid,lambda:compare(entry,runtime,encode))
            if i==1:
                check_reference(case["scores"])
                print("C42 first video verified",flush=True)
    summary, review = audit(out)
    b.save(out/"summary.json",summary)
    b.save(out/"blind_review.json",review)
    print(summary["groups"]["all"],summary["evidence"],flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["--audit"]:
        for name,value in zip(("summary","blind_review"),audit(out)):
            if value!=json.loads((out/(name+".json")).read_bytes()):
                raise ValueError("Audit mismatch "+name)
        print("C43 verified")
    elif len(sys.argv)==4 and sys.argv[2]=="--review":
        b.save(out/"reviewed.json",reviewed(out,Path(sys.argv[3])))
    elif len(sys.argv)==2:
        run(out)
    else:
        raise ValueError("Unknown arguments")
