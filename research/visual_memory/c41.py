"""Run all C41 controls before evaluating any compression arm."""
from pathlib import Path
import json
import os
import sys
import numpy as np

from research.visual_memory import c41_data as data, c41_eval as ev
from research.visual_memory.c40 import checkpoint

b = ev.b
ARMS = ev.design.ARMS


def matrix(pairs):
    table = [[sum(x==i and y==j for x,y in pairs) for j in (1,0)] for i in (1,0)]
    n = sum(map(sum,table))
    return dict(matrix=table,n=n,unresolved=len(pairs)-n,before=sum(table[0])/n if n else None,
                after=(table[0][0]+table[1][0])/n if n else None)


def summarize(records):
    comparisons = [("full",arm) for arm in ARMS]
    for tag in ("blind","query"):
        comparisons.extend((tag+"_"+k,tag+"_pair") for k in ("single","sham"))
    comparisons.extend(("blind_"+k,"query_"+k) for k in ev.design.MODES)
    tables, flips = {}, []
    for left,right in comparisons:
        pairs = [(r["correct"][left],r["correct"][right]) for r in records]
        name = left+"->"+right
        tables[name] = matrix(pairs)
        for r,(x,y) in zip(records,pairs):
            if None not in (x,y) and x!=y:
                flips.append(dict(video=r["video"],id=r["id"],comparison=name,transition=f"{x}->{y}",
                    question=r["question"],reference=r["reference"],
                    before=r["answers"][left],after=r["answers"][right]))
    common = [r for r in records if None not in r["correct"].values()]
    shared = {k:matrix([(r["correct"]["full"],r["correct"][k]) for r in common]) for k in ARMS}
    return dict(order=["correct","wrong"],eligible=len(records),videos=len({r["video"] for r in records}),
                common_n=len(common),common_full_matrices=shared,matrices=tables,flips=flips,records=records)


def validate(cohort,raw):
    groups = data.candidates(raw)
    seen = set()
    remaining = data.TARGET
    for entry in cohort:
        vid = entry["video"]
        if vid in seen or remaining<=0 or entry["items"] != groups[vid][:remaining]:
            raise ValueError("Invalid video/question set")
        remaining -= len(entry["items"])
        seen.add(vid)
    if remaining:
        raise ValueError("Incomplete cohort")


def select(entry,controls):
    if set(controls)!={q["id"] for q in entry["items"]}:
        raise ValueError("Incomplete screen")
    return [q for q in entry["items"] if ev.eligible(controls[q["id"]])]


def audit(out):
    meta = json.loads((out/"run.json").read_bytes())
    validate(meta["cohort"],(out/"qa.json").read_bytes())
    screening, records = {}, []
    for entry in meta["cohort"]:
        vid = entry["video"]
        controls = checkpoint(out,"screen_"+vid)
        rows = select(entry,controls)
        for q,scores in controls.items():
            screening[q] = {k:ev.verdict(s) for k,s in scores.items()}
        if not rows:
            continue
        case = checkpoint(out,"case_"+vid)
        if set(case["scores"])!={r["id"] for r in rows}:
            raise ValueError("Ineligible or missing question")
        for row in rows:
            q = row["id"]
            scores = case["scores"][q]
            masks = ev.masks(case["plan"],q)
            if set(scores)!=set(masks):
                raise ValueError("Incomplete arms")
            regions = ev.regions(row,len(masks["full"])//256)
            retained = {}
            for name,idx in masks.items():
                if b.digest(idx.astype("<i8").tobytes())!=scores[name]["mask"]:
                    raise ValueError("Selection drift")
                retained[name] = [len(np.intersect1d(idx,r)) for r in regions]
            records.append(dict(row,video=vid,retained=retained,
                correct={k:ev.verdict(s) for k,s in scores.items()},
                answers={k:s["response"] for k,s in scores.items()}))
    summary = summarize(records)
    counts = {k:[sum(s[k]==v for s in screening.values()) for v in (1,0,None)] for k in ev.CONTROLS}
    summary.update(screened=len(screening),screened_videos=len(meta["cohort"]),screening=screening,
                   control_order=["correct","wrong","uncertain"],control_counts=counts,
                   status="exploratory" if records else "no_eligible_questions")
    return summary


def run(out):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText,AutoProcessor
    cache = Path(os.getenv("DATA_ROOT","/root/autodl-tmp/datasets"))/("c41_"+os.environ["C41_COMMIT"][:12])
    cohort = data.prepare(cache)
    raw = (cache/"qa.json").read_bytes()
    validate(cohort,raw)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(41)
    path = os.getenv("MODEL_PATH","/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(cohort=cohort,qa=data.QA,source=data.LOVR,gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),transformers=transformers.__version__,numpy=np.__version__,
                model=path,commit=os.environ["C41_COMMIT"],
                code={p.name:b.digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")})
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
        eligible = {}
        for entry in cohort:
            vid = entry["video"]
            print("Screen",vid,flush=True)
            scores = checkpoint(out,"screen_"+vid,lambda:ev.screen(entry["items"],runtime,encode(vid)))
            rows = select(entry,scores)
            if rows:
                eligible[vid] = rows
        print("Eligible questions",sum(map(len,eligible.values())),"videos",len(eligible),flush=True)
        for vid,rows in eligible.items():
            print("Compare",vid,flush=True)
            checkpoint(out,"case_"+vid,lambda:ev.compare(rows,runtime,encode(vid)))
    report = audit(out)
    b.save(out/"summary.json",report)
    print(report["status"],report["common_full_matrices"])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["--audit"]:
        if audit(out)!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("Summary drift")
        print("C41 verified")
    else:
        run(out)
