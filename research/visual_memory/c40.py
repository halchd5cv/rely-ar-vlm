"""C40. Freeze the review and screen each question before computing compression scores."""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from research.visual_memory import c39_pilot as pilot

b, c, design, source = pilot.b, pilot.c, pilot.design, pilot.source
DATA = Path(__file__).with_name("c40_pairs.json")
CONTROLS = ("text", "only_a", "only_b", "both", "neither", "without_a", "without_b")


def cohort(review):
    rows = json.loads(DATA.read_bytes())
    version = b.digest(DATA.read_bytes())[:12]
    if not re.fullmatch(version + "-(?:XX|[ABCD]{2}){" + str(len(rows)) + "}", review):
        raise ValueError("Missing or outdated human review")
    choices = review.split("-")[1]
    items, rejected = {}, []
    for i, (v, a, z, scene, task, _, options, gold) in enumerate(rows):
        key = f"p{i+1:02d}"
        if choices[2*i:2*i+2] != gold:
            rejected.append(key)
            continue
        video = f"mlvu_plotQA_{v:02d}"
        for side, answer in zip(("left", "right"), gold):
            items.setdefault(video, []).append(dict(
                question_id=key+"_"+side, kind="binding", video_id=video, windows=[a,z],
                question=f"Track the person on the viewer's {side} {scene}. Later, {task}?",
                options=[f"{k}. {x}" for k,x in zip("ABCD",options.split("|"))], answer=answer))
    return items, rejected


def passes(scores):
    # A tie is not evidence that a shortcut failed.
    return scores["both"]["gap"] > 0 and all(
        scores[k]["gap"] < 0 for k in CONTROLS if k != "both")


def screen(items, paths, runtime):
    features, grid, seconds = b.encode_video([dict(frame_paths=paths)], *runtime[:3],
                                             vision_prompt="Describe this video.")
    n = len(features)
    if int(grid[0,0]) != 256 or n % 256:
        raise ValueError("Unexpected video grid")
    width = n // 256
    full = np.arange(n)
    results = {}
    for item in items:
        a, z = [np.arange(i*width, (j+1)*width) for i,j in item["windows"]]
        both = np.union1d(a,z)
        masks = dict(text=full[:0], only_a=a, only_b=z, both=both,
                     neither=np.setdiff1d(full,both), without_a=np.setdiff1d(full,a),
                     without_b=np.setdiff1d(full,z))
        results[item["question_id"]] = c.score(item,*runtime,features,grid,seconds,
                                                {k:(m,m) for k,m in masks.items()})
    return results


def selected(items, results):
    if set(results) != {q["question_id"] for q in items}:
        raise ValueError("Incomplete screen")
    keep = []
    for item in items:
        scores = results[item["question_id"]]
        if set(scores) != set(CONTROLS):
            raise ValueError("Missing controls")
        for row in scores.values():
            for k,v in c.metric(row["logits"], item["answer"]).items():
                if row[k] != v:
                    raise ValueError("Invalid control metric")
        if passes(scores):
            keep.append(item)
    return keep


def checkpoint(out, name, compute=None):
    path = out/(name+".json")
    stamp = path.with_suffix(".sha256")
    if compute and not stamp.exists():
        b.save(path, compute())
        b.save(stamp, b.digest(path.read_bytes()))
    data = path.read_bytes()
    if b.digest(data) != json.loads(stamp.read_bytes()):
        raise ValueError("Damaged checkpoint "+name)
    return json.loads(data)


def audit(out):
    meta = json.loads((out/"run.json").read_bytes())
    items, rejected = cohort(meta["review"])
    if items != meta["questions"]:
        raise ValueError("Review mismatch")
    cases, gaps, kept = [], {}, []
    for video, rows in items.items():
        controls = checkpoint(out, "screen_"+video)
        gaps.update({q:{k:r["gap"] for k,r in scores.items()} for q,scores in controls.items()})
        eligible = selected(rows,controls)
        if not eligible:
            continue
        case = checkpoint(out, "case_"+video)
        ids = [q["question_id"] for q in eligible]
        if case["video"] != video or set(case["questions"]) != set(ids):
            raise ValueError("Cohort mismatch")
        kept.extend(ids)
        priority = np.array(case["priority"])
        width = len(priority)//256
        def replay(values):
            return design.allocate(np.array(case["sim"]),np.array(values),np.array(case["core"]),width,priority)
        if replay(case["neutral"]) != case["blind"] or len(set(case["stc"])) != 3500:
            raise ValueError("Blind plan mismatch")
        for item in eligible:
            q = item["question_id"]
            r = case["questions"][q]
            if r["answer"] != item["answer"] or r["kind"] != "binding" or replay(r["salience"]) != r["aware"]:
                raise ValueError("Query plan mismatch")
            if any(r["scores"][k] != controls[q][k] for k in CONTROLS):
                raise ValueError("Control replay drift")
            for arm in design.ARMS:
                if arm == "stc":
                    idx = case["stc"]
                else:
                    mode, method = arm.split("_")
                    idx = (case["blind"] if mode=="blind" else r["aware"])[method]["idx"]
                t = np.array(idx)//width
                if r["retained"][arm] != [int(((t>=i)&(t<=j)).sum()) for i,j in item["windows"]]:
                    raise ValueError("Evidence count mismatch")
        cases.append(case)
    report = design.summarize(cases)
    report["matrices"] = report["matrices"]["binding"]
    report.update(human_rejected_groups=rejected, control_gaps=gaps, eligible_ids=kept,
                  complete_pairs=[q[:-5] for q in kept if q.endswith("_left") and q[:-5]+"_right" in kept],
                  status="pilot" if kept else "no_eligible_questions")
    return report


def run(out, review):
    items, _ = cohort(review)
    if not items:
        raise ValueError("No human-confirmed groups")
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor
    out.mkdir(parents=True,exist_ok=True)
    cache = Path(os.getenv("DATA_ROOT","/root/autodl-tmp/datasets"))/"c38_mlvu"
    cache.mkdir(exist_ok=True,parents=True)
    manifest = source.design.MLVU
    paths, hashes = {}, {}
    for video in items:
        t = manifest["videos"][video]
        file = source.reserve.fetch(f"sy1998/MLVU/resolve/{manifest['revision']}/{t['path']}",
                    cache/(t["sha"]+".mp4"),t["size"],t["sha"])
        paths[video] = source.frames(file,cache/t["sha"],t["sha"])
        hashes[video] = source.data.frame_digest(paths[video])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(40)
    model_name = os.getenv("MODEL_PATH","/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(questions=items,review=review,frames=hashes,gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),model=model_name,transformers=transformers.__version__,
                numpy=np.__version__,commit=os.environ["C40_COMMIT"],
                code={p.name:b.digest(p.read_bytes()) for p in DATA.parent.glob("*.py")})
    config = out/"run.json"
    if (not config.exists() and any(out.iterdir())) or (config.exists() and json.loads(config.read_bytes())!=meta):
        raise ValueError("Resume config changed")
    b.save(config,meta)
    proc = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa").eval()
    runtime = (model,proc,b.base._resolve_qwen_vl_submodules(model),
               {x:int(proc.tokenizer.encode(x,add_special_tokens=False)[-1]) for x in b.LETTERS})
    with torch.inference_mode():
        for video,rows in items.items():
            print("Screen",video,len(rows),flush=True)
            results = checkpoint(out,"screen_"+video,lambda:screen(rows,paths[video],runtime))
            print("Eligible",len(selected(rows,results)),flush=True)
        for video,rows in items.items():
            keep = selected(rows,checkpoint(out,"screen_"+video))
            if keep:
                print("Compare",video,len(keep),flush=True)
                checkpoint(out,"case_"+video,lambda:pilot.evaluate(keep,paths[video],runtime))
    summary = audit(out)
    b.save(out/"summary.json",summary)
    print(summary["status"],summary["matrices"])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2] == "--audit":
        if audit(out) != json.loads((out/"summary.json").read_bytes()):
            raise ValueError("Summary mismatch")
        print("C40 verified")
    else:
        run(out, sys.argv[2])
