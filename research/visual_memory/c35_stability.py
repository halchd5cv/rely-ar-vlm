"""C35 fixed-budget, answer-blind selection and paired stress evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from research.visual_memory import c34_abd as prior, c34_inputs as inputs, c35_design as design

b = prior.b


def fingerprint(pair):
    return [b.digest(np.asarray(a, dtype="<i8").tobytes()) for a in pair]


def checksum(out, video):
    h = hashlib.sha256()
    for path in (out/f"case_{video}.json",out/f"cos_{video}.npy"):
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def evaluate(video, items, runtime, out, seeds):
    import torch
    feats, grid, seconds = b.encode_video(items, *runtime[:3], vision_prompt="Describe this video.")
    n = len(feats)
    if int(grid[0,0])!=256 or n%256:
        raise ValueError("Unexpected grid")
    idx = b.select(feats, grid, "stc_gaussian", 3500)
    spec = inputs.TARGETS[video]
    if b.digest(json.dumps(idx.tolist()).encode()) != spec["stc"]:
        raise ValueError(f"{video}: STC mask differs from frozen reference")
    x = torch.nn.functional.normalize(feats.float(),dim=-1).reshape(256,n//256,-1)
    sim = torch.bmm(x,x.transpose(1,2)).cpu().numpy().astype(np.float16)
    del x
    np.save(out/f"cos_{video}.npy",sim,allow_pickle=False)
    arms = design.plans(sim,idx,seeds)
    scores, answers = {}, {}
    for item in items:
        q = item["question_id"]
        answers[q] = item["answer"]
        row = prior.c.score(item,*runtime,feats,grid,seconds,arms)
        for result in row.values():
            result.update(prior.paired(result,row["stc"],answers[q]))
        scores[q] = row
    return dict(video=video,split=spec["split"],scores=scores,answers=answers,
                stc=idx.tolist(),arms={k:fingerprint(pair) for k,pair in arms.items()})


def main():
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    root = Path(os.getenv("DATA_ROOT","/root/autodl-tmp/datasets"))
    groups,_ = inputs.prepare(root,args.smoke)
    seeds = design.SEEDS[:1] if args.smoke else design.SEEDS
    model_name = os.getenv("MODEL_PATH","/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(35)
    np.random.seed(35)
    meta = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                smoke=args.smoke,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                transformers=transformers.__version__,numpy=np.__version__,model=model_name,
                seeds=list(seeds),inputs=b.digest(json.dumps(groups,sort_keys=True).encode()),
                targets={v:inputs.TARGETS[v] for v in groups},positions="T33",backend="bf16-sdpa",
                code={p.name:b.digest(p.read_bytes()) for p in Path(__file__).parent.iterdir()
                      if p.suffix in (".py",".json",".csv") and p.is_file()})
    config = out/"run.json"
    if config.exists() and json.loads(config.read_bytes()) != meta:
        raise ValueError("Resume metadata changed. Use a fresh OUTPUT_ROOT")
    if not config.exists() and any(out.glob("case_*")):
        raise ValueError("Missing checkpoint metadata")
    b.save(config,meta)
    proc = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa").eval()
    runtime = (model,proc,b.base._resolve_qwen_vl_submodules(model),
               {x:int(proc.tokenizer.encode(x,add_special_tokens=False)[-1]) for x in b.LETTERS})
    cases = []
    with torch.inference_mode():
        for i,v in enumerate(sorted(groups),1):
            print(i,len(groups),v,flush=True)
            path = out/f"case_{v}.json"
            stamp = path.with_suffix(".sha256")
            if not stamp.exists():
                b.save(path,evaluate(v,groups[v],runtime,out,seeds))
                b.save(stamp,checksum(out,v))
            if json.loads(stamp.read_bytes()) != checksum(out,v):
                raise ValueError(f"Corrupt checkpoint {v}")
            cases.append(json.loads(path.read_bytes()))
    result = {"smoke":True} if args.smoke else design.summary(cases)
    b.save(out/"summary.json",result)
    print(result)


if __name__ == "__main__":
    main()
