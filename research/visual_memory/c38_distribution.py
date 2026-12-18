"""C38 fixed-budget cross-dataset paired evaluation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from research.visual_memory import c38_inputs as inputs, c38_design as design
from research.visual_memory.c37_distill import b, checksum, lm


def evaluate(video,items,runtime,out,spec):
    import torch
    feats,grid,seconds = b.encode_video([{"frame_paths":items[0]["frame_paths"]}],
                                        *runtime[:3],vision_prompt="Describe this video.")
    n = len(feats)
    if int(grid[0,0])!=256 or n%256:
        raise ValueError("Unexpected geometry")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    idx = b.select(feats,grid,"stc_gaussian",3500)
    if "stc" in spec and b.digest(json.dumps(idx.tolist()).encode())!=spec["stc"]:
        raise ValueError(f"{video}: STC drift")
    torch.cuda.synchronize()
    anchor_s = time.perf_counter()-start
    x = torch.nn.functional.normalize(feats.float(),dim=-1).reshape(256,n//256,-1)
    sim = torch.bmm(x,x.transpose(1,2)).cpu().numpy().astype(np.float16)
    del x
    main,stats = design.exchange(sim,idx)
    torch.cuda.synchronize()
    costs = dict(stc_s=anchor_s,adaptive_including_stc_s=time.perf_counter()-start,
                 peak_bytes=torch.cuda.max_memory_allocated())
    np.save(out/f"cos_{video}.npy",sim,allow_pickle=False)
    masks,diagnostics = design.controls(idx,sim,main,stats)
    # Identical masks share a single forward, including the C37 winner.
    first = {}
    aliases = {k:first.setdefault(a.tobytes(),k) for k,a in masks.items()}
    arms = {k:(a,a) for k,a in masks.items() if aliases[k]==k}
    scores,answers = {},{}
    for item in items:
        q = item["question_id"]
        answers[q] = item["answer"]
        row = lm.prior.c.score(item,*runtime,feats,grid,seconds,arms)
        for result in row.values():
            result.update(lm.prior.paired(result,row["stc"],answers[q]))
        scores[q] = {k:row[source] for k,source in aliases.items()}
    return dict(video=video,task=spec.get("task","video_mme"),scores=scores,answers=answers,
                masks={k:a.tolist() for k,a in masks.items()},diagnostics=diagnostics,costs=costs,
                aliases=aliases)


def checkpoint(video,items,runtime,out,spec):
    path = out/f"case_{video}.json"
    stamp = path.with_suffix(".sha256")
    if not stamp.exists():
        b.save(path,evaluate(video,items,runtime,out,spec))
        b.save(stamp,checksum(out,video))
    if json.loads(stamp.read_bytes())!=checksum(out,video):
        raise ValueError(f"Corrupt checkpoint {video}")
    return json.loads(path.read_bytes())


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
    targets = design.cohort(args.smoke)
    groups,hashes = inputs.prepare(root,targets)
    model_name = os.getenv("MODEL_PATH","/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(38)
    np.random.seed(38)
    meta = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                smoke=args.smoke,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                transformers=transformers.__version__,numpy=np.__version__,model=model_name,
                frame_hashes=hashes,revision=design.MLVU["revision"],inputs=b.digest(json.dumps(groups,sort_keys=True).encode()),
                targets=targets,positions="T33",backend="bf16-sdpa",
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
    cases = {}
    with torch.inference_mode():
        for i,v in enumerate(sorted(groups),1):
            print(i,len(groups),v,flush=True)
            cases[v] = checkpoint(v,groups[v],runtime,out,targets[v])
    result = {"smoke":True} if args.smoke else design.summary(cases)
    b.save(out/"summary.json",result)
    print(result.get("tests",result))


if __name__=="__main__":
    main()
