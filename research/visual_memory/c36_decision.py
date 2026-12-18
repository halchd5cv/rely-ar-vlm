"""Query-free LM selection. The actual QA prompts are scored after the mask is frozen."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from research.visual_memory import c34_abd as prior, c34_inputs as inputs, c36_design as design
from research.visual_memory.c35_stability import b, checksum


def visual_loss(sim, masks):
    """Squared distance of candidate and full grid means, computed via Gram matrices."""
    width = sim.shape[1]
    if sim.shape!=(256,width,width) or not np.isfinite(sim).all():
        raise ValueError("Invalid Gram matrix")
    losses = {}
    for key,idx in masks.items():
        if key=="full":
            continue
        weights = np.zeros((256,width))
        weights.flat[idx] = 1
        weights /= weights.sum(1,keepdims=True)
        weights -= 1/width
        losses[key] = float(np.einsum("ti,tij,tj->",weights,sim,weights)/256)
    return losses


def probe(prompt, runtime, feats, grid, seconds, masks):
    import torch
    model,proc,sub,_ = runtime
    tid = int(model.config.video_token_id)
    ids = b.base._build_prompt_ids_from_video_meta(
        processor=proc,tokenizer=proc.tokenizer,video_tid=tid,prompt_text=prompt,
        total_vis=len(feats),device=feats.device)
    raw = b.base._compute_video_rope_position_ids(
        sub["get_rope_index"],input_ids=ids,attention_mask=torch.ones_like(ids),
        video_grid_thw=grid,second_per_grid_ts=seconds,
        mm_token_type_ids=b.base._video_type_ids(ids,tid)).cpu().numpy()
    vis = (ids[0]==tid).cpu().numpy()
    coords = b.apply_teacher_positions(raw,vis,"T33")
    embedded = sub["embed_tokens"](ids).clone()
    embedded[0,ids[0]==tid] = feats.to(dtype=embedded.dtype)
    result = dict(prompt=prompt,prob={},positions={})
    for key,idx in masks.items():
        keep = ~vis
        keep[np.flatnonzero(vis)[idx]] = True
        packed = embedded[:,torch.as_tensor(keep,device=ids.device),:]
        pos = coords[:,:,keep].copy()
        hidden = sub["language_model"](
            inputs_embeds=packed,attention_mask=torch.ones(packed.shape[:2],device=ids.device,dtype=torch.long),
            position_ids=torch.as_tensor(pos,device=ids.device,dtype=torch.long),use_cache=False
        ).last_hidden_state
        logits = sub["lm_head"](hidden[:,-1:,:])[0,-1].float().cpu().numpy().astype(float)
        del hidden,packed
        if key=="full":
            support = np.argsort(-logits,kind="stable")[:design.TOP]
            result["ids"] = support.tolist()
        p = np.exp(logits-logits.max())
        p /= p.sum()
        result["prob"][key] = p[support].tolist()+[max(0.,1-float(p[support].sum()))]
        result["positions"][key] = b.digest(pos.tobytes())
    return result


def evaluate(video, items, runtime, out, seeds):
    import torch
    feats, grid, seconds = b.encode_video([{"frame_paths":items[0]["frame_paths"]}],
                                          *runtime[:3],vision_prompt="Describe this video.")
    n = len(feats)
    if int(grid[0,0])!=256 or n%256:
        raise ValueError("Unexpected grid")
    spec = inputs.TARGETS[video]
    idx = b.select(feats,grid,"stc_gaussian",3500)
    if b.digest(json.dumps(idx.tolist()).encode())!=spec["stc"]:
        raise ValueError(f"{video}: STC drift")
    masks = design.candidates(idx,n,seeds)
    x = torch.nn.functional.normalize(feats.float(),dim=-1).reshape(256,n//256,-1)
    sim = torch.bmm(x,x.transpose(1,2)).cpu().numpy().astype(np.float16)
    del x
    np.save(out/f"cos_{video}.npy",sim,allow_pickle=False)
    visual = visual_loss(sim,masks)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    probes = [probe(prompt,runtime,feats,grid,seconds,masks) for prompt in design.PROMPTS]
    selection = design.select(probes,visual,list(masks))
    torch.cuda.synchronize()
    overhead = dict(seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),
                    calls=len(probes)*len(masks))
    scores,answers = {},{}
    arms = {k:(a,a) for k,a in masks.items()}
    for item in items:
        q = item["question_id"]
        answers[q] = item["answer"]
        row = prior.c.score(item,*runtime,feats,grid,seconds,arms)
        for result in row.values():
            result.update(prior.paired(result,row["stc"],answers[q]))
        scores[q] = row
    return dict(video=video,split=spec["split"],scores=scores,answers=answers,
                masks={k:a.tolist() for k,a in masks.items()},visual=visual,
                probes=probes,selection=selection,probe_cost=overhead)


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
    seeds = design.SEEDS[:2] if args.smoke else design.SEEDS
    model_name = os.getenv("MODEL_PATH","/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(36)
    np.random.seed(36)
    meta = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                smoke=args.smoke,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                transformers=transformers.__version__,numpy=np.__version__,model=model_name,
                prompts=list(design.PROMPTS),seeds=list(seeds),inputs=b.digest(json.dumps(groups,sort_keys=True).encode()),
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
    print(result.get("tests",result))


if __name__ == "__main__":
    main()
