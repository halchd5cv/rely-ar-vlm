"""Dual-clip pilot. One memory per video unless the arm explicitly reads the question."""
from pathlib import Path
import argparse
import json
import os

import numpy as np
from research.visual_memory import c33_binding as c, c38_inputs as source, c39_links as design

b = c.b
DATA = Path(__file__).with_name("c39_questions.json")


def token_relevance(text,runtime,feats,grid,seconds,idx):
    """Cosine similarity to the final prompt state, in packed visual order."""
    import torch
    model,proc,sub,_ = runtime
    tid = int(model.config.video_token_id)
    ids = b.base._build_prompt_ids_from_video_meta(processor=proc,tokenizer=proc.tokenizer,
            video_tid=tid,prompt_text=text,total_vis=len(feats),device=feats.device)
    raw = b.base._compute_video_rope_position_ids(sub["get_rope_index"],input_ids=ids,
            attention_mask=torch.ones_like(ids),video_grid_thw=grid,second_per_grid_ts=seconds,
            mm_token_type_ids=b.base._video_type_ids(ids,tid)).cpu().numpy()
    vis = (ids[0]==tid).cpu().numpy()
    keep = ~vis
    keep[np.flatnonzero(vis)[idx]] = True
    coords = b.apply_teacher_positions(raw,vis,"T33")[:,:,keep].copy()
    packed = ids[:,torch.as_tensor(keep,device=ids.device)]
    emb = sub["embed_tokens"](packed).clone()
    emb[0,packed[0]==tid] = feats.index_select(0,torch.as_tensor(idx,device=ids.device)).to(emb.dtype)
    hidden = sub["language_model"](inputs_embeds=emb,attention_mask=torch.ones_like(packed),
            position_ids=torch.as_tensor(coords,device=ids.device,dtype=torch.long),
            use_cache=False).last_hidden_state[0].float()
    score = torch.nn.functional.cosine_similarity(hidden[packed[0]==tid],hidden[-1:],dim=-1)
    return score.cpu().numpy()


def relevance(text,runtime,feats,grid,seconds,idx):
    """Use a frozen STC pass to score grids by similarity to final prompt state."""
    score = token_relevance(text,runtime,feats,grid,seconds,idx)
    groups = idx//(len(feats)//256)
    return np.bincount(groups,weights=score)/np.bincount(groups)


def evaluate(items,paths,runtime):
    import torch
    features,grid,seconds = b.encode_video([dict(frame_paths=paths)],*runtime[:3],
                                           vision_prompt="Describe this video.")
    n = len(features)
    width = n//256
    if int(grid[0,0])!=256 or n%256 or width<50:
        raise ValueError("Unexpected frame geometry")
    full = np.arange(n)
    stc = b.select(features,grid,"stc_gaussian",3500)
    core = b.select(features,grid,"stc_gaussian",2220)
    x = torch.nn.functional.normalize(features.float(),dim=-1).reshape(256,width,-1)
    mean = torch.nn.functional.normalize(x.mean(1),dim=1)
    sim = (mean@mean.T).cpu().numpy().astype(float)
    priority = (x*mean[:,None,:]).sum(-1).cpu().numpy().ravel()
    del x,mean
    def plan(prompt):
        salience = relevance(prompt,runtime,features,grid,seconds,stc)
        return design.allocate(sim,salience,core,width,priority),salience.tolist()
    blind,neutral = plan("Identify the people and events in this video.")
    output = dict(video=items[0]["video_id"],questions={},blind=blind,neutral=neutral,
                  core=core.tolist(),stc=stc.tolist(),sim=sim.tolist(),priority=priority.tolist())
    for item in items:
        aware,salience = plan(item["question"])
        masks = {"full":full,"stc":stc,"text":np.array([],dtype=np.int64)}
        for tag,group in (("blind",blind),("query",aware)):
            for method,p in group.items():
                masks[f"{tag}_{method}"] = np.array(p["idx"])
        a,b1 = [np.arange(start*width,(stop+1)*width) for start,stop in item["windows"]]
        masks.update(only_a=a,only_b=b1,both=np.union1d(a,b1),neither=np.setdiff1d(full,np.r_[a,b1]))
        for label,region in (("without_a",a),("without_b",b1)):
            masks[label] = np.setdiff1d(full,region)
        scores = c.score(item,*runtime,features,grid,seconds,{k:(m,m) for k,m in masks.items()})
        retained = {k:[len(np.intersect1d(masks[k],region)) for region in (a,b1)] for k in design.ARMS}
        output["questions"][item["question_id"]] = dict(scores=scores,answer=item["answer"],
                retained=retained,aware=aware,salience=salience,kind=item["kind"])
    return output


def audit(out):
    meta = json.loads((out/"run.json").read_bytes())
    if meta["questions"]!=json.loads(DATA.read_bytes()):
        raise ValueError("Question version mismatch")
    cases = []
    for video,items in meta["questions"].items():
        path = out/f"case_{video}.json"
        if b.digest(path.read_bytes())!=json.loads(path.with_suffix(".sha256").read_bytes()):
            raise ValueError("Checkpoint mismatch")
        case = json.loads(path.read_bytes())
        if case["video"]!=video or sorted(case["questions"])!=sorted(i["question_id"] for i in items):
            raise ValueError("Wrong cohort")
        priority = np.array(case["priority"])
        width = len(priority)//256
        def replay(values):
            return design.allocate(np.array(case["sim"]),np.array(values),np.array(case["core"]),width,priority)
        if replay(case["neutral"])!=case["blind"]:
            raise ValueError("Blind selection drift")
        for item in items:
            record = case["questions"][item["question_id"]]
            if (replay(record["salience"])!=record["aware"] or record["answer"]!=item["answer"]
                    or record["kind"]!=item["kind"]):
                raise ValueError("Question selection or answer mismatch")
        cases.append(case)
    return design.summarize(cases)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    out = args.out
    if args.audit:
        if audit(out)!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("Summary drift")
        print("C39 verified")
        return
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText,AutoProcessor
    out.mkdir(parents=True,exist_ok=True)
    items = json.loads(DATA.read_bytes())
    root = Path(os.getenv("DATA_ROOT","/root/autodl-tmp/datasets"))
    cache = root/"c38_mlvu"
    cache.mkdir(exist_ok=True,parents=True)
    manifest = source.design.MLVU
    paths,hashes = {},{}
    for video,rows in items.items():
        t = manifest["videos"][video]
        file = source.reserve.fetch(f"sy1998/MLVU/resolve/{manifest['revision']}/{t['path']}",
                    cache/(t["sha"]+".mp4"),t["size"],t["sha"])
        paths[video] = source.frames(file,cache/t["sha"],t["sha"])
        hashes[video] = source.data.frame_digest(paths[video])
        for row in rows:
            (a,z),(u,v) = row["windows"]
            if not 0<=a<=z<u<=v<256 or row["video_id"]!=video:
                raise ValueError("Invalid evidence windows")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(39)
    model_name = os.getenv("MODEL_PATH","/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(questions=items,frames=hashes,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                model=model_name,transformers=transformers.__version__,numpy=np.__version__,
                protocol="c39-links-v1",
                code={p.name:b.digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")})
    config = out/"run.json"
    if (not config.exists() and any(out.glob("case_*"))) or (config.exists() and json.loads(config.read_bytes())!=meta):
        raise ValueError("Resume config changed")
    b.save(config,meta)
    proc = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa").eval()
    runtime = (model,proc,b.base._resolve_qwen_vl_submodules(model),
               {x:int(proc.tokenizer.encode(x,add_special_tokens=False)[-1]) for x in b.LETTERS})
    with torch.inference_mode():
        for video,rows in items.items():
            print(video,len(rows),flush=True)
            path = out/f"case_{video}.json"
            stamp = path.with_suffix(".sha256")
            if not stamp.exists():
                b.save(path,evaluate(rows,paths[video],runtime))
                b.save(stamp,b.digest(path.read_bytes()))
    summary = audit(out)
    b.save(out/"summary.json",summary)
    print(summary["matrices"])


if __name__=="__main__":
    main()
