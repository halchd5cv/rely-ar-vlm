"""C31 matched post-encoder compression benchmark. All arms share T33 coordinates."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from research.visual_memory.a1_oracle_headroom import uniform_indices
from research.visual_memory.c13_evidence_recovery import LETTERS, apply_teacher_positions, base, encode_video
from research.visual_memory.c15_budget_allocation import pool
from research.visual_memory.c31_data import REFERENCES, digest, frame_digest, prepare
from research.visual_memory.eval_stc import stc_prune_visual_tokens_np

# C17 equal_2 at 3500. Smaller caps use the same ~54% streaming anchor share.
ANCHORS = {1100:596,1900:1036,3500:1900}
METHODS = ("uniform","stc_gaussian","stream","stream_merge","coverage","coverage_merge")


def plan(split):
    caps = (3500,) if split=="reserve" else tuple(ANCHORS)
    return {"full":("full",None),**{f"{m}_{k}":(m,k) for k in caps for m in METHODS}}


def cover(n,anchor,cap):
    # Sample midpoints of equal bins among unselected tokens in each temporal eighth.
    q = (cap-len(anchor))//8
    available = np.ones(n,bool)
    available[anchor] = False
    pieces = [anchor]
    for slots in np.arange(n).reshape(8,-1):
        free = slots[available[slots]]
        if len(free)<q:
            raise ValueError("Insufficient free slots for equal-window allocation")
        pieces.append(free[((2*np.arange(q)+1)*len(free))//(2*q)])
    return np.sort(np.concatenate(pieces))


def select(feats,grid,method,cap):
    n = len(feats)
    if method=="full":
        return np.arange(n)
    if method=="uniform":
        return uniform_indices(n,cap)
    if method=="stc_gaussian":
        return stc_prune_visual_tokens_np(feats.float().cpu().numpy(),num_grids=int(grid[0,0]),
                                         token_cap=cap,prune_strategy="gaussian")
    hw = base._infer_post_merge_hw(n,grid)
    coverage = method.startswith("coverage")
    anchor = np.sort(base.select_streaming_zero_probe(
        feats,timestamps=base._build_timestamps_from_grid(n,grid),
        budget=ANCHORS[cap] if coverage else cap,decay=1.,
        spatial_block_size=2 if hw is not None else 0,spatial_grid_hw=hw,
        intra_frame_dedup_order="forward"))
    return cover(n,anchor,cap) if coverage else anchor


def check_indices(idx,n,cap):
    if (len(idx)!=(cap or n) or idx[0]<0 or idx[-1]>=n or np.any(np.diff(idx)<=0)
            or not np.issubdtype(idx.dtype,np.integer)):
        raise ValueError("Invalid sorted token subset")


def evaluate(vid,split,items,model,processor,sub,option_ids,warmup):
    import torch

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    start = now()
    torch.cuda.reset_peak_memory_stats()
    feats,grid,seconds = encode_video([{"frame_paths":items[0]["frame_paths"]}],model,processor,
                                      sub,vision_prompt="Describe this video.")
    encode_s = now()-start
    encoder_peak = torch.cuda.max_memory_allocated()
    n = len(feats)
    if int(grid[0,0])!=256 or n%256 or n<=3500:
        raise ValueError(f"Unexpected 512-frame layout: {vid} {grid} {n}")
    start = now()
    device = feats.device
    tid = int(model.config.video_token_id)
    prompts = {}
    for item in items:
        for perm in base.build_cyclic_option_permutations(item["options"], item["answer"]):
            ids = base._build_prompt_ids_from_video_meta(
                processor=processor, tokenizer=processor.tokenizer, video_tid=tid,
                prompt_text=base.build_mcqa_prompt(item["question"], perm["options"]),
                total_vis=n, device=device)
            raw = base._compute_video_rope_position_ids(
                sub["get_rope_index"], input_ids=ids, attention_mask=torch.ones_like(ids),
                video_grid_thw=grid, second_per_grid_ts=seconds,
                mm_token_type_ids=base._video_type_ids(ids, tid)).cpu().numpy()
            vis = (ids[0] == tid).cpu().numpy()
            pos = apply_teacher_positions(raw, vis, "T33")
            prompts[str(item["question_id"]), int(perm["shift"])] = ids, vis, pos, item["answer"]

    prompt_s = (now()-start)/len(prompts)
    rows = []

    def score(q, shift, arm, idx, features):
        ids, vis, pos, answer = prompts[q, shift]
        keep = ~vis
        keep[np.flatnonzero(vis)[idx]] = True
        packed = ids[:, torch.as_tensor(keep, device=ids.device)]
        packed_pos = pos[:, :, keep].copy()
        np.testing.assert_array_equal(packed_pos[:, :, ~vis[keep]], pos[:, :, ~vis])
        logits, lm_ms = base._run_lm_prefill_with_vis_embeds(
            submods=sub, input_ids=packed, video_tid=tid,
            vis_embeds=features,
            keep_mask=torch.ones_like(packed[0], dtype=torch.bool),
            position_ids=torch.as_tensor(packed_pos, device=ids.device), compact_pos=False,
            option_token_ids=option_ids)
        vals = np.array([logits[x] for x in LETTERS], dtype=float)
        gt = (LETTERS.index(answer) + shift) % 4
        margin = float(vals[gt] - np.delete(vals, gt).max())
        rows.append(dict(question_id=q, shift=shift, arm=arm, answer=answer,
                         pred=LETTERS[(int(vals.argmax())-shift) % 4], logits=vals.tolist(),
                         margin=margin, correct=int(vals.argmax() == gt), tokens=len(idx), lm_ms=lm_ms,
                         position_hash=hashlib.sha256(packed_pos.tobytes()).hexdigest()))

    arms = plan(split)
    order = list(arms)
    np.random.default_rng(int(digest(vid.encode())[:8],16)).shuffle(order)
    if warmup:
        score(*next(iter(prompts)),"warmup",np.arange(n),feats)
        rows.clear()
    profiles = {}
    indices = {}
    for arm in order:
        method,cap = arms[arm]
        torch.cuda.reset_peak_memory_stats()
        start = now()
        idx = select(feats,grid,method,cap)
        check_indices(idx,n,cap)
        if method.endswith("_merge"):
            bank = pool(feats,idx,256)
        elif cap:
            bank = feats.index_select(0,torch.as_tensor(idx,device=feats.device))
        else:
            bank = feats
        write_s = now()-start
        times = []
        for q,s in prompts:
            start = now()
            score(q,s,arm,idx,bank)
            times.append(now()-start)
        profiles[arm] = dict(write_s=write_s,query_s=float(np.mean(times)),
                             peak_bytes=torch.cuda.max_memory_allocated())
        indices[arm] = idx.tolist()
        del bank
    return dict(video=vid,split=split,grid=grid.tolist(),n=n,encode_s=encode_s,
                encoder_peak=encoder_peak,prompt_s=prompt_s,profiles=profiles,indices=indices,rows=rows)


def validate(case,vid,split,items):
    arms = plan(split)
    n = case["n"]
    if (case["video"]!=vid or case["split"]!=split or n!=np.prod(case["grid"])//4
            or case["grid"][0][0]!=256 or n<=3500 or set(case["profiles"])!=set(arms)):
        raise ValueError("Case mismatch")
    for a,(method,cap) in arms.items():
        idx = np.asarray(case["indices"][a])
        check_indices(idx,n,cap)
        if method.endswith("_merge") and case["indices"][a]!=case["indices"][a.replace("_merge","")]:
            raise ValueError("Ablation changed indices")
        if not all(0 < x < float("inf") for x in case["profiles"][a].values()):
            raise ValueError("Invalid timing or memory")
    answers = {str(i["question_id"]):i["answer"] for i in items}
    expected = {(a,q,s) for a in arms for q in answers for s in range(4)}
    hashes = {}
    for r in case["rows"]:
        a,q,s = r["arm"],r["question_id"],r["shift"]
        expected.remove((a,q,s))
        x = np.array(r["logits"])
        gt = (LETTERS.index(answers[q])+s)%4
        if (x.shape!=(4,) or not np.isfinite(x).all() or r["answer"]!=answers[q]
                or r["pred"]!=LETTERS[(int(x.argmax())-s)%4] or r["correct"]!=int(x.argmax()==gt)
                or r["margin"]!=x[gt]-np.delete(x,gt).max() or r["tokens"]!=(arms[a][1] or n)):
            raise ValueError("Invalid score")
        key = (a.replace("_merge",""),q,s)
        if hashes.setdefault(key,r["position_hash"])!=r["position_hash"]:
            raise ValueError("Ablation changed coordinates")
    if expected or len(answers)!=3:
        raise ValueError("Missing questions or shifts")


def save(path,obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2),encoding="utf8")
    tmp.replace(path)


def main():
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from research.visual_memory import c31_report

    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir",type=Path,required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reserve-only",action="store_true")
    modes.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    data = Path(os.getenv("DATA_ROOT","/root/autodl-tmp/datasets"))
    manifest = Path(os.getenv("MANIFEST_512F",data/"videomme_unseen_long32_512f.jsonl"))
    model_name = os.getenv("MODEL_PATH","/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    out = args.out_dir
    out.mkdir(parents=True,exist_ok=True)
    if args.reserve_only:
        from research.visual_memory import c32_reserve
        groups,report = c32_reserve.prepare(data,manifest,out)
        if len(groups)!=32 or set(groups).intersection(REFERENCES):
            raise ValueError("C32 requires exactly 32 reserve videos")
    else:
        groups,report = prepare(data,manifest,args.smoke)
    print("Reserve:",report["status"],len(report["reserve"]),flush=True)
    targets = sorted(set(groups)-set(report["reserve"]))+report["reserve"]
    meta = dict(commit=base._git_head_short(base.REPO_ROOT),gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),transformers=transformers.__version__,model=model_name,
                precision="bf16",attention="sdpa",positions="T33",frames=512,shifts=list(range(4)),
                frame_hashes={v:frame_digest(groups[v][0]["frame_paths"]) for v in targets},
                input_digest=digest(json.dumps(groups,sort_keys=True).encode()),targets=targets,
                code={p.name:digest(p.read_bytes()) for p in Path(__file__).parent.glob("c31_*.py")},
                reserve=report,anchors={str(k):v for k,v in ANCHORS.items()},methods=list(METHODS),
                primary="reserve video-paired accuracy pp: coverage_merge_3500 minus stream_merge_3500",
                timing="shared encoding incl JPEG load, mean prompt, independent bank write, mean packed query; no KV cache")
    if args.reserve_only:
        for p in Path(__file__).parent.glob("c32_*.*"):
            meta["code"][p.name] = digest(p.read_bytes())
    config = out/"run.json"
    if config.exists() and json.loads(config.read_bytes())!=meta:
        raise ValueError("Inputs, selection or software changed. Use a separate RUN_NAME.")
    if not config.exists() and any(out.glob("case_*.json")):
        raise ValueError("Missing frozen configuration")
    save(config,meta)
    torch.use_deterministic_algorithms(True,warn_only=False)
    torch.manual_seed(42)
    np.random.seed(42)
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,torch_dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa").eval()
    sub = base._resolve_qwen_vl_submodules(model)
    options = {k:int(processor.tokenizer.encode(k,add_special_tokens=False)[-1]) for k in LETTERS}
    cases = []
    warmup = True
    with torch.inference_mode():
        for v in targets:
            split = ("replay8" if REFERENCES[v][0] else "dev24") if v in REFERENCES else "reserve"
            path = out/f"case_{v}.json"
            items = sorted(groups[v],key=lambda i:i["question_id"])
            if path.exists():
                case = json.loads(path.read_bytes())
                validate(case,v,split,items)
            else:
                print("Evaluating",split,v,flush=True)
                case = evaluate(v,split,items,model,processor,sub,options,warmup)
                warmup = False
                validate(case,v,split,items)
                save(path,case)
            cases.append(case)
            print(f"[{len(cases)}/{len(targets)}] {v} {len(case['rows'])} scores",flush=True)
    save(out/"summary.json",c31_report.summarize(cases,out,report["status"]))


if __name__=="__main__":
    main()
