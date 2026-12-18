"""C37. Train on C31 development videos, freeze before C32 transfer."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from research.visual_memory import c34_inputs as inputs, c36_decision as lm, c37_design as design
from research.visual_memory.c34_inputs import data, reserve
from research.visual_memory.c36_decision import b, checksum, design as teacher


def prepare(root, targets):
    manifest = Path(os.getenv("MANIFEST_512F", root / "videomme_unseen_long32_512f.jsonl"))
    if data.digest(manifest.read_bytes()) != data.DEV32_MANIFEST_SHA256:
        raise ValueError("Expected C31 manifest")
    dev = data.load_dev32(manifest)
    cache = root / "c32_sources"
    cache.mkdir(exist_ok=True)
    paths = [cache / "metadata.parquet", root / "Video-MME" / reserve.META,
             root / reserve.META, Path("/root/video-storage/Video-MME") / reserve.META]
    if os.getenv("PARQUET_PATH"):
        paths.insert(0, Path(os.environ["PARQUET_PATH"]))
    meta = next((p for p in paths if reserve.matches(p, 405167, reserve.META_SHA)), None)
    if meta is None:
        meta = reserve.fetch("lmms-lab/Video-MME/resolve/main/" + reserve.META,
                             paths[0], 405167, reserve.META_SHA)
    rows = {r["question_id"]: r for r in data.prep._load_metadata_rows(meta, "")}
    with Path(reserve.__file__).with_name("c32_sources.csv").open() as f:
        sources = {r["video_id"]: r for r in csv.DictReader(f)}
    files = data.candidates(root, targets)
    groups = {}
    for v, spec in targets.items():
        if spec["split"] == "dev24":
            items = dev[v]
        else:
            folder = root / "c32_frames" / v
            frames = [str(folder / "f512_s280" / f"frame_{i:03d}.jpg") for i in range(512)]
            missing = not all(Path(p).is_file() for p in frames)
            if missing:
                src = sources[v]
                size, sha = int(src["bytes"]), src["sha256"]
                if v not in files or not reserve.matches(files[v], size, sha):
                    files[v] = reserve.fetch(f"yanlaiy/VideoMME/resolve/{reserve.REVISION}/{v}.mp4",
                                             cache / (v + ".mp4"), size, sha)
                inputs.extract(files[v], folder, 280)
            items = [data.prep.normalize_videomme_row(rows[q], frames) for q in spec["questions"]]
        if (sorted(i["question_id"] for i in items) != spec["questions"]
                or any(i["video_id"] != v for i in items)
                or data.frame_digest(items[0]["frame_paths"]) != spec["frames"]):
            raise ValueError(f"Frozen C31/C32 input changed: {v}")
        groups[v] = items
    return groups


def evaluate(video,items,runtime,out,student):
    import torch
    feats,grid,seconds = b.encode_video([{"frame_paths":items[0]["frame_paths"]}],
                                        *runtime[:3],vision_prompt="Describe this video.")
    n = len(feats)
    if int(grid[0,0])!=256 or n%256:
        raise ValueError("Unexpected geometry")
    spec = design.TRAIN[video] if student is None else design.TEST[video]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    idx = b.select(feats,grid,"stc_gaussian",3500)
    if b.digest(json.dumps(idx.tolist()).encode())!=spec["stc"]:
        raise ValueError(f"{video}: STC drift")
    torch.cuda.synchronize()
    anchor_s = time.perf_counter()-start
    x = torch.nn.functional.normalize(feats.float(),dim=-1).reshape(256,n//256,-1)
    sim = torch.bmm(x,x.transpose(1,2)).cpu().numpy().astype(np.float16)
    del x
    masks = design.candidates(idx,sim)
    torch.cuda.synchronize()
    pool_s = time.perf_counter()-start
    features = design.describe(sim,masks)
    # Freeze the student before any generic LM probes or benchmark questions.
    choice = design.choose(features,student) if student is not None else None
    torch.cuda.synchronize()
    costs = dict(stc_s=anchor_s,pool_including_stc_s=pool_s,visual_total_s=time.perf_counter()-start,
                 visual_peak=torch.cuda.max_memory_allocated())
    np.save(out/f"cos_{video}.npy",sim,allow_pickle=False)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    probes = [lm.probe(prompt,runtime,feats,grid,seconds,masks) for prompt in teacher.PROMPTS]
    distances = teacher.distances(probes,list(masks))
    torch.cuda.synchronize()
    costs.update(probe_s=time.perf_counter()-start,probe_peak=torch.cuda.max_memory_allocated(),
                 calls=len(probes)*len(masks))
    scores,answers = {},{}
    if student is not None:
        arms = {k:(a,a) for k,a in masks.items()}
        for item in items:
            q = item["question_id"]
            answers[q] = item["answer"]
            row = lm.prior.c.score(item,*runtime,feats,grid,seconds,arms)
            for result in row.values():
                result.update(lm.prior.paired(result,row["stc"],answers[q]))
            scores[q] = row
    return dict(video=video,split=spec["split"],scores=scores,answers=answers,
                masks={k:a.tolist() for k,a in masks.items()},features=features,choice=choice,
                probes=probes,teacher=distances,costs=costs)


def checkpoint(video,items,runtime,out,student):
    path = out/f"case_{video}.json"
    stamp = path.with_suffix(".sha256")
    if not stamp.exists():
        b.save(path,evaluate(video,items,runtime,out,student))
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
    groups = prepare(root,targets)
    model_name = os.getenv("MODEL_PATH","/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(37)
    np.random.seed(37)
    meta = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                smoke=args.smoke,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                transformers=transformers.__version__,numpy=np.__version__,model=model_name,
                prompts=list(teacher.PROMPTS),inputs=b.digest(json.dumps(groups,sort_keys=True).encode()),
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
    train, cases = {},{}
    with torch.inference_mode():
        for v in sorted(set(groups)&set(design.TRAIN)):
            print("Teacher",len(train)+1,v,flush=True)
            case = checkpoint(v,groups[v],runtime,out,None)
            train[v] = (case["features"],case["teacher"])
        student = design.fit(train)
        path = out/"student.json"
        if path.exists() and json.loads(path.read_bytes())!=student:
            raise ValueError("Frozen selector changed")
        b.save(path,student)
        for v in sorted(set(groups)&set(design.TEST)):
            print("Transfer",len(cases)+1,v,flush=True)
            cases[v] = checkpoint(v,groups[v],runtime,out,student)
    result = {"smoke":True} if args.smoke else design.summary(cases)
    b.save(out/"summary.json",result)
    print(result.get("tests",result))


if __name__=="__main__":
    main()
