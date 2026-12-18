"""Frozen A/B/D diagnostic. Run via scripts/run_c34_autodl.sh."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from research.visual_memory import c33_binding as c, c34_design as d, c34_inputs as inputs

b = c.b
SEEDS = (34, 134, 234)


def plans(features, grid, v, seeds):
    n = len(features)
    if int(grid[0, 0]) != 256 or n % 256 or n < 8000:
        raise ValueError(f"Invalid geometry for {v}: {grid}")
    masks = {}
    arms = {"full": np.arange(n)}
    for cap in d.CAPS:
        idx = b.select(features, grid, "stc_gaussian", cap)
        b.check_indices(idx, n, cap)
        masks[cap] = arms[f"stc{cap}"] = idx
    idx = masks[3500]
    if b.digest(json.dumps(idx.tolist()).encode()) != inputs.TARGETS[v]["stc"]:
        raise ValueError(f"{v}: STC mask drift from archived run")
    run_b = inputs.TARGETS[v]["split"] == "dev24" or v == "rSnQR7vGqMY"
    repetition = {}
    if run_b:
        similarity = d.recurrence(features, idx)
    for seed in seeds:
        arms.update(d.random_curve(masks, n, seed))
        if run_b:
            arms.update(d.swaps(idx, similarity, seed))
    if run_b:
        for key, arr in arms.items():
            if key.split("_")[0] in d.MODES:
                removed = np.setdiff1d(idx, arr)
                inserted = np.setdiff1d(arr, idx)
                repetition[key] = dict(removed=float(similarity[removed].mean()),
                                       inserted=float(similarity[inserted].mean()))
    for key, arr in arms.items():
        if key.startswith("randomD"):
            cap = int(key.split("_")[1])
            np.testing.assert_array_equal(arr // (n//256), masks[cap] // (n//256))
    for keys in [[f"stc{k}" for k in d.CAPS]] + [
            [f"randomD_{k}_{s}" for k in d.CAPS] for s in seeds]:
        for small, large in zip(keys, keys[1:]):
            if not np.isin(arms[small], arms[large]).all():
                raise ValueError("Non-nested budget curve")
    return arms, repetition


def paired(row, ref, answer):
    def margins(x):
        aligned = np.stack([np.roll(a, -i) for i,a in enumerate(x["logits"])])
        gt = b.LETTERS.index(answer)
        return aligned[:,gt] - np.delete(aligned, gt, axis=1).max(1)
    gap, original = margins(row), margins(ref)
    return dict(margins=gap.tolist(), ties=int((gap==0).sum()),
                fixed=int(((gap>0)&(original<=0)).sum()),
                broken=int(((gap<=0)&(original>0)).sum()),
                aggregate_strict=int(row["gap"]>0))


def evidence(item, runtime, arms, source, out):
    q = item["question_id"]
    probes = c.questions(item)
    c.contact_sheet(item, out)
    rows = {p["question_id"]: {} for p in probes}
    empty = np.array([], dtype=np.int64)
    hashes = {}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        versions = inputs.edits(item, Path(tmp), source)
        for name, paths in dict(original=item["frame_paths"], **versions).items():
            hashes[name] = b.frame_digest(paths)
            features, grid, seconds = b.encode_video([dict(frame_paths=paths)], *runtime[:3],
                                                     vision_prompt="Describe this video.")
            if grid.tolist() != [[256, 2*c.HEIGHT[q], 20]]:
                raise ValueError("Changed A geometry")
            pairs = {name+"_"+k: (arms[k], arms[k]) for k in ("full","stc3500")}
            if name == "original":
                pairs["text"] = (empty, empty)
            for p in probes:
                row = rows[p["question_id"]]
                row.update(c.score(p, *runtime, features, grid, seconds, pairs))
                if name == "original":
                    prompt = dict(p, question=inputs.FACTS[q]+"\n"+p["question"])
                    row.update(c.score(prompt, *runtime, features, grid, seconds, {"facts": (empty,empty)}))
            del features
    return dict(scores=rows, hashes=hashes, facts=inputs.FACTS[q],
                probes=[{k:p[k] for k in ("question_id","question","options","answer")} for p in probes])


def evaluate(v, items, runtime, seeds, source, out, smoke):
    features, grid, seconds = b.encode_video(items, *runtime[:3], vision_prompt="Describe this video.")
    arms, repetition = plans(features, grid, v, seeds)
    if smoke:
        arms = {k:a for k,a in arms.items() if k in ("full","stc3500","complement_10_34","randomD_8000_34")}
    rows, answers = {}, {}
    for item in items:
        q = item["question_id"]
        if smoke and q not in inputs.FACTS:
            continue
        answers[q] = item["answer"]
        results = c.score(item, *runtime, features, grid, seconds, {k:(a,a) for k,a in arms.items()})
        for r in results.values():
            r.update(paired(r, results["full"], answers[q]))
        rows[q] = results
    del features
    result = dict(video=v, split=inputs.TARGETS[v]["split"], answers=answers, scores=rows,
                  recurrence={k:value for k,value in repetition.items() if k in arms},
                  indices={k:a.tolist() for k,a in arms.items()})
    for item in items:
        q = item["question_id"]
        if q in inputs.FACTS:
            result["A"] = evidence(item, runtime, arms, source, out)
            for key in ("full","stc3500"):
                if result["A"]["scores"][q]["original_"+key]["logits"] != rows[q][key]["logits"]:
                    raise ValueError("Baseline replay mismatch")
    return result


def main():
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    root = Path(os.getenv("DATA_ROOT","/root/autodl-tmp/datasets"))
    groups, sources = inputs.prepare(root, args.smoke)
    seeds = SEEDS[:1] if args.smoke else SEEDS
    model_name = os.getenv("MODEL_PATH","/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(34)
    np.random.seed(34)
    code = {p.name:b.digest(p.read_bytes()) for p in Path(__file__).parent.iterdir()
            if p.suffix in (".py",".json",".csv") and p.is_file()}
    meta = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                code=code, smoke=args.smoke, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                transformers=transformers.__version__, numpy=np.__version__, model=model_name,
                seeds=list(seeds), inputs=b.digest(json.dumps(groups,sort_keys=True).encode()),
                targets={v:inputs.TARGETS[v] for v in groups}, positions="T33", backend="bf16-sdpa",
                sources={v:str(sources.get(v)) for v in c.VIDEOS.values()})
    config = out/"run.json"
    if config.exists() and json.loads(config.read_bytes()) != meta:
        raise ValueError("Resume metadata changed. Use a fresh OUTPUT_ROOT")
    b.save(config, meta)
    proc = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map={"":0}, attn_implementation="sdpa").eval()
    runtime = (model, proc, b.base._resolve_qwen_vl_submodules(model),
               {x:int(proc.tokenizer.encode(x,add_special_tokens=False)[-1]) for x in b.LETTERS})
    cases = []
    with torch.inference_mode():
        for i,v in enumerate(sorted(groups,key=lambda k:k not in c.VIDEOS.values()),1):
            print(i,len(groups),v,flush=True)
            path = out/f"case_{v}.json"
            stamp = path.with_suffix(".sha256")
            if not stamp.exists():
                case = evaluate(v,groups[v],runtime,seeds,sources.get(v),out,args.smoke)
                b.save(path,case)
                b.save(stamp,b.digest(path.read_bytes()))
            if json.loads(stamp.read_bytes()) != b.digest(path.read_bytes()):
                raise ValueError(f"Corrupt checkpoint {v}")
            case = json.loads(path.read_bytes())
            cases.append(dict(split=case["split"], scores=case["scores"]))
    summary = {"smoke":True} if args.smoke else d.summarize(cases)
    b.save(out/"summary.json",summary)
    print(summary)


if __name__ == "__main__":
    main()
