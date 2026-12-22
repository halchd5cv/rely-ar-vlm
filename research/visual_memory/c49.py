"""Train on equal-budget interventions, freeze, then generate on unseen videos."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from research.visual_memory import c41_data as data, c45, c46, c48, c49_design as design
from research.visual_memory.c42 import SPLIT, b, checkpoint, ev, fingerprint

PARTS = [(data.LOVR, data.SIZE), (data.LOVR[:-2]+"ab", data.SIZE),
         (data.LOVR[:-2]+"ac", 31444963464)]
PILOT_VIDEOS = 8


def pilot_split(raw):
    groups = data.candidates(raw)
    videos = sorted(SPLIT, key=lambda vid: b.digest(("c49-pilot:"+vid).encode()))
    cohort = [
        dict(video=vid, frames=SPLIT[vid]["frames"],
             items=[row for row in groups[vid] if row["id"] in SPLIT[vid]["ids"]][:2])
        for vid in videos[:2*PILOT_VIDEOS]
    ]
    if (len(cohort) != 2*PILOT_VIDEOS or any(not e["items"] for e in cohort)
            or len({e["frames"] for e in cohort}) != len(cohort)):
        raise ValueError("Invalid C49 pilot split")
    return cohort[:PILOT_VIDEOS], cohort[PILOT_VIDEOS:]


def prepare_pilot():
    default = Path(os.getenv("DATA_ROOT", "/root/autodl-tmp/datasets"))/"c41_d653521f5a6e"
    cache = Path(os.getenv("C49_PILOT_CACHE", str(default)))
    raw = (cache/"qa.json").read_bytes()
    train, held = pilot_split(raw)
    for entry in train+held:
        vid = entry["video"]
        if data.source.data.frame_digest(data.paths(cache,vid)) != entry["frames"]:
            raise ValueError(f"Pilot frame digest mismatch: {cache/vid}")
    print("C49 pilot cache verified", sum(len(e["items"]) for e in train),
          "train questions,", sum(len(e["items"]) for e in held), "held questions", flush=True)
    return cache, train+held, raw, train, held


def split(cohort, raw):
    groups = data.candidates(raw)
    seen = set(SPLIT)
    hashes = {v["frames"] for v in SPLIT.values()}
    train, held = [], []
    total = 0
    for entry in cohort:
        vid = entry["video"]
        if vid in seen or entry["frames"] in hashes:
            raise ValueError("Video overlap")
        seen.add(vid)
        hashes.add(entry["frames"])
        rows = groups[vid][:data.TARGET-total % data.TARGET]
        if not rows or entry["items"] != rows:
            raise ValueError("QA mismatch")
        (train if total < data.TARGET else held).append(entry)
        total += len(rows)
    if total != 2*data.TARGET:
        raise ValueError("Incomplete split")
    return train, held


def likelihood(row, runtime, encoded, idx):
    """Mean teacher-forced log p(answer | compressed video, question), train only."""
    import torch
    _, proc, sub, _ = runtime
    emb, coords = ev.answer_inputs(row["question"], runtime, encoded, idx)
    ids = proc.tokenizer.encode(row["reference"], add_special_tokens=False)[:64]
    if not ids:
        raise ValueError("Empty target")
    target = torch.tensor([ids], device=emb.device)
    # The last prompt position predicts token 0. Continue T33 exactly as in ev.answer.
    if len(ids) > 1:
        emb = torch.cat([emb, sub["embed_tokens"](target[:, :-1])], dim=1)
        extra = coords[:, :, -1:] + torch.arange(1, len(ids), device=emb.device)
        coords = torch.cat([coords, extra], dim=2)
    hidden = sub["language_model"](inputs_embeds=emb, position_ids=coords, use_cache=False).last_hidden_state
    logits = sub["lm_head"](hidden[:, -len(ids):]).float()
    return -float(torch.nn.functional.cross_entropy(logits[0], target[0]))


def teacher_masks(row, runtime, encoded, masks):
    scores, timing = {}, {}
    for name, idx in masks.items():
        value, timing[name] = c45.timed(lambda: likelihood(row, runtime, encoded, idx))
        scores[name] = dict(mask=fingerprint(idx), logp=value)
    return scores, timing


def training_examples(out, train):
    examples = []
    for entry in train:
        case = checkpoint(out, "train_"+entry["video"])
        if set(case["scores"]) != {r["id"] for r in entry["items"]} or set(case["traces"]) != set(case["scores"]):
            raise ValueError("Training question mismatch")
        for row in entry["items"]:
            q = row["id"]
            plan = case["plan"]
            old, grids, history = design.previous.masks(plan, q, trace=case["traces"][q])
            groups = list(design.slots(plan, grids, history))
            masks, changes = design.trials(old["tde65_single"], groups, q)
            scores = case["scores"][q]
            if scores.keys() != masks.keys() or any(scores[k]["mask"] != fingerprint(v) for k,v in masks.items()):
                raise ValueError("Training mask mismatch")
            examples.append((changes, [scores[k]["logp"] for k in masks]))
    return examples


def refit(out, train):
    return design.fit(training_examples(out, train))


def frozen(out, train, create=False):
    fitted = refit(out, train)
    saved = checkpoint(out, "student", (lambda: fitted) if create else None)
    if saved.keys() != fitted.keys() or any(not np.allclose(saved[k], fitted[k], rtol=1e-7, atol=1e-8)
                                           for k in fitted):
        raise ValueError("Student drift")
    return design.Selector(saved)


def audit(out):
    meta = json.loads((out/"run.json").read_bytes())
    raw = (out/"qa.json").read_bytes()
    pilot = meta.get("mode") == "pilot"
    if pilot:
        train, held = pilot_split(raw)
        if meta["cohort"] != train+held:
            raise ValueError("Pilot cohort drift")
    else:
        train, held = split(meta["cohort"], raw)
    summary, blind = c46.audit_cases(out, held, frozen(out, train), None)
    if pilot:
        summary["mode"] = "pilot"
    return summary, blind


def prepare():
    from research.visual_memory.c49_stream import Reader
    cache = Path(os.getenv("DATA_ROOT", "/root/autodl-tmp/datasets"))/"c49_lovr"
    cohort = data.prepare(cache, exclude=SPLIT, blocks=2, parts=PARTS, reader=Reader)
    raw = (cache/"qa.json").read_bytes()
    train, held = split(cohort, raw)
    print("C49 DATA READY", len(train), len(held), "videos", flush=True)
    return cache, cohort, raw, train, held


def run(out, pilot=False):
    import torch
    import transformers
    gpu = torch.cuda.get_device_name()
    cache, cohort, raw, train, held = prepare_pilot() if pilot else prepare()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    path = os.getenv("MODEL_PATH", "/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(cohort=cohort, qa=data.QA, source=data.LOVR, gpu=gpu, torch=str(torch.__version__),
                transformers=transformers.__version__, numpy=np.__version__, model=path,
                commit=os.environ["C49_COMMIT"], train_videos=[e["video"] for e in train],
                code={p.name: b.digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")})
    if pilot:
        meta["mode"] = "pilot"
    out.mkdir(parents=True, exist_ok=True)
    config = out/"run.json"
    if (not config.exists() and any(out.iterdir())) or (config.exists() and json.loads(config.read_bytes()) != meta):
        raise ValueError("Resume config changed")
    b.save(config, meta)
    (out/"qa.json").write_bytes(raw)
    runtime, encode = c45.load_runtime(path, cache)
    with torch.inference_mode():
        for entry in train:
            print("train", entry["video"], flush=True)
            checkpoint(out, "train_"+entry["video"], lambda: c46.compare(
                entry, runtime, encode, design.Selector(), None, c48.probe, teacher_masks))
        selector = frozen(out, train, create=True)
        for entry in held:
            print("held", entry["video"], flush=True)
            checkpoint(out, "case_"+entry["video"], lambda: c46.compare(
                entry, runtime, encode, selector, None, c48.probe))
    summary, blind = audit(out)
    b.save(out/"summary.json", summary)
    b.save(out/"blind_review.json", blind)
    print(summary["accuracy"], flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[1:] == ["--prepare"]:
        prepare()
    elif sys.argv[2:] == ["--audit"]:
        for name, value in zip(("summary", "blind_review"), audit(out)):
            if value != json.loads((out/(name+".json")).read_bytes()):
                raise ValueError("Audit mismatch "+name)
        print("C49 verified")
    elif len(sys.argv) == 4 and sys.argv[2] == "--review":
        b.save(out/"reviewed.json", c46.apply_review(*audit(out), Path(sys.argv[3]), design))
    elif sys.argv[2:] in ([], ["--pilot"]):
        run(out, pilot=sys.argv[2:] == ["--pilot"])
    else:
        raise ValueError("Unknown arguments")
