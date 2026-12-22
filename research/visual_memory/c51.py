"""C51: test frozen C49 ranking on videos outside both pilot partitions."""
import json
import os
import sys
from pathlib import Path

import numpy as np

from research.visual_memory import c49
from research.visual_memory.c49 import SPLIT, b, c45, c46, c48, checkpoint, data, ev, fingerprint


class Selector(c49.design.Selector):
    SEED = 51
    ARMS = ("tde65_single", "count_matched", "learned")

    def masks(self, plan, qid, **kwargs):
        masks, grids, trace = super().masks(plan, qid, **kwargs)
        # Both rankings must exchange exactly the learned k tokens in each time grid.
        width = len(plan["priority"]) // 256
        expected = np.zeros(256, dtype=int)
        expected[grids] = trace["learned_counts"]
        for arm in (self.PRIMARY, self.CONTROL):
            base, selected = masks["tde65_single"], masks[arm]
            for diff in (np.setdiff1d(selected, base), np.setdiff1d(base, selected)):
                if not np.array_equal(np.bincount(diff // width, minlength=256), expected):
                    raise ValueError("Grid budget mismatch "+qid)
        return {a:masks[a] for a in self.ARMS}, grids, trace


def cohort(raw):
    train, pilot = c49.pilot_split(raw)
    used = {e["video"] for e in train+pilot}
    groups = data.candidates(raw)
    held = []
    for vid, split in SPLIT.items():
        if vid in used:
            continue
        items = [q for q in groups[vid] if q["id"] in split["ids"]]
        if sorted(q["id"] for q in items) != sorted(split["ids"]):
            raise ValueError("Question drift "+vid)
        held.append(dict(video=vid, frames=split["frames"], items=items))
    if len({e["frames"] for e in train+pilot+held}) != len(SPLIT):
        raise ValueError("Video overlap")
    return train, held


def score(row, runtime, encoded, masks):
    scores, times, seen = {}, {}, {}
    for arm, idx in masks.items():
        key = fingerprint(idx)
        if key not in seen:
            tokens, times[arm] = c45.timed(lambda: ev.answer_tokens(row["question"], runtime, encoded, idx, 128))
            text = runtime[1].tokenizer.decode(tokens, skip_special_tokens=True).strip()
            seen[key] = dict(ev.grade(row, text, runtime), mask=key, length=len(tokens))
        scores[arm] = seen[key]
    return scores, times


def audit(out, selector_cls=Selector):
    meta = json.loads((out/"run.json").read_bytes())
    _, held = cohort((out/"qa.json").read_bytes())
    if held != meta["cohort"]:
        raise ValueError("Cohort drift")
    return c46.audit_cases(out, held, selector_cls(meta["models"]), None)


def run(src, out, selector_cls=Selector, fit=None, commit_var="C51_COMMIT"):
    import torch
    import transformers
    cache = Path(os.getenv("C49_PILOT_CACHE", str(Path(os.getenv("DATA_ROOT", "/root/autodl-tmp/datasets"))/"c41_d653521f5a6e")))
    raw = (src/"qa.json").read_bytes()
    train, held = cohort(raw)
    models = fit(src, train) if fit else c49.frozen(src, train).models
    for entry in held:
        vid = entry["video"]
        if data.source.data.frame_digest(data.paths(cache, vid)) != entry["frames"]:
            raise ValueError("Frame drift "+vid)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    path = os.getenv("MODEL_PATH", "/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(cohort=held, models=models, model=path, commit=os.environ[commit_var],
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                transformers=transformers.__version__, numpy=np.__version__, qa=b.digest(raw))
    out.mkdir(parents=True, exist_ok=True)
    config = out/"run.json"
    if config.exists() and json.loads(config.read_bytes()) != meta:
        raise ValueError("Resume config changed")
    b.save(config, meta)
    (out/"qa.json").write_bytes(raw)
    runtime, encode = c45.load_runtime(path, cache)
    selector = selector_cls(models)
    with torch.inference_mode():
        for i, entry in enumerate(held, 1):
            print(i, len(held), entry["video"], flush=True)
            checkpoint(out, "case_"+entry["video"], lambda: c46.compare(
                entry, runtime, encode, selector, None, c48.probe, score))
    summary, blind = audit(out, selector_cls)
    b.save(out/"summary.json", summary)
    b.save(out/"blind_review.json", blind)
    print("Automatic only", summary["accuracy"])


if __name__ == "__main__":
    if sys.argv[1] == "--review":
        out = Path(sys.argv[2])
        summary, blind = audit(out)
        result = c46.apply_review(summary, blind, Path(sys.argv[3]), Selector)
        b.save(out/"reviewed.json", result)
        print(result["accuracy"], result["baseline_to_learned"], result["development_pass"])
    else:
        run(Path(sys.argv[1]), Path(sys.argv[2]))
