"""C50 paired decoding diagnostic on frozen C49 pilot selections."""
import json
import os
import sys
from pathlib import Path

from research.visual_memory import c49
from research.visual_memory.c49 import b, checkpoint, ev, fingerprint

ARMS = ("tde65_single", "learned", "count_matched")


def selections(src, entry, selector):
    case = checkpoint(src, "case_"+entry["video"])
    for row in entry["items"]:
        q = row["id"]
        masks, _, _ = selector.masks(case["plan"], q, trace=case["traces"][q])
        for arm in ARMS:
            idx = masks[arm]
            old = case["scores"][q][arm]
            if len(idx) != 3500 or fingerprint(idx) != old["mask"]:
                raise ValueError(f"Mask drift {q} {arm}")
            yield row, arm, idx, old


def record(row, arm, old, tokens, tokenizer, blind):
    keys = {}
    for limit in (64, 128):
        text = tokenizer.decode(tokens[:limit], skip_special_tokens=True).strip()
        if limit == 64 and text != old["response"]:
            raise ValueError(f"C49 response drift {row['id']} {arm}")
        key = b.digest((row["id"]+"\n"+text).encode())[:20]
        keys[str(limit)] = key
        blind[key] = dict(question=row["question"], reference=row["reference"],
                          response=text, verdict=None)
    return dict(id=row["id"], arm=arm, mask=old["mask"], length=len(tokens),
                extended=len(tokens)>64, hit128=len(tokens)==128, review_ids=keys)


def run(src, out):
    import torch
    meta = json.loads((src/"run.json").read_bytes())
    cache, cohort, raw, train, held = c49.prepare_pilot()
    if meta["cohort"] != cohort or (src/"qa.json").read_bytes() != raw:
        raise ValueError("C49 pilot split changed")
    selector = c49.frozen(src, train)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    path = os.getenv("MODEL_PATH", meta["model"])
    runtime, encode = c49.c45.load_runtime(path, cache)
    blind, records = {}, []
    with torch.inference_mode():
        for entry in held:
            vid = entry["video"]
            print("Replaying", vid, flush=True)
            encoded = encode(vid)
            for row, arm, idx, old in selections(src, entry, selector):
                tokens = ev.answer_tokens(row["question"], runtime, encoded, idx, 128)
                item = record(row, arm, old, tokens, runtime[1].tokenizer, blind)
                # Reference is used only after selection and decoding. Higher mean log p is better.
                item.update(video=vid, logp=c49.likelihood(row, runtime, encoded, idx))
                records.append(item)
            del encoded
    out.mkdir(parents=True, exist_ok=True)
    b.save(out/"blind_review.json", dict(sorted(blind.items())))
    b.save(out/"run.json", dict(source=meta["commit"], commit=os.environ["C50_COMMIT"],
                                model=path, gpu=torch.cuda.get_device_name(), records=records))
    for arm in ARMS:
        rows = [r for r in records if r["arm"] == arm]
        print(arm, "extended", sum(r["extended"] for r in rows), "hit128",
              sum(r["hit128"] for r in rows), "mean logp", sum(r["logp"] for r in rows)/len(rows))


def review(out, path):
    labels = json.loads(path.read_bytes())
    if ({k:dict(v, verdict=None) for k,v in labels.items()} != json.loads((out/"blind_review.json").read_bytes())
            or any(v["verdict"] not in (0, 1) for v in labels.values())):
        raise ValueError("Incomplete or mismatched review")
    rows = json.loads((out/"run.json").read_bytes())["records"]
    scores = {f"{a}_{n}": {r["id"]: labels[r["review_ids"][n]]["verdict"]
                           for r in rows if r["arm"] == a} for a in ARMS for n in ("64","128")}
    pairs = {}
    for a in ARMS:
        comparisons = [("learned_"+n, a+"_"+n) for n in ("64","128")] if a != "learned" else []
        for left, right in comparisons + [(a+"_128", a+"_64")]:
            delta = {q:v-scores[right][q] for q,v in scores[left].items()}
            pairs[left+" vs "+right] = dict(wins=[q for q,d in delta.items() if d>0],
                                            losses=[q for q,d in delta.items() if d<0])
    result = dict(n=len(scores["learned_128"]), correct={k:sum(v.values()) for k,v in scores.items()},
                  pairs=pairs)
    b.save(out/"reviewed.json", result)
    print(result)


if __name__ == "__main__":
    if sys.argv[1] == "--review":
        review(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        run(Path(sys.argv[1]), Path(sys.argv[2]))
