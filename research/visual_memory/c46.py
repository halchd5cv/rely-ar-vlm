"""C46 spatial matching, video-paired review and C45 reproducibility checks."""
import json
import sys
from pathlib import Path

import numpy as np
from research.visual_memory import c45, c46_design as design
from research.visual_memory.c42 import SPLIT, b, checkpoint, ev, fingerprint, validate

REFERENCES = json.loads(Path(__file__).with_name("c46_reference.json").read_bytes())


def check_reference(vid, scores, design=design, references=REFERENCES):
    for field, expected in references[vid].items():
        values = [[scores[q][arm][field] for arm in design.BASE] for q in sorted(scores)]
        if b.digest(json.dumps(values).encode()) != expected:
            raise ValueError(f"C{design.SEED-1} drift in {field} for {vid}. Check GPU, model and runtime.")


def compare(entry, runtime, encode, design=design, references=REFERENCES, probe=None, score_fn=c45.score_masks):
    import torch
    vid = entry["video"]
    encoded, encoding = c45.timed(lambda: encode(vid))
    plan, shared = c45.timed(lambda: ev.plans(encoded, runtime, []))
    features, transfer = c45.timed(lambda: torch.nn.functional.normalize(
        encoded[0].float(), dim=-1).cpu().numpy().reshape(256, -1, encoded[0].shape[-1]))
    results, profiles, traces = {}, {}, {}
    for row in entry["items"]:
        q = row["id"]
        relevance, prefill = c45.timed(lambda: ev.pilot.relevance(
            row["question"], runtime, *encoded, np.asarray(plan["stc"])))
        plan["salience"][q] = relevance.tolist()
        options = {}
        probe_profile = {}
        if probe is not None:
            options["probe"] = lambda idx: probe(row["question"], runtime, encoded, idx, probe_profile)
        (masks, _, traces[q]), selection = c45.timed(lambda: design.masks(plan, q, features=features, **options))
        results[q], generation = score_fn(row, runtime, encoded, masks)
        profiles[q] = dict(query=prefill, selection_all=selection, generation=generation)
        if probe_profile:
            profiles[q]["within_selection"] = probe_profile
        print(q, flush=True)
    if references is not None:
        check_reference(vid, results, design, references)
        print(f"C{design.SEED-1} references verified", vid, flush=True)
    return dict(plan=plan, scores=results, traces=traces,
                timing=dict(encoding=encoding, shared=shared, transfer=transfer, items=profiles))


def summarize(rows, manual=False, design=design):
    common = [r for r in rows if None not in r["correct"].values()]
    accuracy = {}
    for arm in design.ARMS:
        labels = [r["correct"][arm] for r in rows]
        n = len(rows) - labels.count(None)
        accuracy[arm] = dict(correct=labels.count(1), resolved=n,
                             accuracy=labels.count(1)/n if n else None,
                             common=sum(r["correct"][arm] for r in common)/len(common) if common else None)
    videos, idx = np.unique([r["video"] for r in rows], return_inverse=True)
    draws = np.random.default_rng(design.SEED).integers(len(videos), size=(10000, len(videos)))
    denom = np.bincount(idx)[draws].sum(axis=1)
    tables = c45._pairwise(rows, design.PRIMARY, design.ARMS, idx, draws, denom)
    passed = all(t["lower"]["ci95"][0] > 0 and t["lower"]["delta"] > 0
                 for arm, t in tables.items() if arm != "full")
    return dict(primary=design.PRIMARY, n=len(rows), common_n=len(common), accuracy=accuracy,
                order=["correct", "wrong"], **{"baseline_to_"+design.PRIMARY: tables},
                development_pass=passed if manual else None, records=rows)


def audit(out, design=design, references=REFERENCES):
    meta = json.loads((out/"run.json").read_bytes())
    if meta["split"] != SPLIT:
        raise ValueError("Split changed")
    validate(meta["cohort"], (out/"qa.json").read_bytes())
    return audit_cases(out, meta["cohort"], design, references)


def audit_cases(out, cohort, design, references):
    records, review = [], {}
    for entry in cohort:
        vid = entry["video"]
        case = checkpoint(out, "case_"+vid)
        if set(case["scores"]) != {row["id"] for row in entry["items"]} or set(case["traces"]) != set(case["scores"]):
            raise ValueError("Question mismatch")
        if references is not None:
            check_reference(vid, case["scores"], design, references)
        plan = case["plan"]
        width = len(plan["priority"])//256
        for row in entry["items"]:
            q = row["id"]
            scores = case["scores"][q]
            masks, grids, trace = design.masks(plan, q, trace=case["traces"][q])
            if set(scores) != set(design.ARMS):
                raise ValueError("Arm mismatch")
            review_ids, seen = {}, {}
            for arm, idx in masks.items():
                s = scores[arm]
                if fingerprint(idx) != s["mask"] or seen.setdefault(s["mask"], s) != s:
                    raise ValueError("Selection or duplicate output drift")
                key = b.digest((q+"\n"+s["response"]).encode())[:20]
                review_ids[arm] = key
                review[key] = dict(question=row["question"], reference=row["reference"],
                                   response=s["response"], verdict=None)
            regions = ev.regions(row, width)
            records.append(dict(id=q, video=vid, review_ids=review_ids,
                both_enhanced=all(any(i <= t <= j for t in grids) for i,j in row["windows"]),
                core_counts=[len(np.intersect1d(plan["core"], r)) for r in regions],
                replaced=len(np.setdiff1d(masks[design.PRIMARY], masks["tde65_single"])),
                control_difference=len(np.setdiff1d(masks[design.PRIMARY], masks[design.CONTROL])),
                correct={k: ev.verdict(s) for k,s in scores.items()}))
            if "counts" in trace:
                records[-1]["grid_swaps"] = trace.get("learned_counts", trace.get("query_counts", trace["counts"]))
    return summarize(records, design=design), dict(sorted(review.items()))


def reviewed(out, path, design=design, references=REFERENCES):
    auto, blind = audit(out, design, references)
    return apply_review(auto, blind, path, design)


def apply_review(auto, blind, path, design):
    labels = json.loads(path.read_bytes())
    if set(labels) != set(blind):
        raise ValueError("Review set mismatch")
    for k,v in labels.items():
        if dict(v, verdict=None) != blind[k] or v["verdict"] not in (0, 1, None):
            raise ValueError("Invalid review")
    for row in auto["records"]:
        row["correct"] = {arm: labels[k]["verdict"] for arm,k in row["review_ids"].items()}
    return summarize(auto["records"], manual=True, design=design)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["--audit"]:
        for name, value in zip(("summary", "blind_review"), audit(out)):
            if value != json.loads((out/(name+".json")).read_bytes()):
                raise ValueError("Audit mismatch "+name)
        print("C46 verified")
    elif len(sys.argv) == 4 and sys.argv[2] == "--review":
        b.save(out/"reviewed.json", reviewed(out, Path(sys.argv[3])))
    elif len(sys.argv) == 2:
        import torch
        import transformers
        env = (torch.cuda.get_device_name(), str(torch.__version__), transformers.__version__)
        if env != ("NVIDIA RTX 6000D", "2.12.1+cu130", "5.24.1"):
            raise RuntimeError(f"C45 environment mismatch: {env}")
        summary = c45.run(out, compare, audit, "C46_COMMIT")
        print(summary["accuracy"], flush=True)
    else:
        raise ValueError("Unknown arguments")
