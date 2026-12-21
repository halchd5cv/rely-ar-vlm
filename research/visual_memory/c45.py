"""C45 evaluation, multi-prior blind-review inheritance (C43+C44) & strict audit."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from research.visual_memory import c41, c44, c45_design as design
from research.visual_memory.c42 import SPLIT, b, checkpoint, data, ev, fingerprint, validate

timed = c44.timed


def score_masks(row, runtime, encoded, masks):
    scores, cache, generation = {}, {}, {}
    for arm, idx in masks.items():
        h = fingerprint(idx)
        if h not in cache:
            response, generation[arm] = timed(lambda: ev.answer(row["question"], runtime, encoded, idx))
            scores[arm] = dict(ev.grade(row, response, runtime), mask=h)
            cache[h] = arm
        else:
            scores[arm] = scores[cache[h]]
            generation[arm] = dict(reused=cache[h])
    return scores, generation


def compare(entry, runtime, encode):
    vid = entry["video"]
    encoded, encoding = timed(lambda: encode(vid))
    plan, shared = timed(lambda: ev.plans(encoded, runtime, []))
    stc = np.asarray(plan["stc"])
    results, profiles = {}, {}
    for row in entry["items"]:
        q = row["id"]
        relevance, prefill = timed(lambda: ev.pilot.relevance(row["question"], runtime, *encoded, stc))
        plan["salience"][q] = relevance.tolist()
        (masks, _), selection = timed(lambda: design.masks(plan, q))
        scores, generation = score_masks(row, runtime, encoded, masks)
        profiles[q] = dict(query=prefill, selection_all=selection, generation=generation)
        results[q] = scores
        print(q, flush=True)
    return dict(plan=plan, scores=results, timing=dict(encoding=encoding, shared=shared, items=profiles))


def _single_base(arm: str) -> str:
    if arm.startswith("tde50_"):
        return "tde50_single"
    if arm.startswith("tde65_"):
        return "tde65_single"
    return "query_single"


def _evidence(keys, windows):
    stats = {}
    for k, v in keys.items():
        base = set(keys[_single_base(k)])
        stats[k] = dict(
            k=len(set(v) - base),
            both=all(any(i <= t <= j for t in v) for i, j in windows),
        )
    return stats


def _group(rows):
    common = [r for r in rows if None not in r["correct"].values()]
    accuracy = {}
    for arm in design.ARMS:
        labels = [r["correct"][arm] for r in rows]
        n = len(rows) - labels.count(None)
        accuracy[arm] = dict(
            correct=labels.count(1),
            resolved=n,
            accuracy=labels.count(1) / n if n else None,
            common=sum(r["correct"][arm] for r in common) / len(common) if common else None,
        )
    return dict(n=len(rows), common_n=len(common), accuracy=accuracy)


def _pairwise(rows, target: str, baselines, idx, draws, denom):
    comparisons = {}
    for arm in baselines:
        if arm == target:
            continue
        pairs = [(r["correct"][arm], r["correct"][target]) for r in rows]
        table = c41.matrix(pairs)
        for flip, label in [((0, 1), "wins"), ((1, 0), "losses")]:
            table[label] = [r["id"] for r, p in zip(rows, pairs) if p == flip]
        table["net_resolved"] = len(table["wins"]) - len(table["losses"])
        for bound, u in (("lower", 0), ("upper", 1)):
            delta = [
                0
                if r["review_ids"][arm] == r["review_ids"][target]
                else (y if y is not None else u) - (x if x is not None else 1 - u)
                for r, (x, y) in zip(rows, pairs)
            ]
            totals = np.bincount(idx, weights=delta)
            samples = totals[draws].sum(axis=1) / denom
            table[bound] = dict(
                delta=sum(delta) / len(rows),
                ci95=np.percentile(samples, [2.5, 97.5]).tolist(),
            )
        comparisons[arm] = table
    return comparisons


def summarize(rows, manual: bool = False):
    primary = "tde50_ours"
    groups = dict(
        all=_group(rows),
        dual=_group([r for r in rows if r["split"] != "other"]),
        strict=_group([r for r in rows if r["split"] == "strict"]),
    )
    evidence_stats = {}
    for arm in rows[0]["evidence"]:
        base_key = _single_base(arm)
        flags = [(r["evidence"][base_key]["both"], r["evidence"][arm]["both"]) for r in rows]
        evidence_stats[arm] = dict(
            both=sum(y for _, y in flags),
            gained=flags.count((False, True)),
            lost=flags.count((True, False)),
            mean_k=sum(r["evidence"][arm]["k"] for r in rows) / len(rows),
        )
    videos, idx = np.unique([r["video"] for r in rows], return_inverse=True)
    draws = np.random.default_rng(45).integers(len(videos), size=(10000, len(videos)))
    denom = np.bincount(idx)[draws].sum(axis=1)
    comparisons = _pairwise(rows, primary, design.ARMS, idx, draws, denom)
    secondary = _pairwise(
        rows,
        "tde65_ours",
        ("full", "stc", "query_single", "c43_ours", "tde65_single", "tde65_matched"),
        idx,
        draws,
        denom,
    )

    # Gate primary (tde50_ours) against all baselines, excluding alternate alpha (tde65_ours).
    passed = evidence_stats[primary]["lost"] < 6 and all(
        v["lower"]["delta"] > 0 and v["lower"]["ci95"][0] > 0
        for k, v in comparisons.items()
        if k not in ("full", "tde65_ours")
    )
    return dict(
        primary_arm=primary,
        groups=groups,
        evidence=evidence_stats,
        baseline_to_ours=comparisons,
        secondary_comparisons=secondary,
        order=["correct", "wrong"],
        development_pass=passed if manual else None,
        records=rows,
    )


def inherit_review(blind: dict, prior_review_paths) -> tuple[dict, int]:
    """Copy human verdicts from one or more prior blind_review_done.json files."""
    if isinstance(prior_review_paths, (str, Path)):
        prior_review_paths = [Path(prior_review_paths)]
    priors = [json.loads(Path(p).read_bytes()) for p in prior_review_paths]
    merged = {}
    reused = 0
    for k, v in blind.items():
        votes = {
            p[k]["verdict"] for p in priors
            if k in p and p[k].get("verdict") in (0, 1)
            and all(p[k][field] == v[field] for field in ("question", "reference", "response"))
        }
        # Conflicts require a fresh review, independent of file order.
        vd = votes.pop() if len(votes) == 1 else None
        merged[k] = dict(v, verdict=vd)
        if vd in (0, 1):
            reused += 1
    return merged, reused


def audit(out: Path):
    meta = json.loads((out / "run.json").read_bytes())
    if meta["split"] != SPLIT:
        raise ValueError("Split changed")
    validate(meta["cohort"], (out / "qa.json").read_bytes())
    records, review = [], {}
    for entry in meta["cohort"]:
        vid = entry["video"]
        case = checkpoint(out, "case_" + vid)
        if set(case["scores"]) != set(SPLIT[vid]["ids"]):
            raise ValueError("Question mismatch")
        for row in entry["items"]:
            q = row["id"]
            scores = case["scores"][q]
            masks, keys = design.masks(case["plan"], q)
            if set(scores) != set(design.ARMS):
                raise ValueError("Arm mismatch")
            review_ids, seen = {}, {}
            for arm, idx in masks.items():
                s = scores[arm]
                if fingerprint(idx) != s["mask"] or seen.setdefault(s["mask"], s) != s:
                    raise ValueError("Selection or duplicate output drift")
                key = b.digest((q + "\n" + s["response"]).encode())[:20]
                review_ids[arm] = key
                review[key] = dict(
                    question=row["question"],
                    reference=row["reference"],
                    response=s["response"],
                    verdict=None,
                )
            records.append(
                dict(
                    id=q,
                    video=vid,
                    split=SPLIT[vid]["ids"][q],
                    review_ids=review_ids,
                    evidence=_evidence(keys, row["windows"]),
                    keys=keys,
                    correct={k: ev.verdict(s) for k, s in scores.items()},
                )
            )
    return summarize(records), dict(sorted(review.items()))


def reviewed(out: Path, path: Path):
    auto, blind = audit(out)
    labels = json.loads(path.read_bytes())
    if set(labels) != set(blind):
        raise ValueError("Review set mismatch")
    for k, v in labels.items():
        if dict(v, verdict=None) != blind[k] or v["verdict"] not in (0, 1, None):
            raise ValueError("Invalid review")
    for r in auto["records"]:
        r["correct"] = {arm: labels[k]["verdict"] for arm, k in r["review_ids"].items()}
    return summarize(auto["records"], manual=True)


def load_runtime(path, cache):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    ).eval()
    runtime = (
        model,
        proc,
        b.base._resolve_qwen_vl_submodules(model),
        {x: int(proc.tokenizer.encode(x, add_special_tokens=False)[-1]) for x in "AB"},
    )

    def encode(vid):
        encoded = b.encode_video(
            [dict(frame_paths=data.paths(cache, vid))],
            *runtime[:3],
            vision_prompt="Describe this video.",
        )
        if int(encoded[1][0, 0]) != 256 or len(encoded[0]) % 256 or len(encoded[0]) < 50 * 256:
            raise ValueError("Invalid visual grid")
        return encoded

    return runtime, encode


def run(out: Path, compare_fn=compare, audit_fn=audit, commit_var="C45_COMMIT"):
    import torch
    import transformers

    cache = Path(os.getenv("DATA_ROOT", "/root/autodl-tmp/datasets")) / "c41_d653521f5a6e"
    cohort = data.prepare(cache)
    raw = (cache / "qa.json").read_bytes()
    validate(cohort, raw)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(42)
    path = os.getenv("MODEL_PATH", "/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(
        cohort=cohort,
        qa=data.QA,
        source=data.LOVR,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        numpy=np.__version__,
        model=path,
        commit=os.environ[commit_var],
        split=SPLIT,
        code={p.name: b.digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")},
    )
    out.mkdir(parents=True, exist_ok=True)
    config = out / "run.json"
    if (not config.exists() and any(out.iterdir())) or (config.exists() and json.loads(config.read_bytes()) != meta):
        raise ValueError("Resume config changed")
    b.save(config, meta)
    (out / "qa.json").write_bytes(raw)
    runtime, encode = load_runtime(path, cache)
    with torch.inference_mode():
        warm = encode(cohort[0]["video"])
        ev.answer(cohort[0]["items"][0]["question"], runtime, warm, np.arange(3500))
        del warm
        for i, entry in enumerate(cohort, 1):
            vid = entry["video"]
            print(i, len(cohort), vid, flush=True)
            checkpoint(out, "case_" + vid, lambda: compare_fn(entry, runtime, encode))
    summary, review = audit_fn(out)
    b.save(out / "summary.json", summary)
    b.save(out / "blind_review.json", review)
    return summary


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["--audit"]:
        for name, value in zip(("summary", "blind_review"), audit(out)):
            if value != json.loads((out / (name + ".json")).read_bytes()):
                raise ValueError("Audit mismatch " + name)
        print("C45 verified")
    elif len(sys.argv) == 4 and sys.argv[2] == "--review":
        b.save(out / "reviewed.json", reviewed(out, Path(sys.argv[3])))
    elif len(sys.argv) >= 4 and sys.argv[2] == "--prefill":
        _, blind = audit(out)
        merged, reused = inherit_review(blind, [Path(p) for p in sys.argv[3:]])
        dst = out / "blind_review_prefilled.json"
        b.save(dst, merged)
        print(f"Prefilled {reused}/{len(merged)} items -> {dst}")
    elif len(sys.argv) == 2:
        summary = run(out)
        print(summary["groups"]["all"], summary["evidence"], flush=True)
    else:
        raise ValueError("Unknown arguments")
