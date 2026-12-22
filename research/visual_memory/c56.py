"""C56 evaluation, Step-3 flip matrices, Step-5 pre-screen coverage & C45 parity checks."""
import json
import sys
from pathlib import Path

import numpy as np

from research.visual_memory import c39_links, c44_design, c45, c46, c56_design as design
from research.visual_memory.c42 import SPLIT, b, checkpoint, ev, fingerprint, validate

REFERENCES = c46.REFERENCES
GATE_BASELINES = ("stc", "query_single", "tde65_single", "tde65_ours", "fg_single", "c56_matched")
FLIP_ARMS = ("stc", "query_single", "tde65_single", "fg_single", "tde65_ours", "c56_ours", "c56_fgmed_ours")


def compare(entry, runtime, encode):
    import torch

    vid = entry["video"]
    encoded, encoding = c45.timed(lambda: encode(vid))
    plan, shared = c45.timed(lambda: ev.plans(encoded, runtime, []))
    features, transfer = c45.timed(
        lambda: torch.nn.functional.normalize(encoded[0].float(), dim=-1)
        .cpu()
        .numpy()
        .reshape(256, -1, encoded[0].shape[-1])
    )
    (fg_priority, fg_sim), fg_timing = c45.timed(lambda: design.foreground_plan(features))
    plan["fg_priority"] = fg_priority
    plan["fg_sim"] = fg_sim
    del features

    stc = np.asarray(plan["stc"])
    results, profiles = {}, {}
    for row in entry["items"]:
        q = row["id"]
        relevance, prefill = c45.timed(lambda: ev.pilot.relevance(row["question"], runtime, *encoded, stc))
        plan["salience"][q] = relevance.tolist()
        (masks, _), selection = c45.timed(lambda: design.masks(plan, q))
        scores, generation = c45.score_masks(row, runtime, encoded, masks)
        profiles[q] = dict(query=prefill, selection_all=selection, generation=generation)
        results[q] = scores
        print(q, flush=True)

    c46.check_reference(vid, results, design, REFERENCES)
    print("C45 references verified", vid, flush=True)
    return dict(
        plan=plan,
        scores=results,
        timing=dict(encoding=encoding, shared=shared, transfer=transfer, foreground_plan=fg_timing, items=profiles),
    )


def _single_ref(arm: str) -> str:
    if arm.startswith("tde65_"):
        return "tde65_single"
    if arm in ("c56_bg_ours", "c56_ours", "c56_matched"):
        return "fg_single"
    if arm == "c56_fgmed_ours":
        return "fgmed_single"
    return "query_single"


def _both_in(grids, windows) -> bool:
    return all(any(i <= t <= j for t in grids) for i, j in windows)


def _evidence(keys, windows, fgmed_single):
    all_keys = dict(keys, fgmed_single=fgmed_single)
    stats = {}
    for k, v in keys.items():
        base_key = _single_ref(k)
        base = set(all_keys[base_key])
        stats[k] = dict(
            k=len(set(v) - base),
            both=_both_in(v, windows),
        )
    stats["fgmed_single"] = dict(k=0, both=_both_in(fgmed_single, windows))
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


def _flip_matrices(rows):
    matrices = {}
    for arm in FLIP_ARMS:
        counts = {"1->1": 0, "1->0": 0, "0->1": 0, "0->0": 0, "unresolved": 0}
        loss_both = {"both_true": 0, "both_false": 0}
        for r in rows:
            f = r["correct"]["full"]
            a = r["correct"][arm]
            if f not in (0, 1) or a not in (0, 1):
                counts["unresolved"] += 1
                continue
            key = f"{f}->{a}"
            counts[key] += 1
            if key == "1->0" and arm in r["evidence"]:
                loss_both["both_true" if r["evidence"][arm]["both"] else "both_false"] += 1
        entry = dict(counts)
        if arm in rows[0]["evidence"]:
            entry["loss_evidence"] = loss_both
        matrices[arm] = entry
    return matrices


def summarize(rows, manual: bool = False):
    groups = dict(
        all=_group(rows),
        dual=_group([r for r in rows if r["split"] != "other"]),
        strict=_group([r for r in rows if r["split"] == "strict"]),
    )
    evidence_stats = {}
    for arm in rows[0]["evidence"]:
        if arm == "fgmed_single":
            continue
        base_key = _single_ref(arm)
        flags = [(r["evidence"][base_key]["both"], r["evidence"][arm]["both"]) for r in rows]
        evidence_stats[arm] = dict(
            both=sum(y for _, y in flags),
            gained=flags.count((False, True)),
            lost=flags.count((True, False)),
            mean_k=sum(r["evidence"][arm]["k"] for r in rows) / len(rows),
        )

    step5_prescreen = dict(
        total=len(rows),
        bg_medoids_64=sum(int(r["prescreen"]["bg_medoids_64"]) for r in rows),
        fg_medoids_64=sum(int(r["prescreen"]["fg_medoids_64"]) for r in rows),
    )

    videos, idx = np.unique([r["video"] for r in rows], return_inverse=True)
    draws = np.random.default_rng(design.SEED).integers(len(videos), size=(10000, len(videos)))
    denom = np.bincount(idx)[draws].sum(axis=1)
    comparisons = c45._pairwise(rows, design.PRIMARY, design.ARMS, idx, draws, denom)
    fg_single_comparisons = c45._pairwise(rows, "fg_single", ("stc", "query_single", "tde65_single"), idx, draws, denom)

    passed = evidence_stats[design.PRIMARY]["lost"] < 6 and all(
        comparisons[k]["lower"]["delta"] > 0 and comparisons[k]["lower"]["ci95"][0] > 0
        for k in GATE_BASELINES
    )
    return dict(
        primary_arm=design.PRIMARY,
        control_arm=design.CONTROL,
        groups=groups,
        evidence=evidence_stats,
        step5_prescreen=step5_prescreen,
        step3_flip_matrices=_flip_matrices(rows),
        baseline_to_c56_ours=comparisons,
        fg_single_comparisons=fg_single_comparisons,
        order=["correct", "wrong"],
        development_pass=passed if manual else None,
        records=rows,
    )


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
        c46.check_reference(vid, case["scores"], design, REFERENCES)
        plan = case["plan"]
        reps_bg = c39_links.medoids(np.asarray(plan["sim"], dtype=float))
        reps_fg = c39_links.medoids(np.asarray(plan["fg_sim"], dtype=float))
        sb = np.asarray(plan["salience"]["blind"], dtype=float)
        for row in entry["items"]:
            q = row["id"]
            scores = case["scores"][q]
            masks, keys = design.masks(plan, q)
            if set(scores) != set(design.ARMS):
                raise ValueError("Arm mismatch")
            s_65 = c44_design.deconfound_salience(plan["salience"][q], sb, alpha=design.ALPHA)
            fgmed_single = list(map(int, reps_fg[np.argsort(-s_65[reps_fg], kind="stable")[:32]]))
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
                    evidence=_evidence(keys, row["windows"], fgmed_single),
                    prescreen=dict(
                        bg_medoids_64=_both_in(reps_bg, row["windows"]),
                        fg_medoids_64=_both_in(reps_fg, row["windows"]),
                    ),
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


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["--audit"]:
        for name, value in zip(("summary", "blind_review"), audit(out)):
            if value != json.loads((out / (name + ".json")).read_bytes()):
                raise ValueError("Audit mismatch " + name)
        print("C56 verified")
    elif len(sys.argv) == 4 and sys.argv[2] == "--review":
        res = reviewed(out, Path(sys.argv[3]))
        b.save(out / "reviewed.json", res)
        print(res["groups"]["all"]["accuracy"])
        print("development_pass=", res["development_pass"])
    elif len(sys.argv) >= 4 and sys.argv[2] == "--prefill":
        _, blind = audit(out)
        merged, reused = c45.inherit_review(blind, [Path(p) for p in sys.argv[3:]])
        dst = out / "blind_review_prefilled.json"
        b.save(dst, merged)
        print(f"Prefilled {reused}/{len(merged)} items -> {dst}")
    elif len(sys.argv) == 2:
        import torch
        import transformers

        env = (torch.cuda.get_device_name(), str(torch.__version__), transformers.__version__)
        if env != ("NVIDIA RTX 6000D", "2.12.1+cu130", "5.24.1"):
            raise RuntimeError(f"C45 environment mismatch: {env}")
        summary = c45.run(out, compare, audit, "C56_COMMIT")
        print(summary["groups"]["all"]["accuracy"], flush=True)
        print("step5_prescreen=", summary["step5_prescreen"], flush=True)
    else:
        raise ValueError("Unknown arguments")
