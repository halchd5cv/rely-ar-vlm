"""C79. Compare question-blind spatial sampling at exactly two tokens per time grid.

One shared vision encode. Each mask gets its own 28-layer write and independent
suffix reads. Frozen C77/78 archives provide a zero-drift anchor and the Full
reference. This is a development comparison, not a held-out evaluation.
"""
import argparse
import hashlib
import json
import os
import tarfile
import time
from pathlib import Path

import numpy as np

from research.visual_memory import c31_benchmark as bm, c31_data, c55, c73, c74, c76
from research.visual_memory import c76_data, c76_design, c77, c78, post78_evidence as ev
from research.visual_memory.a1_oracle_headroom import uniform_indices

ROOT = Path(__file__).resolve().parents[2]
COVERAGE = ROOT / "docs/research/post78-evidence/coverage.json"
MANIFEST_SHA = "6b44430ee1f4a1f817d8f692857ea1ef5b25b04c4f31b7c886d11183f79f8502"
SEEDS = (79, 179, 279, 379, 479)
CONTROLS = ("flat", "power_2.5", "matched")
DISTANCE_CONTROLS = ("spread", "power_spread")
MIB = 1024**2


def frozen_distributions():
    report = json.loads(COVERAGE.read_bytes())
    digest = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    if digest != "54e027569fcb9f88a3cd9668a7631835899e7d88fc4af7aac757181e7cedc10a":
        raise ValueError("Offline evidence artifact changed")
    if not report["allow_gpu_integration"]:
        raise ValueError("Offline gate failed")
    d = ev.distributions(report["policy"])
    # Product-form null p(i,j) proportional to w_i*w_j for i<j. Match the
    # learned inclusion probability of EVERY cell, isolating pair dependence.
    def inclusion(p):
        return np.bincount(ev.I, p, minlength=60) + np.bincount(ev.J, p, minlength=60)

    target = inclusion(d["pair"])
    w = target.copy()
    for _ in range(200):
        p = w[ev.I] * w[ev.J]
        p /= p.sum()
        actual = inclusion(p)
        if np.max(abs(target - actual)) < 1e-12:
            # Exploratory only. With two positions per grid, 30/256 uniform
            # mass gives every cell at least one visit in expectation per video.
            floor = 30 / 256
            return {"pair": d["pair"], "power_2.5": d["power_2.5"], "matched": p, "iid": d["power_0"],
                    "guarded": (1-floor)*d["pair"] + floor*d["power_0"]}
        w[w > 0] *= np.sqrt(target[w > 0] / actual[w > 0])
    raise ValueError("Failed to match inclusion probabilities")


def qa_distributions():
    """Add distance controls without changing the locked geometry comparisons."""
    dist = frozen_distributions()
    table = json.loads(COVERAGE.with_name("spread.json").read_bytes())
    entries = [table["spread_units"], table["power_spread"]]
    if hashlib.sha256(json.dumps(entries).encode()).hexdigest() != "66ead43c284d52a7b9f09d3f0066dab8fd50e2a196cc32a249699490cd4dfcb6":
        raise ValueError("Distance controls changed")
    for name, rows, scale in zip(DISTANCE_CONTROLS, entries, (90300, 1)):
        p = np.zeros(len(ev.PAIRS))
        for j, weight in rows:
            p[j] = weight / scale
        dist[name] = p
    return dist


def masks(vid, distributions):
    """No features, question IDs, labels or logits enter mask construction."""
    flat = uniform_indices(15360, 512)
    offsets = (np.arange(256) * 60)[:, None]
    out = {"flat": flat}
    for seed in SEEDS:
        key = hashlib.sha256(f"C79/{seed}/{vid}".encode()).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(key[:8], "big")))
        draws = rng.random(256)
        shuffled = rng.permutation(flat.reshape(-1, 2) % 60)
        out[f"shuffle.{seed}"] = (offsets + shuffled).ravel()
        for name, p in distributions.items():
            cdf = p.cumsum()
            cdf[-1] = 1
            j = np.searchsorted(cdf, draws, side="right")
            out[f"{name}.{seed}"] = (offsets + np.column_stack([ev.I[j], ev.J[j]])).ravel()
    for idx in out.values():
        if not (np.all(np.diff(idx) > 0) and np.array_equal(idx // 60, np.repeat(np.arange(256), 2))):
            raise ValueError("C79 requires exactly two different positions in every grid")
    return out


def mask_hash(idx):
    return c73._layer_mask_hash([idx] * 28)


def references():
    base = Path(os.environ.get("C79_REFERENCE_DIR", ROOT / "research/results/baselines_2026"))
    old = base / "c77_joint_reduction_gate_474328399399.tar.gz"
    new = base / "c78_uniform_slim_pareto_c47daf4d8239.tar.gz"
    for path, sha in [(old, "22ec613ad5022dd7648429e01229f0d208f8af83f47565fd9a35d09600c9c76b"),
                      (new, "5e25cad28de139409b240793b53b07191c82a9846537c2c2fb13ff8dbf68ac77")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Wrong reference: {path}")
    a, cases = c74._load_cases_from_source(old)
    b, latest = c74._load_cases_from_source(new)
    if a["manifest_sha256"] != MANIFEST_SHA or b["manifest_sha256"] != MANIFEST_SHA:
        raise ValueError("Wrong reference cohort")
    full = c74._index_rows(cases, "full_kv")
    refs = {vid: [] for vid in b["targets"]}
    for key, row in sorted(c74._index_rows(latest, "uniform_512_kv").items()):
        refs[key[0]].append(dict(row, full_score=full[key]["tie_fraction"]))
    with tarfile.open(new) as archive:
        digests = json.load(archive.extractfile(f"{new.name[:-7]}/manifest_meta.json"))["frames_sha256"]
    return refs, digests


def question_scores(runs, ref):
    """Average tie credit across rotations and seeds. Never ensemble the logits."""
    values = {}
    for j, row in enumerate(ref):
        gt = (row["answer_idx"] + row["shift"]) % row["num_options"]
        for run in runs:
            if len(run) != len(ref) or len(run[j]) != row["num_options"]:
                raise ValueError("Incomplete question rotations")
            values.setdefault(row["question_id"], []).append(c76_design.credit_k(run[j], gt)[0])
    return np.array([np.mean(x) for x in values.values()])


def summarize(cases, refs):
    dist = qa_distributions()
    names = ["flat", "shuffle", *dist]
    if sorted(c["video"] for c in cases) != sorted(refs):
        raise ValueError("Wrong video set")
    records = []
    for c in cases:
        vid, banks = c["video"], c["arms"]
        ref = refs[vid]
        expected = masks(vid, dist)
        if banks.keys() != expected.keys():
            raise ValueError(f"Missing arm or seed on {vid}")
        for key, idx in expected.items():
            if banks[key]["mask"] != mask_hash(idx) or banks[key]["kv_bytes"] != 28*MIB:
                raise ValueError(f"Invalid mask or bytes on {vid} {key}")
        if banks["flat"]["logits"] != [r["logits"] for r in ref]:
            raise ValueError(f"C78 Uniform-512 logits drift on {vid}")
        full = {}
        for r in ref:
            full.setdefault(r["question_id"], []).append(r["full_score"])
        f = np.array([np.mean(x) for x in full.values()])
        rec = {}
        for name in names:
            keys = ["flat"] if name == "flat" else [f"{name}.{s}" for s in SEEDS]
            runs = [banks[k]["logits"] for k in keys]
            by_seed = np.stack([question_scores([run], ref) for run in runs])
            mean_q = by_seed.mean(0)
            # Decompose before averaging seeds, so opposite flips cannot cancel.
            rec[name] = dict(score=float(mean_q.mean()), seed=by_seed.mean(1),
                             lost=float(np.maximum(f-by_seed, 0).mean()),
                             gained=float(np.maximum(by_seed-f, 0).mean()),
                             lost_strict=((f == 1) & (by_seed == 0)).sum(1),
                             gained_strict=((f == 0) & (by_seed == 1)).sum(1),
                             cost=float(np.mean([banks[k]["cost_ms"] for k in keys])))
        records.append(rec)
    perf = {}
    for name in names:
        vals = [r[name] for r in records]
        seeds = 100*np.mean([v["seed"] for v in vals], axis=0)
        perf[name] = dict(video_equal_pct=100*float(np.mean([v["score"] for v in vals])),
                          seed_pct=seeds.tolist(), seed_sd_pp=float(seeds.std()),
                          full_one_to_zero_by_seed=np.sum([v["lost_strict"] for v in vals], axis=0).tolist(),
                          full_zero_to_one_by_seed=np.sum([v["gained_strict"] for v in vals], axis=0).tolist(),
                          lost_pp=100*float(np.mean([v["lost"] for v in vals])),
                          gained_pp=100*float(np.mean([v["gained"] for v in vals])),
                          mean_write_and_all_reads_ms=float(np.mean([v["cost"] for v in vals])))
    def contrasts(controls):
        delta = np.array([[r["pair"]["score"]-r[k]["score"] for k in controls] for r in records])
        tests = dict(zip(controls, ev.compare(delta)))
        for name, p in c76_design.holm_adjust({k: v["p"] for k, v in tests.items()}).items():
            tests[name]["holm"] = p
        return tests

    tests, distance = contrasts(CONTROLS), contrasts(DISTANCE_CONTROLS)
    def passed(group):
        return all(c["holm"] < .05 and c["ci95_pp"][0] > 0 for c in group.values())

    gain = len(refs) == 180 and passed(tests)
    return dict(videos=len(refs), questions=sum(r["shift"] == 0 for rows in refs.values() for r in rows),
                arms=perf, primary=tests, distance_controls=distance,
                mean_encode_s=float(np.mean([c["encode_s"] for c in cases])),
                supports_gain=gain, beats_distance_controls=gain and passed(distance))


def evaluate_video(vid, items, runtime, ref, dist):
    model, proc, sub, _ = runtime
    t0 = time.perf_counter()
    candidates = masks(vid, dist)
    select_ms = 1000*(time.perf_counter() - t0)
    t0 = time.perf_counter()
    feats, grid, seconds = bm.encode_video(
        [{"frame_paths": items[0]["frame_paths"]}], model, proc, sub, vision_prompt="Describe this video."
    )
    c74._cuda_sync()
    encode_s = time.perf_counter() - t0
    if grid.tolist() != [[256, 12, 20]] or len(feats) != 15360:
        raise ValueError("Spatial prior requires 256 x 6 x 10 after token merging")
    embeds, pos, start, end, _, suffixes = c78._prepare_prefix_and_suffixes(
        vid, items, runtime, feats, grid, seconds
    )
    del feats
    suffixes.sort(key=lambda s: (s["question_id"], s["shift"]))
    for s, r in zip(suffixes, ref, strict=True):
        if any(s[k] != r[k] for k in ("question_id", "shift", "answer_idx", "num_options", "position_hash")):
            raise ValueError(f"C78 suffix drift on {vid}")
    banks = {}
    for label, idx in candidates.items():
        t0 = time.perf_counter()
        kv, write_ms, peak, _ = c77._write_l0_prefix_kv_timed(runtime, embeds, pos, start, end, idx)
        sizes = c73._kv_stats(kv, start)
        if len(kv) != 28 or sizes[:2] != (14336, 28*MIB):
            raise ValueError(f"KV geometry changed on {vid} {label}")
        logits = [c76._read_suffix_from_kv_bank_k(
            runtime, kv, s["suf_embeds"], s["suf_pos_t"], s["letters"]
        )[0] for s in suffixes]
        elapsed = 1000*(time.perf_counter() - t0)
        del kv
        if label == "flat" and logits != [r["logits"] for r in ref]:
            raise ValueError(f"Strict C78 anchor failed on {vid}, check inputs and environment")
        banks[label] = dict(mask=mask_hash(idx), logits=logits, kv_bytes=sizes[1],
                            cost_ms=elapsed, write_ms=write_ms, peak_write_mib=peak)
    return dict(video=vid, encode_s=encode_s, select_all_ms=select_ms, arms=banks)


def run(out, manifest, smoke, refs, digests):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    groups, _ = c76_data.load_frozen_manifest(manifest, expected_sha256=MANIFEST_SHA, require_frames=True)
    if groups.keys() != refs.keys() or not 0 <= smoke <= len(refs):
        raise ValueError("Invalid C78 cohort or smoke size")
    if smoke == len(refs):
        raise ValueError("Use smoke=0 for the full cohort")
    targets = sorted(groups)[:smoke or None]
    dist = qa_distributions()
    for vid in targets:
        paths = groups[vid][0]["frame_paths"]
        if any(q["frame_paths"] != paths for q in groups[vid]) or c31_data.frame_digest(paths) != digests[vid]:
            raise ValueError(f"Frame digest mismatch on {vid}")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEEDS[0])
    model_path = os.getenv("MODEL_PATH", "/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct")
    meta = dict(commit=os.environ["C79_COMMIT"], targets=targets, smoke=smoke,
                manifest_sha256=MANIFEST_SHA, seeds=list(SEEDS), gpu=torch.cuda.get_device_name(),
                model=model_path, torch=str(torch.__version__), transformers=transformers.__version__,
                numpy=np.__version__)
    out.mkdir(parents=True, exist_ok=True)
    config = out / "run.json"
    if config.exists() and json.loads(config.read_bytes()) != meta:
        raise ValueError("Run metadata differs from previous run")
    c55._save_json(config, meta)
    proc = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
        local_files_only=True
    ).eval()
    ids = {k: proc.tokenizer.encode(k, add_special_tokens=False) for k in "ABCDE"}
    if any(len(v) != 1 for v in ids.values()) or len({v[0] for v in ids.values()}) != 5:
        raise ValueError("Expected five distinct single-token answer letters")
    runtime = (model, proc, bm.base._resolve_qwen_vl_submodules(model), {k: v[0] for k, v in ids.items()})
    with torch.inference_mode():
        for i, vid in enumerate(targets, 1):
            path = out / f"case_{vid}.json"
            if not path.exists():
                c55._save_json(path, evaluate_video(vid, groups[vid], runtime, refs[vid], dist))
            print(f"[{i}/{len(targets)}] {vid}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--manifest", type=Path)
    action.add_argument("--audit", action="store_true")
    parser.add_argument("--smoke-videos", type=int, default=0)
    args = parser.parse_args()
    refs, digests = references()
    if not args.audit:
        run(args.out, args.manifest, args.smoke_videos, refs, digests)
    meta, cases = c74._load_cases_from_source(args.out)
    targets = sorted(refs)[:meta["smoke"] or None]
    if (not 0 <= meta["smoke"] < len(refs) or meta["targets"] != targets or meta["manifest_sha256"] != MANIFEST_SHA
            or meta["seeds"] != list(SEEDS)):
        raise ValueError("Invalid audit cohort or protocol")
    summary = summarize(cases, {v: refs[v] for v in targets})
    if meta["smoke"]:
        summary = dict(status="smoke only", videos=len(targets))
    if args.audit:
        if args.out.is_dir():
            saved = json.loads((args.out / "summary.json").read_bytes())
        else:
            with tarfile.open(args.out) as z:
                saved = json.load(z.extractfile(next(k for k in z.getnames() if k.endswith("/summary.json"))))
        if saved != summary:
            raise ValueError("Summary mismatch")
        print("C79 audit verified")
    else:
        c55._save_json(args.out / "summary.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
