"""Audit C12 paired 4-shift {orig, T33} archive and merge with C11 Full/Candidate."""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
repo = out.parents[2]
sys.path.insert(0, str(repo))

from research.visual_memory import c12_paired_dev32 as c12p  # noqa: E402
from research.visual_memory.c12_statistics import analyze

c12_dir = repo / "research/results/baselines_2026/c12_paired_dev32"
c11_dir = repo / "research/results/baselines_2026/c11_decompose_dev32"

for sum_file in (out / "SHA256SUMS", out.parent / "c11-dev32/SHA256SUMS"):
    for line in sum_file.read_text(encoding="utf8").splitlines():
        digest, rel = line.split(maxsplit=1)
        if hashlib.sha256((repo / rel).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {rel}")

run12 = json.loads((c12_dir / "run.json").read_text(encoding="utf8"))
assert (run12["attention"], run12["deterministic"], run12["manifest_sha256"]) == (
    "sdpa", True, c12p.DEV32_MANIFEST_SHA256
)

c12_rows, c12_stats = [], []
for i in range(1, 33):
    c12_rows.extend(json.loads(s) for s in (c12_dir / f"video_{i:02d}.jsonl").read_text(encoding="utf8").splitlines() if s.strip())
    c12_stats.extend(json.loads((c12_dir / f"video_{i:02d}_stats.json").read_text(encoding="utf8")))

sum12 = json.loads((c12_dir / "summary.json").read_text(encoding="utf8"))
peak12 = sum12.pop("peak_allocated_bytes")
assert c12p.summarize(c12_rows, c12_stats, run12["methods"]) == sum12

c11_rows = []
for i in range(1, 33):
    c11_rows.extend(json.loads(s) for s in (c11_dir / f"video_{i:02d}.jsonl").read_text(encoding="utf8").splitlines() if s.strip())
sum11 = json.loads((c11_dir / "summary.json").read_text(encoding="utf8"))

by_key = {(r["video_id"], r["question_id"], r["mode"], r["arm"], r["shift"]): r for r in c12_rows + c11_rows}
analyze(c12_rows + c11_rows, out)
sizes = []
for i in range(1,33):
    with np.load(c11_dir / f"video_{i:02d}.npz") as z:
        sizes.append(int(z["grid"].prod()) // 4)
q_keys = sorted({(r["video_id"], r["question_id"]) for r in c12_rows})
vids = sorted({v for v, _ in q_keys})
assert len(q_keys) == 96 and len(vids) == 32

methods = ["full", "raw_1900", "merge_1900", "uniform_1900", "stc_1900", "fluxmem", "videomemcomp"]
blind5 = ["merge_1900", "uniform_1900", "stc_1900", "fluxmem", "videomemcomp"]

def _trans(arm: str, mode: str) -> tuple[int, float, int, float]:
    f1 = f0 = broken = corr = 0
    for v, q in q_keys:
        for s in range(4):
            r_ok = by_key[v, q, mode, "full", s]["correct"]
            c_ok = by_key[v, q, mode, arm, s]["correct"]
            if r_ok == 1:
                f1 += 1
                broken += int(c_ok == 0)
            else:
                f0 += 1
                corr += int(c_ok == 1)
    return broken, round(100.0 * broken / f1, 2), corr, round(100.0 * corr / f0, 2)

method_rows = []
for m in methods:
    if m in sum12["arms"]:
        meta = sum12["arms"][m]
        a_orig, a_t33 = sum12["arms"][f"{m}__orig"], sum12["arms"][f"{m}__T33"]
        ans_orig, ans_t33 = a_orig["all4"]["answer_ms_med"], a_t33["all4"]["answer_ms_med"]
        kept, write_ms, fkv, pkv = meta["kept_vis_mean"], meta["write_ms_med"], meta["final_kv_mib_mean"], meta["process_kv_peak_mib_max"]
    else:
        a_orig, a_t33 = sum11["arms"][f"{m}__orig"], sum11["arms"][f"{m}__T33"]
        ans_orig = round(float(np.median([by_key[v, q, "orig", m, s]["prefill_ms"] for v, q in q_keys for s in range(4)])), 2)
        ans_t33 = round(float(np.median([by_key[v, q, "T33", m, s]["prefill_ms"] for v, q in q_keys for s in range(4)])), 2)
        kept = float(np.mean(sizes)) if m == "full" else 1900.0
        write_ms = ""
        fkv = round(kept * 2 * 28 * 4 * 128 * 2 / 2**20, 2)
        pkv = ""
    measured = m == "videomemcomp"
    bo, bro, co, cro = _trans(m, "orig")
    bt, brt, ct, crt = _trans(m, "T33")
    method_rows.append({
        "method": m,
        "kept_vis_mean": kept,
        "write_ms_med": write_ms,
        "prefill_only_ms_orig_med": ans_orig,
        "prefill_only_ms_T33_med": ans_t33,
        "theoretical_visual_kv_mib_mean": "" if measured else fkv,
        "final_kv_mib_mean": fkv if measured else "",
        "sampled_write_kv_peak_mib_max": pkv if measured else "",
        "orig_all4_acc": a_orig["all4"]["acc_pct"],
        "orig_held123_acc": a_orig["held123"]["acc_pct"],
        "orig_all4_margin": a_orig["all4"]["mean_margin"],
        "T33_all4_acc": a_t33["all4"]["acc_pct"],
        "T33_held123_acc": a_t33["held123"]["acc_pct"],
        "T33_all4_margin": a_t33["all4"]["mean_margin"],
        "broken_orig": bo, "broken_rate_orig_pct": bro,
        "corrected_orig": co, "corrected_rate_orig_pct": cro,
        "broken_T33": bt, "broken_rate_T33_pct": brt,
        "corrected_T33": ct, "corrected_rate_T33_pct": crt,
    })

draws = np.random.default_rng(55).integers(len(vids), size=(10000, len(vids)))
contrast_specs = (
    [(f"{m}_T33_vs_orig", (m, "T33"), (m, "orig")) for m in methods]
    + [(f"merge_1900_vs_{m}_{mode}", ("merge_1900", mode), (m, mode))
       for mode in c12p.MODES for m in ("uniform_1900", "stc_1900", "fluxmem", "videomemcomp")]
    + [(f"{m}_vs_full_{mode}", (m, mode), ("full", mode))
       for mode in c12p.MODES for m in blind5]
)
contrast_rows = []
for cname, (aa, am), (ba, bm) in contrast_specs:
    for split, shifts in (("all4", (0, 1, 2, 3)), ("held123", (1, 2, 3))):
        per_v = defaultdict(list)
        broken = corr = 0
        for v, q in q_keys:
            diffs = []
            for s in shifts:
                ca, cb = by_key[v, q, am, aa, s]["correct"], by_key[v, q, bm, ba, s]["correct"]
                diffs.append(ca - cb)
                broken += int(cb == 1 and ca == 0)
                corr += int(cb == 0 and ca == 1)
            per_v[v].append(float(np.mean(diffs)) * 100.0)
        arr = np.array([float(np.mean(per_v[v])) for v in vids], dtype=float)
        lo, hi = np.quantile(arr[draws].mean(1), [0.025, 0.975])
        contrast_rows.append({
            "contrast": cname, "split": split,
            "delta_pp": round(float(arr.mean()), 4),
            "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4),
            "broken": broken, "corrected": corr,
        })

overlap_rows = []
consensus = {}
for mode in c12p.MODES:
    ref_ok = {(v, q, s) for v, q in q_keys for s in range(4) if by_key[v, q, mode, "full", s]["correct"] == 1}
    bsets = {m: {k for k in ref_ok if by_key[k[0], k[1], mode, m, k[2]]["correct"] == 0} for m in blind5}
    consensus[mode] = dict(sorted(Counter(sum(k in bsets[m] for m in blind5) for k in ref_ok).items()))
    for a, b in combinations(blind5, 2):
        sa, sb = bsets[a], bsets[b]
        inter, union = len(sa & sb), len(sa | sb)
        overlap_rows.append({
            "mode": mode, "ref_right_trials": len(ref_ok),
            "method_a": a, "method_b": b,
            "broken_a": len(sa), "broken_b": len(sb),
            "both_broken": inter, "union": union,
            "jaccard": round(inter / union, 4) if union else 0.0,
        })

def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

_write_csv(out / "methods.csv", method_rows)
_write_csv(out / "contrasts.csv", contrast_rows)
_write_csv(out / "broken_overlap.csv", overlap_rows)
print("Peak allocated GiB:", round(peak12 / 2**30, 3))
print("Broken consensus across 5 blind methods:", consensus)
for r in method_rows:
    print(r["method"], r["orig_all4_acc"], r["T33_all4_acc"])
print("=== Key all4 contrasts ===")
for r in contrast_rows:
    if r["split"] == "all4" and ("_T33_vs_orig" in r["contrast"] or "merge_1900_vs_" in r["contrast"]):
        print(f"  {r['contrast']:32s}: {r['delta_pp']:+6.2f} [{r['ci95_low']:+6.2f}, {r['ci95_high']:+6.2f}]")
