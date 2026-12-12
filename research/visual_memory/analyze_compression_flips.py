"""CPU-only Experiment E1: pre- vs post-compression flip decomposition on dev32.

Cross-joins archived 128f and 512f predictions on the 32 dev videos (96q) to
quantify both degradation (`Full right -> Compressed wrong`, F1->C0) and
recovery/gain (`Full wrong -> Compressed right`, F0->C1), separate near-tie
bfloat16 boundary flips from large-margin transitions, dissect 128f->512f
long-context degradation, and export a curated video/question diagnostic subset
for GPU experiments E2-E4.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.analyze_dev32_failures import (  # noqa: E402
    _index_by_key,
    _load_jsonl,
    compute_gt_margin,
)
from research.visual_memory.cloud_vlm import OPTION_LETTERS, _sanitize_json_value  # noqa: E402

DEFAULT_E1_PATHS: dict[str, Path] = {
    "meta": REPO_ROOT / "research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl",
    "full128": REPO_ROOT / "research/results/baselines_2026/native_videos_long32_128f/full_video_native/predictions.jsonl",
    "cand128": REPO_ROOT / "research/results/baselines_2026/spatial2x2_merge_step4/128f_025_merge_only/predictions.jsonl",
    "uniform128": REPO_ROOT / "research/results/baselines_2026/spatial_selector_128f_025/uniform_025/predictions.jsonl",
    "full512": REPO_ROOT / "research/results/baselines_2026/native_videos_long32_512f/full_video_native/predictions.jsonl",
    "cand_merge": REPO_ROOT / "research/results/baselines_2026/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl",
    "cand_hard": REPO_ROOT / "research/results/baselines_2026/spatial_selector_512f_cap1900/spatial2x2_cap1900/predictions.jsonl",
    "uniform512": REPO_ROOT / "research/results/baselines_2026/spatial_selector_512f_cap1900/uniform_cap1900/predictions.jsonl",
    "stc": REPO_ROOT / "research/results/baselines_2026/stage2_baselines_512f_cap1900/stc_gaussian_512f_cap1900/predictions.jsonl",
    "vmc": REPO_ROOT / "research/results/baselines_2026/det_96q_and_fa2_run37/vmc_512f_96q_det/predictions.jsonl",
    "flux": REPO_ROOT / "research/results/baselines_2026/det_96q_and_fa2_run37/flux_512f_96q_det/predictions.jsonl",
}

ARM_LABELS = {
    "cand_merge": "Candidate (merge_only, 512f)",
    "cand_hard": "Candidate (hard_drop, 512f)",
    "uniform512": "Uniform (cap1900, 512f)",
    "stc": "STC (gaussian, 512f)",
    "vmc": "VideoMemComp (kv1750 det, 512f)",
    "flux": "FluxMem (2,4,0.32 det, 512f)",
}


def compute_top1_top2_gap(option_logits: dict[str, Any] | None) -> float | None:
    """Returns ``top1_logit - top2_logit`` across available option logits."""
    if not isinstance(option_logits, dict):
        return None
    vals = [float(option_logits[o]) for o in OPTION_LETTERS if o in option_logits and option_logits[o] is not None]
    if len(vals) < 2:
        return None
    vals.sort(reverse=True)
    return float(vals[0] - vals[1])


def validate_prediction_records(
    records: dict[tuple[str, str], dict[str, Any]],
    meta_map: dict[tuple[str, str], dict[str, Any]],
    label: str,
) -> None:
    """Checks answer alignment, finite option_logits, and recomputed correctness."""
    for key, rec in records.items():
        expected_ans = str(meta_map[key].get("answer", "")).strip().upper()
        rec_ans = str(rec.get("answer", "")).strip().upper()
        if expected_ans and rec_ans != expected_ans:
            raise ValueError(f"Answer mismatch in {label} for {key}: {rec_ans} != {expected_ans}")
        pred = str(rec.get("pred", "")).strip().upper()
        corr = bool(int(rec["correct"]))
        if pred in OPTION_LETTERS and expected_ans in OPTION_LETTERS:
            if corr != (pred == expected_ans):
                raise ValueError(f"Correctness flag mismatch in {label} for {key}: pred={pred}, ans={expected_ans}, correct={corr}")
        logits = rec.get("option_logits")
        if isinstance(logits, dict) and logits:
            for opt, val in logits.items():
                if val is None or not math.isfinite(float(val)):
                    raise ValueError(f"Non-finite logit in {label} for {key} opt={opt}: {val}")


def compute_transition_matrix(
    ref_map: dict[tuple[str, str], dict[str, Any]],
    cmp_map: dict[tuple[str, str], dict[str, Any]],
    keys: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Computes the 2x2 transition counts and rates from ``ref`` to ``cmp``."""
    f1c1 = f1c0 = f0c1 = f0c0 = 0
    for k in keys:
        r_ok = bool(int(ref_map[k]["correct"]))
        c_ok = bool(int(cmp_map[k]["correct"]))
        if r_ok and c_ok:
            f1c1 += 1
        elif r_ok and not c_ok:
            f1c0 += 1
        elif not r_ok and c_ok:
            f0c1 += 1
        else:
            f0c0 += 1
    n = len(keys)
    ref_right = f1c1 + f1c0
    ref_wrong = f0c1 + f0c0
    return {
        "num_questions": n,
        "ref_correct": ref_right,
        "cmp_correct": f1c1 + f0c1,
        "cmp_acc": float((f1c1 + f0c1) / n) if n else 0.0,
        "f1_c1": f1c1,
        "f1_c0": f1c0,
        "f0_c1": f0c1,
        "f0_c0": f0c0,
        "f0_c1_share_of_all": float(f0c1 / n) if n else 0.0,
        "f0_c1_share_of_ref_wrong": float(f0c1 / ref_wrong) if ref_wrong else 0.0,
        "f1_c0_share_of_all": float(f1c0 / n) if n else 0.0,
        "f1_c0_share_of_ref_right": float(f1c0 / ref_right) if ref_right else 0.0,
        "net_delta": int(f0c1 - f1c0),
    }


def classify_128_512_subgroup(*, full128_ok: bool, full512_ok: bool, cand512_ok: bool) -> str:
    """Labels the 128f Full x 512f Full x 512f Candidate trajectory for flip analysis."""
    if (not full512_ok) and cand512_ok:
        return "long_context_recovery_candidate" if full128_ok else "both_full_wrong_compressed_right"
    if full512_ok and (not cand512_ok):
        return "both_full_right_compressed_wrong" if full128_ok else "only_512f_full_right_compressed_wrong"
    if full512_ok and cand512_ok:
        return "stable_both_right"
    return "stable_both_wrong"


def summarize_temporal_coverage(kept_per_tgrid: Sequence[int] | None) -> dict[str, float] | None:
    """Summarizes early/mid/late 1/3 token share and zero-tgrid fraction."""
    if not kept_per_tgrid:
        return None
    arr = np.asarray(kept_per_tgrid, dtype=np.float64)
    total = float(arr.sum())
    t = int(arr.size)
    if t == 0 or total <= 0:
        return None
    b1 = max(1, t // 3)
    b2 = max(b1 + 1, (2 * t) // 3) if t >= 3 else t
    return {
        "num_tgrids": float(t),
        "zero_tgrid_frac": float(np.mean(arr == 0)),
        "early_share": float(arr[:b1].sum() / total),
        "mid_share": float(arr[b1:b2].sum() / total) if b2 > b1 else 0.0,
        "late_share": float(arr[b2:].sum() / total) if t > b2 else 0.0,
        "max_tgrid_tokens": float(arr.max()),
    }


def _median_or_none(vals: Sequence[float]) -> float | None:
    return float(np.median(vals)) if vals else None


def analyze_compression_flips(paths: dict[str, Path], near_tie_threshold: float = 0.5) -> dict[str, Any]:
    """Runs complete Experiment E1 flip decomposition across 128f and 512f archived predictions."""
    indexed = {name: _index_by_key(_load_jsonl(path), name) for name, path in paths.items()}
    keys = sorted(indexed["full512"].keys())
    if not keys:
        raise ValueError("No questions in full512")
    for name, m in indexed.items():
        if sorted(m.keys()) != keys:
            raise ValueError(f"Key mismatch between full512 and {name}")
    for name, m in indexed.items():
        if name != "meta":
            validate_prediction_records(m, indexed["meta"], name)

    transitions_512f = {
        arm: compute_transition_matrix(indexed["full512"], indexed[arm], keys)
        for arm in ("cand_merge", "cand_hard", "uniform512", "stc", "vmc", "flux")
    }
    extra_transitions = {
        "128f_full_vs_cand128": compute_transition_matrix(indexed["full128"], indexed["cand128"], keys),
        "128f_full_vs_uniform128": compute_transition_matrix(indexed["full128"], indexed["uniform128"], keys),
        "128f_full_vs_512f_full": compute_transition_matrix(indexed["full128"], indexed["full512"], keys),
    }

    main4 = ("cand_merge", "stc", "vmc", "flux")
    f0_keys = [k for k in keys if not int(indexed["full512"][k]["correct"])]
    f1_keys = [k for k in keys if int(indexed["full512"][k]["correct"])]
    consensus = {
        "full512_wrong_right_counts_among_4": {
            str(cnt): sum(
                1 for k in f0_keys if sum(int(indexed[a][k]["correct"]) for a in main4) == cnt
            )
            for cnt in range(5)
        },
        "full512_right_wrong_counts_among_4": {
            str(cnt): sum(
                1 for k in f1_keys if sum(int(not int(indexed[a][k]["correct"])) for a in main4) == cnt
            )
            for cnt in range(5)
        },
    }

    quadrants: dict[str, list[tuple[str, str]]] = {
        "f1_c1": [],
        "f1_c0": [],
        "f0_c1": [],
        "f0_c0": [],
    }
    subgroup_counts: dict[str, int] = defaultdict(int)
    task_flip_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "f1_c1": 0, "f1_c0": 0, "f0_c1": 0, "f0_c0": 0}
    )

    f1_c0_items: list[dict[str, Any]] = []
    f0_c1_items: list[dict[str, Any]] = []

    all_questions = []
    for k in keys:
        vid, qid = k
        meta = indexed["meta"][k]
        ans = str(meta.get("answer", "")).strip().upper()
        task = str(meta.get("task_type", "unknown"))
        domain = str(meta.get("domain", "unknown"))

        f128_ok = bool(int(indexed["full128"][k]["correct"]))
        c128_ok = bool(int(indexed["cand128"][k]["correct"]))
        f512_ok = bool(int(indexed["full512"][k]["correct"]))
        c512_ok = bool(int(indexed["cand_merge"][k]["correct"]))

        if f512_ok and c512_ok:
            q_name = "f1_c1"
        elif f512_ok and not c512_ok:
            q_name = "f1_c0"
        elif not f512_ok and c512_ok:
            q_name = "f0_c1"
        else:
            q_name = "f0_c0"
        quadrants[q_name].append(k)

        sub_label = classify_128_512_subgroup(
            full128_ok=f128_ok, full512_ok=f512_ok, cand512_ok=c512_ok
        )
        subgroup_counts[sub_label] += 1
        all_questions.append({"video_id": vid, "question_id": qid, "quadrant": q_name,
                              "subgroup_128_512": sub_label})

        tb = task_flip_counts[task]
        tb["n"] += 1
        tb[q_name] += 1

        if q_name in ("f1_c0", "f0_c1"):
            f_row = indexed["full512"][k]
            c_row = indexed["cand_merge"][k]
            f_gap = compute_top1_top2_gap(f_row.get("option_logits"))
            c_gap = compute_top1_top2_gap(c_row.get("option_logits"))
            f_margin = compute_gt_margin(f_row.get("option_logits"), ans)
            c_margin = compute_gt_margin(c_row.get("option_logits"), ans)
            cov = summarize_temporal_coverage(c_row.get("kept_per_tgrid"))
            right_512 = [a for a in ("cand_hard", "uniform512", "stc", "vmc", "flux") if int(indexed[a][k]["correct"])]
            item = {
                "video_id": vid,
                "question_id": qid,
                "quadrant": q_name,
                "subgroup_128_512": sub_label,
                "domain": domain,
                "task_type": task,
                "answer": ans,
                "full128_correct": f128_ok,
                "cand128_correct": c128_ok,
                "full512_pred": str(f_row.get("pred")),
                "cand512_pred": str(c_row.get("pred")),
                "full512_top12_gap": f_gap,
                "cand512_top12_gap": c_gap,
                "full512_near_tie": (f_gap is not None and f_gap <= near_tie_threshold),
                "cand512_near_tie": (c_gap is not None and c_gap <= near_tie_threshold),
                "full512_gt_margin": f_margin,
                "cand512_gt_margin": c_margin,
                "delta_gt_margin": (float(c_margin - f_margin) if (f_margin is not None and c_margin is not None) else None),
                "other_512_right": right_512,
                "num_main4_right": sum(int(indexed[a][k]["correct"]) for a in main4),
                "temporal_coverage": cov,
                "question": str(meta.get("question", "")).strip(),
            }
            if q_name == "f1_c0":
                f1_c0_items.append(item)
            else:
                f0_c1_items.append(item)

    quadrant_stats: dict[str, Any] = {}
    for q_name, q_keys in quadrants.items():
        f_gaps = []
        c_gaps = []
        d_margins = []
        covs = []
        for k in q_keys:
            ans = str(indexed["meta"][k].get("answer", "")).strip().upper()
            fg = compute_top1_top2_gap(indexed["full512"][k].get("option_logits"))
            cg = compute_top1_top2_gap(indexed["cand_merge"][k].get("option_logits"))
            fm = compute_gt_margin(indexed["full512"][k].get("option_logits"), ans)
            cm = compute_gt_margin(indexed["cand_merge"][k].get("option_logits"), ans)
            if fg is not None:
                f_gaps.append(fg)
            if cg is not None:
                c_gaps.append(cg)
            if fm is not None and cm is not None:
                d_margins.append(float(cm - fm))
            cov = summarize_temporal_coverage(indexed["cand_merge"][k].get("kept_per_tgrid"))
            if cov is not None:
                covs.append(cov)
        quadrant_stats[q_name] = {
            "count": len(q_keys),
            "full512_top12_gap_median": _median_or_none(f_gaps),
            "cand512_top12_gap_median": _median_or_none(c_gaps),
            "full512_near_tie_count": sum(1 for g in f_gaps if g <= near_tie_threshold),
            "cand512_near_tie_count": sum(1 for g in c_gaps if g <= near_tie_threshold),
            "delta_gt_margin_median": _median_or_none(d_margins),
            "mean_zero_tgrid_frac": float(np.mean([c["zero_tgrid_frac"] for c in covs])) if covs else None,
            "mean_early_share": float(np.mean([c["early_share"] for c in covs])) if covs else None,
            "mean_mid_share": float(np.mean([c["mid_share"] for c in covs])) if covs else None,
            "mean_late_share": float(np.mean([c["late_share"] for c in covs])) if covs else None,
        }

    flip_items = sorted(f1_c0_items + f0_c1_items, key=lambda x: (x["quadrant"], x["video_id"], x["question_id"]))
    diag_vids = sorted({it["video_id"] for it in flip_items})
    diagnostic_subset = {
        "scope": "dev32_512f_e1_flips",
        "num_videos": len(diag_vids),
        "num_flip_questions": len(flip_items),
        "num_f1_c0": len(f1_c0_items),
        "num_f0_c1": len(f0_c1_items),
        "video_ids": diag_vids,
        "questions": [
            {
                "video_id": it["video_id"],
                "question_id": it["question_id"],
                "quadrant": it["quadrant"],
                "subgroup_128_512": it["subgroup_128_512"],
                "full512_near_tie": it["full512_near_tie"],
                "cand512_near_tie": it["cand512_near_tie"],
            }
            for it in flip_items
        ],
    }

    paired_groups = []
    for a, b in ((1, 0), (0, 1), (1, 1), (0, 0)):
        group = [k for k in keys if (int(indexed["full128"][k]["correct"]),
                                     int(indexed["full512"][k]["correct"])) == (a, b)]
        paired_groups.append({
            "full128": a, "full512": b, "n": len(group),
            **{m: sum(int(indexed[m][k]["correct"]) for k in group)
               for m in ("cand_merge", "uniform512", "stc", "vmc", "flux")},
        })

    report = {
        "scope": "dev32_96q_e1_compression_flips",
        "num_questions": len(keys),
        "num_videos": len({k[0] for k in keys}),
        "near_tie_threshold": float(near_tie_threshold),
        "transitions_512f_vs_full512": transitions_512f,
        "extra_transitions": extra_transitions,
        "paired_groups": paired_groups,
        "consensus_among_main4": consensus,
        "candidate_quadrant_stats": quadrant_stats,
        "subgroup_128_512_counts": dict(sorted(subgroup_counts.items())),
        "by_task_type": dict(sorted(task_flip_counts.items())),
        "f1_c0_items": f1_c0_items,
        "f0_c1_items": f0_c1_items,
        "diagnostic_subset": diagnostic_subset,
        "all_questions": all_questions,
    }
    return _sanitize_json_value(report)


def render_e1_markdown(report: dict[str, Any]) -> str:
    """Renders Experiment E1 findings as a clean Markdown report."""
    n = report["num_questions"]
    t512 = report["transitions_512f_vs_full512"]
    extra = report["extra_transitions"]
    cons = report["consensus_among_main4"]
    qstats = report["candidate_quadrant_stats"]
    subs = report["subgroup_128_512_counts"]
    diag = report["diagnostic_subset"]

    lines = [
        "# Experiment E1: Pre- vs Post-Compression Flip Analysis (`dev32`, 96q)",
        "",
        f"- Scope: `{report['num_videos']} dev videos / {n} questions` (zero Run 39 blind data used)",
        f"- Near-tie threshold (`top1 - top2` logit gap): `<= {report['near_tie_threshold']:.2f}`",
        "",
        "## 1. 2x2 Transition Matrices (`512f` Compressed vs `FullVideoNative 512f = 45/96 = 46.9%`)",
        "",
        "| Compressed Arm | Acc | `F1->C1` | `F1->C0` (Degrad.) | `F0->C1` (Gain) | `F0->C0` | `F0->C1` / All 96 | `F0->C1` / Full Wrong (51) | Net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("cand_merge", "cand_hard", "uniform512", "stc", "vmc", "flux"):
        t = t512[arm]
        lines.append(
            f"| `{ARM_LABELS[arm]}` | `{t['cmp_acc']:.1%}` | `{t['f1_c1']}` | `{t['f1_c0']}` | "
            f"`{t['f0_c1']}` | `{t['f0_c0']}` | `{t['f0_c1']}/{n} ({t['f0_c1_share_of_all']:.1%})` | "
            f"`{t['f0_c1']}/{t['f0_c1']+t['f0_c0']} ({t['f0_c1_share_of_ref_wrong']:.1%})` | `{t['net_delta']:+d}` |"
        )

    lines.extend([
        "",
        "### Frame-Count Context (`128f` vs `512f`)",
        "",
        "| Comparison | `A1->B1` | `A1->B0` | `A0->B1` | `A0->B0` | `A0->B1` / All 96 | Net |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, label in (
        ("128f_full_vs_cand128", "128f Full (47/96) -> Cand 0.25 (47/96)"),
        ("128f_full_vs_uniform128", "128f Full (47/96) -> Uniform 0.25 (42/96)"),
        ("128f_full_vs_512f_full", "128f Full (47/96) -> 512f Full (45/96)"),
    ):
        t = extra[name]
        lines.append(
            f"| `{label}` | `{t['f1_c1']}` | `{t['f1_c0']}` | `{t['f0_c1']}` | `{t['f0_c0']}` | "
            f"`{t['f0_c1']}/{n} ({t['f0_c1_share_of_all']:.1%})` | `{t['net_delta']:+d}` |"
        )

    lines.extend(["", "### Correct counts grouped by Full128 and Full512 correctness",
                  "", "| Full128 | Full512 | N | Candidate | Uniform | STC | VMC | Flux |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for row in report["paired_groups"]:
        lines.append("| " + " | ".join(str(row[k]) for k in
                     ("full128", "full512", "n", "cand_merge", "uniform512", "stc", "vmc", "flux")) + " |")

    lines.extend([
        "",
        "## 2. Cross-Method Consensus & Logit Margins (`Candidate merge_only` vs `Full512`)",
        "",
        "- `Full512 = 0` (`51q`) corrected by `[0, 1, 2, 3, 4]` of `{Cand, STC, VMC, Flux}`: "
        + ", ".join(f"`{k}/4: {v}`" for k, v in cons["full512_wrong_right_counts_among_4"].items()),
        "- `Full512 = 1` (`45q`) broken by `[0, 1, 2, 3, 4]` of `{Cand, STC, VMC, Flux}`: "
        + ", ".join(f"`{k}/4: {v}`" for k, v in cons["full512_right_wrong_counts_among_4"].items()),
        "",
        "| Quadrant | N | Full `top1-top2` Med | Cand `top1-top2` Med | Full Near-Tie | Cand Near-Tie | `ΔGT-margin` Med | Zero-tgrid Mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for q_name, q_label in (
        ("f1_c1", "F1->C1 (Both Right)"),
        ("f1_c0", "F1->C0 (Full Right, Cand Wrong)"),
        ("f0_c1", "F0->C1 (Full Wrong, Cand Right)"),
        ("f0_c0", "F0->C0 (Both Wrong)"),
    ):
        qs = qstats[q_name]
        fg_s = f"{qs['full512_top12_gap_median']:.3f}" if qs["full512_top12_gap_median"] is not None else "-"
        cg_s = f"{qs['cand512_top12_gap_median']:.3f}" if qs["cand512_top12_gap_median"] is not None else "-"
        dm_s = f"{qs['delta_gt_margin_median']:+.3f}" if qs["delta_gt_margin_median"] is not None else "-"
        zt = f"{qs['mean_zero_tgrid_frac']:.3f}" if qs["mean_zero_tgrid_frac"] is not None else "-"
        lines.append(
            f"| `{q_label}` | `{qs['count']}` | `{fg_s}` | "
            f"`{cg_s}` | `{qs['full512_near_tie_count']}` | "
            f"`{qs['cand512_near_tie_count']}` | `{dm_s}` | `{zt}` |"
        )

    lines.extend([
        "",
        "## 3. `128f Full × 512f Full × 512f Candidate` Trajectory Breakdown",
        "",
        f"- `F0->C1` (`16q`) = `long_context_recovery_candidate` (`128f=1, 512f=0, Cand=1`): **`{subs.get('long_context_recovery_candidate', 0)}`** | `both_full_wrong_compressed_right` (`128f=0, 512f=0, Cand=1`): **`{subs.get('both_full_wrong_compressed_right', 0)}`**",
        f"- `F1->C0` (`9q`) = `both_full_right_compressed_wrong` (`128f=1, 512f=1, Cand=0`): **`{subs.get('both_full_right_compressed_wrong', 0)}`** | `only_512f_full_right_compressed_wrong` (`128f=0, 512f=1, Cand=0`): **`{subs.get('only_512f_full_right_compressed_wrong', 0)}`**",
        f"- Curated E2-E4 GPU Diagnostic Subset: **`{diag['num_videos']} videos / {diag['num_flip_questions']} flip questions`** (`{diag['num_f1_c0']} F1->C0 + {diag['num_f0_c1']} F0->C1`).",
        "",
        "## 4. All `F1->C0` (9q) & `F0->C1` (16q) Questions",
        "",
        "| QID | Quadrant | Subgroup (`128f/512f/Cand`) | Task Type | Full->Cand | `ΔGT-margin` | NearTie (F/C) | Other 512f Right |",
        "|---|---|---|---|---|---:|:---:|---|",
    ])
    for it in sorted(report["f1_c0_items"] + report["f0_c1_items"], key=lambda r: (r["quadrant"], r["video_id"], r["question_id"])):
        dm = f"{it['delta_gt_margin']:+.3f}" if it["delta_gt_margin"] is not None else "-"
        nt = f"{'Y' if it['full512_near_tie'] else 'N'}/{'Y' if it['cand512_near_tie'] else 'N'}"
        lines.append(
            f"| `{it['video_id']}/{it['question_id']}` | `{it['quadrant']}` | `{it['subgroup_128_512']}` | "
            f"`{it['task_type']}` | `{it['full512_pred']}->{it['cand512_pred']} (gt={it['answer']})` | "
            f"`{dm}` | `{nt}` | `{','.join(it['other_512_right']) or '-'}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment E1: pre- vs post-compression flip analysis on dev32.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "research/results/baselines_2026/dev32_compression_flips_e1",
    )
    parser.add_argument("--near-tie-threshold", type=float, default=0.5)
    args = parser.parse_args()

    report = analyze_compression_flips(DEFAULT_E1_PATHS, near_tie_threshold=args.near_tie_threshold)
    all_items = report.pop("all_questions")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "dev32_all_questions.json").write_text(
        json.dumps({"questions": all_items}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "flip_analysis_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "e2_e4_diagnostic_subset.json").write_text(
        json.dumps(report["diagnostic_subset"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = render_e1_markdown(report)
    (args.out_dir / "COMPRESSION_FLIPS_E1.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
