"""Failure diagnosis toolkit for 128f/512f Video-MME same-``videos`` evaluations.

Provides two subcommands:
1. ``extract``: finds all questions where core methods disagree in predicted
   letter, summarizes pairwise flip counts, task-type distribution, and actual
   per-question token/KV ranges, and exports an annotation-ready workbook
   (``disagreement_cases.jsonl`` + ``DISAGREEMENT_CASES.md``).
2. ``score``: joins annotated ``evidence_frame_spans`` against predictions that
   log ``kept_per_tgrid`` (and optional ``vit_encoded_tgrids``) to classify each
   failure into ``evidence_dropped``, ``evidence_vit_cached``,
   ``retained_still_wrong``, or ``global_or_unannotated``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_MANIFEST_128F = (
    REPO_ROOT / "research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl"
)
DEFAULT_OUT_DIR_128F = REPO_ROOT / "research/results/baselines_2026/failure_diagnosis_128f"

DEFAULT_RUNS_128F: tuple[tuple[str, str], ...] = (
    ("Full", "research/results/baselines_2026/native_videos_long32_128f/full_video_native/predictions.jsonl"),
    ("Stream50", "research/results/baselines_2026/native_videos_long32_128f/streaming_050/predictions.jsonl"),
    ("Unif50", "research/results/baselines_2026/native_videos_long32_128f/uniform_050/predictions.jsonl"),
    ("STC_g50", "research/results/baselines_2026/stc_gaussian_050_long32_128f/stc/predictions.jsonl"),
    ("Stream25", "research/results/baselines_2026/native_videos_long32_128f/streaming_025/predictions.jsonl"),
    ("Unif25", "research/results/baselines_2026/native_videos_long32_128f/uniform_025/predictions.jsonl"),
    ("STC_g25", "research/results/baselines_2026/stc_long32_128f/stc/predictions.jsonl"),
    ("VMC_1950", "research/results/baselines_2026/videomemcomp_long32_128f_kv1950/videomemcomp/predictions.jsonl"),
    ("VMC_1000", "research/results/baselines_2026/videomemcomp_long32_128f_kv1000/videomemcomp/predictions.jsonl"),
)
DEFAULT_CORE_METHODS = ("Full", "Stream50", "Unif50", "STC_g50", "Stream25", "Unif25", "STC_g25")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def parse_runs_arg(raw: str | None) -> list[tuple[str, Path]]:
    """Parses comma-separated ``NAME=PATH`` specs into ``(name, Path)`` tuples."""
    if not raw:
        return [(name, REPO_ROOT / rel) for name, rel in DEFAULT_RUNS_128F]
    specs: list[tuple[str, Path]] = []
    seen_names: set[str] = set()
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected NAME=PATH in --runs, got {item!r}")
        name, path_str = item.split("=", 1)
        name = name.strip()
        if not name or name in seen_names:
            raise ValueError(f"Duplicate or empty run name {name!r} in --runs")
        seen_names.add(name)
        specs.append((name, Path(path_str.strip())))
    if not specs:
        raise ValueError("No runs provided in --runs")
    return specs


def _compute_logit_margin(option_logits: dict[str, Any] | None) -> float | None:
    if not isinstance(option_logits, dict) or len(option_logits) < 2:
        return None
    vals: list[float] = []
    for v in option_logits.values():
        if v is None:
            return None
        fv = float(v)
        if not math.isfinite(fv):
            return None
        vals.append(fv)
    vals.sort()
    return float(vals[-1] - vals[-2])


def _load_and_validate_runs(
    run_specs: Sequence[tuple[str, Path]],
    manifest_by_qid: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Loads prediction files keyed by ``question_id`` and validates key/answer alignment."""
    runs: dict[str, dict[str, dict[str, Any]]] = {}
    ref_qids: set[str] | None = set(manifest_by_qid.keys()) if manifest_by_qid is not None else None

    for name, path in run_specs:
        if not path.is_file():
            raise FileNotFoundError(f"Prediction file for {name!r} not found: {path}")
        by_qid: dict[str, dict[str, Any]] = {}
        for row in _load_jsonl(path):
            qid = str(row["question_id"])
            if qid in by_qid:
                raise ValueError(f"Duplicate question_id {qid!r} in {path}")
            by_qid[qid] = row

        if ref_qids is None:
            ref_qids = set(by_qid.keys())
        elif set(by_qid.keys()) != ref_qids:
            missing = sorted(ref_qids - set(by_qid.keys()))[:5]
            extra = sorted(set(by_qid.keys()) - ref_qids)[:5]
            raise ValueError(
                f"question_id mismatch for {name!r} ({path}): missing={missing}, extra={extra}"
            )

        if manifest_by_qid is not None:
            for qid, row in by_qid.items():
                m_ans = str(manifest_by_qid[qid]["answer"]).strip().upper()
                r_ans = str(row["answer"]).strip().upper()
                if m_ans != r_ans:
                    raise ValueError(
                        f"Answer mismatch on {qid!r} in {name!r}: manifest={m_ans}, pred={r_ans}"
                    )
        runs[name] = by_qid
    return runs


def _classify_priority(
    row_by_method: dict[str, dict[str, Any]],
    core_methods: Sequence[str],
    reference: str,
) -> tuple[int, str]:
    ref_ok = bool(row_by_method[reference]["correct"]) if reference in row_by_method else False
    stream_bad = any(
        m in row_by_method and not bool(row_by_method[m]["correct"])
        for m in ("Stream25", "Stream50")
    )
    stc_bad = any(
        m in row_by_method and not bool(row_by_method[m]["correct"])
        for m in ("STC_g25", "STC_g50")
    )
    comp_ok = any(
        m != reference and m in row_by_method and bool(row_by_method[m]["correct"])
        for m in core_methods
    )
    if ref_ok and stream_bad:
        return 1, "P1_Full_ok_Stream_bad"
    if ref_ok and stc_bad:
        return 2, "P2_Full_ok_STC_bad"
    if (not ref_ok) and comp_ok:
        return 3, "P3_Full_bad_Comp_ok"
    return 4, "P4_Other_disagreement"


def extract_disagreements(
    *,
    manifest_path: Path,
    run_specs: Sequence[tuple[str, Path]],
    core_methods: Sequence[str],
    reference: str = "Full",
    out_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extracts disagreement questions and writes JSONL + Markdown workbooks."""
    manifest_rows = _load_jsonl(manifest_path)
    manifest_by_qid: dict[str, dict[str, Any]] = {}
    for row in manifest_rows:
        qid = str(row["question_id"])
        if qid in manifest_by_qid:
            raise ValueError(f"Duplicate question_id {qid!r} in manifest {manifest_path}")
        manifest_by_qid[qid] = row

    runs = _load_and_validate_runs(run_specs, manifest_by_qid=manifest_by_qid)
    run_names = [name for name, _ in run_specs]
    for m in core_methods:
        if m not in runs:
            raise ValueError(f"Core method {m!r} not found in --runs ({run_names})")
    if reference not in runs:
        raise ValueError(f"Reference method {reference!r} not found in --runs ({run_names})")

    qids = [str(r["question_id"]) for r in manifest_rows]
    total_q = len(qids)

    # Pairwise and resource summary across all questions.
    method_stats: dict[str, dict[str, Any]] = {}
    for name in run_names:
        rows = [runs[name][q] for q in qids]
        kept_vals = [int(r.get("kept_vis_tokens", 0)) for r in rows]
        kv_vals = [float(r.get("kv_mib", 0.0)) for r in rows]
        diff_pred = sum(1 for q in qids if runs[name][q]["pred"] != runs[reference][q]["pred"])
        ref_ok_m_bad = sum(
            1 for q in qids if runs[reference][q]["correct"] and not runs[name][q]["correct"]
        )
        ref_bad_m_ok = sum(
            1 for q in qids if not runs[reference][q]["correct"] and runs[name][q]["correct"]
        )
        method_stats[name] = {
            "correct": sum(int(r["correct"]) for r in rows),
            "total": total_q,
            "diff_pred_vs_ref": diff_pred,
            "ref_ok_method_bad": ref_ok_m_bad,
            "ref_bad_method_ok": ref_bad_m_ok,
            "kept_min": min(kept_vals) if kept_vals else 0,
            "kept_max": max(kept_vals) if kept_vals else 0,
            "kept_mean": float(sum(kept_vals) / len(kept_vals)) if kept_vals else 0.0,
            "kv_min": min(kv_vals) if kv_vals else 0.0,
            "kv_max": max(kv_vals) if kv_vals else 0.0,
            "kv_mean": float(sum(kv_vals) / len(kv_vals)) if kv_vals else 0.0,
        }

    disagreements: list[dict[str, Any]] = []
    task_total: Counter[str] = Counter()
    task_disagree: Counter[str] = Counter()
    task_p1: Counter[str] = Counter()
    task_p2: Counter[str] = Counter()
    priority_counts: Counter[str] = Counter()

    for qid in qids:
        m_item = manifest_by_qid[qid]
        task_type = str(m_item.get("task_type", "Unknown"))
        task_total[task_type] += 1

        core_preds = {runs[m][qid]["pred"] for m in core_methods}
        if len(core_preds) <= 1:
            continue

        task_disagree[task_type] += 1
        row_by_method = {name: runs[name][qid] for name in run_names}
        prio_rank, prio_tag = _classify_priority(row_by_method, core_methods, reference)
        priority_counts[prio_tag] += 1
        if prio_tag == "P1_Full_ok_Stream_bad":
            task_p1[task_type] += 1
        elif prio_tag == "P2_Full_ok_STC_bad":
            task_p2[task_type] += 1

        methods_payload: dict[str, dict[str, Any]] = {}
        for name in run_names:
            r = row_by_method[name]
            methods_payload[name] = {
                "pred": r["pred"],
                "correct": int(r["correct"]),
                "kept_vis_tokens": int(r.get("kept_vis_tokens", 0)),
                "kv_mib": round(float(r.get("kv_mib", 0.0)), 2),
                "option_entropy": r.get("option_entropy"),
                "logit_margin": _compute_logit_margin(r.get("option_logits")),
            }

        frame_paths = m_item.get("frame_paths") or []
        disagreements.append(
            {
                "question_id": qid,
                "video_id": str(m_item["video_id"]),
                "duration": str(m_item.get("duration", "")),
                "domain": str(m_item.get("domain", "")),
                "sub_category": str(m_item.get("sub_category", "")),
                "task_type": task_type,
                "num_frames": len(frame_paths),
                "question": str(m_item["question"]),
                "options": list(m_item["options"]),
                "answer": str(m_item["answer"]).strip().upper(),
                "priority_rank": prio_rank,
                "priority_tag": prio_tag,
                "methods": methods_payload,
                "evidence_frame_spans": [],
                "evidence_type": "",
                "notes": "",
            }
        )

    disagreements.sort(key=lambda x: (int(x["priority_rank"]), str(x["question_id"])))

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "disagreement_cases.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for case in disagreements:
            row_out = {k: v for k, v in case.items() if k != "priority_rank"}
            f.write(json.dumps(row_out, ensure_ascii=False) + "\n")

    md_lines: list[str] = [
        "# 128-Frame Same-`videos` Disagreement & Failure Diagnosis Cases",
        "",
        f"- Manifest: `{manifest_path}` (`{total_q}` questions)",
        f"- Core disagreement methods: `{', '.join(core_methods)}`",
        f"- Disagreement cases: **`{len(disagreements)} / {total_q}`**",
        f"- Priority breakdown: "
        + ", ".join(f"`{tag}`={priority_counts[tag]}" for tag in sorted(priority_counts)),
        "",
        "## Method Summary vs Reference (`" + reference + "`)",
        "",
        "| Method | Correct | Diff Pred vs Ref | Ref OK / M Bad | Ref Bad / M OK | Kept Vis Tokens (min..max, mean) | KV MiB (min..max, mean) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in run_names:
        st = method_stats[name]
        md_lines.append(
            f"| `{name}` | {st['correct']}/{st['total']} | {st['diff_pred_vs_ref']} | "
            f"{st['ref_ok_method_bad']} | {st['ref_bad_method_ok']} | "
            f"{st['kept_min']}..{st['kept_max']} ({st['kept_mean']:.1f}) | "
            f"{st['kv_min']:.2f}..{st['kv_max']:.2f} ({st['kv_mean']:.2f}) |"
        )

    md_lines.extend(
        [
            "",
            "## Disagreements by `task_type`",
            "",
            "| Task Type | Total | Disagreements | P1 (Full OK / Stream Bad) | P2 (Full OK / STC Bad) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for tt, tot in sorted(task_total.items(), key=lambda kv: (-task_disagree[kv[0]], -kv[1], kv[0])):
        md_lines.append(
            f"| {tt} | {tot} | {task_disagree[tt]} | {task_p1[tt]} | {task_p2[tt]} |"
        )

    header_methods = " | ".join(run_names)
    sep_methods = " | ".join("---:" for _ in run_names)
    md_lines.extend(
        [
            "",
            "## Disagreement Cases (Sorted by Priority)",
            "",
            "Legend: `✓` correct, `✗` wrong (shown as `Pred✓` or `Pred✗`). Annotate `evidence_frame_spans` (`[[start, end], ...]`, 0-indexed frames) in `disagreement_cases.jsonl`.",
            "",
            f"| Priority | QID | Video | Task Type | Ans | {header_methods} | Question |",
            f"|---|---|---|---|---|{sep_methods}|---|",
        ]
    )
    for c in disagreements:
        cells = []
        for name in run_names:
            m = c["methods"][name]
            mark = "✓" if m["correct"] else "✗"
            cells.append(f"{m['pred']}{mark}")
        q_snip = c["question"].replace("|", "/").replace("\n", " ")
        if len(q_snip) > 72:
            q_snip = q_snip[:69] + "..."
        md_lines.append(
            f"| `{c['priority_tag']}` | `{c['question_id']}` | `{c['video_id']}` | "
            f"{c['task_type']} | **{c['answer']}** | " + " | ".join(cells) + f" | {q_snip} |"
        )

    md_path = out_dir / "DISAGREEMENT_CASES.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    summary = {
        "total_questions": total_q,
        "disagreement_count": len(disagreements),
        "priority_counts": dict(priority_counts),
        "method_stats": method_stats,
        "task_type_counts": {
            tt: {
                "total": task_total[tt],
                "disagreements": task_disagree[tt],
                "p1": task_p1[tt],
                "p2": task_p2[tt],
            }
            for tt in sorted(task_total)
        },
        "out_jsonl": str(jsonl_path),
        "out_md": str(md_path),
    }
    return disagreements, summary


def _spans_to_tgrids(
    spans: Sequence[Sequence[int]],
    *,
    num_tgrids: int,
    temporal_patch_size: int = 2,
) -> list[int]:
    """Converts 0-indexed sampled frame spans ``[start, end]`` to unique t-grid indices."""
    tgrids: set[int] = set()
    step = max(1, int(temporal_patch_size))
    for span in spans:
        if len(span) != 2:
            raise ValueError(f"Expected [start_frame, end_frame], got {span!r}")
        f0, f1 = int(span[0]), int(span[1])
        if f1 < f0:
            f0, f1 = f1, f0
        t0 = max(0, f0 // step)
        t1 = min(max(0, num_tgrids - 1), f1 // step)
        for t in range(t0, t1 + 1):
            tgrids.add(t)
    return sorted(tgrids)


def score_failure_attribution(
    *,
    annotations_path: Path,
    run_specs: Sequence[tuple[str, Path]],
    reference: str = "Full",
    min_evidence_tokens: int = 1,
    temporal_patch_size: int = 2,
    out_dir: Path,
) -> dict[str, Any]:
    """Classifies compressed-method failures against annotated evidence frame spans."""
    ann_rows = _load_jsonl(annotations_path)
    ann_by_qid = {str(r["question_id"]): r for r in ann_rows}
    runs = _load_and_validate_runs(run_specs)
    run_names = [name for name, _ in run_specs]
    if reference not in runs:
        raise ValueError(f"Reference {reference!r} missing from --runs ({run_names})")

    categories = (
        "evidence_dropped",
        "evidence_vit_cached",
        "retained_still_wrong",
        "global_or_unannotated",
        "missing_retention_trace",
    )

    per_method: dict[str, dict[str, Any]] = {}
    detailed_cases: list[dict[str, Any]] = []

    for name in run_names:
        if name == reference:
            continue
        ref_ok_wrong_counts: Counter[str] = Counter()
        all_wrong_counts: Counter[str] = Counter()
        ref_ok_wrong_qids: dict[str, list[str]] = defaultdict(list)

        for qid, ann in ann_by_qid.items():
            if qid not in runs[name] or qid not in runs[reference]:
                continue
            r_ref = runs[reference][qid]
            r_m = runs[name][qid]
            if int(r_m["correct"]) == 1:
                continue

            is_ref_ok_m_bad = int(r_ref["correct"]) == 1
            spans = ann.get("evidence_frame_spans") or []
            ev_type = str(ann.get("evidence_type") or "").strip()

            if ev_type == "global_summary" or not spans:
                cat = "global_or_unannotated"
                ev_tgrids: list[int] = []
                kept_ev_tokens = None
                per_span_kept: list[int] = []
            else:
                kept_per_tgrid = r_m.get("kept_per_tgrid")
                if not isinstance(kept_per_tgrid, list) or len(kept_per_tgrid) == 0:
                    cat = "missing_retention_trace"
                    ev_tgrids = []
                    kept_ev_tokens = None
                    per_span_kept = []
                else:
                    ev_tgrids = _spans_to_tgrids(
                        spans,
                        num_tgrids=len(kept_per_tgrid),
                        temporal_patch_size=temporal_patch_size,
                    )
                    per_span_kept = [
                        sum(
                            int(kept_per_tgrid[t])
                            for t in _spans_to_tgrids(
                                [sp],
                                num_tgrids=len(kept_per_tgrid),
                                temporal_patch_size=temporal_patch_size,
                            )
                        )
                        for sp in spans
                    ]
                    kept_ev_tokens = sum(int(kept_per_tgrid[t]) for t in ev_tgrids)
                    enc_tgrids = r_m.get("vit_encoded_tgrids")
                    if any(k < int(min_evidence_tokens) for k in per_span_kept):
                        cat = "evidence_dropped"
                    elif (
                        isinstance(enc_tgrids, list)
                        and len(enc_tgrids) > 0
                        and any(t not in set(int(x) for x in enc_tgrids) for t in ev_tgrids)
                    ):
                        cat = "evidence_vit_cached"
                    else:
                        cat = "retained_still_wrong"

            all_wrong_counts[cat] += 1
            if is_ref_ok_m_bad:
                ref_ok_wrong_counts[cat] += 1
                ref_ok_wrong_qids[cat].append(qid)
                detailed_cases.append(
                    {
                        "method": name,
                        "question_id": qid,
                        "video_id": str(ann.get("video_id", r_m.get("video_id", ""))),
                        "category": cat,
                        "evidence_frame_spans": spans,
                        "evidence_tgrids": ev_tgrids,
                        "per_span_kept": per_span_kept,
                        "kept_evidence_tokens": kept_ev_tokens,
                        "kept_vis_tokens": int(r_m.get("kept_vis_tokens", 0)),
                        "pred": r_m["pred"],
                        "ref_pred": r_ref["pred"],
                        "answer": r_m["answer"],
                    }
                )

        per_method[name] = {
            "ref_ok_method_bad_total": sum(ref_ok_wrong_counts.values()),
            "ref_ok_method_bad_by_category": {c: ref_ok_wrong_counts[c] for c in categories},
            "all_wrong_in_annotations_total": sum(all_wrong_counts.values()),
            "all_wrong_by_category": {c: all_wrong_counts[c] for c in categories},
            "ref_ok_method_bad_qids": dict(ref_ok_wrong_qids),
        }

    report = {
        "annotations_path": str(annotations_path),
        "reference": reference,
        "min_evidence_tokens": int(min_evidence_tokens),
        "temporal_patch_size": int(temporal_patch_size),
        "num_annotated_cases": len(ann_by_qid),
        "methods": per_method,
        "cases": detailed_cases,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "failure_attribution.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Failure Attribution Summary",
        "",
        f"- Annotations: `{annotations_path}` (`{len(ann_by_qid)}` cases)",
        f"- Reference: `{reference}` | Min evidence tokens: `{min_evidence_tokens}`",
        "",
        "## `Reference=OK, Method=Bad` Breakdown",
        "",
        "| Method | Total | Evidence Dropped | Evidence ViT-Cached | Retained Still Wrong | Global/Unannotated | Missing Trace |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, st in per_method.items():
        c = st["ref_ok_method_bad_by_category"]
        md_lines.append(
            f"| `{name}` | {st['ref_ok_method_bad_total']} | {c['evidence_dropped']} | "
            f"{c['evidence_vit_cached']} | {c['retained_still_wrong']} | "
            f"{c['global_or_unannotated']} | {c['missing_retention_trace']} |"
        )

    md_lines.extend(
        [
            "",
            "> **Methodological Scope (#78/#79)**: `retained_still_wrong` only verifies every annotated span has `>= min_evidence_tokens` in its temporal grids (not spatial region coverage). `evidence_vit_cached` checks temporal overlap (`any(t not in vit_encoded_tgrids)`), which is not causal proof of caching error without a fixed-prune-index cache-off intervention.",
            "",
        ]
    )
    md_path = out_dir / "FAILURE_ATTRIBUTION.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="128f/512f disagreement extraction and failure attribution.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract disagreement cases into JSONL + Markdown.")
    p_ext.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_128F)
    p_ext.add_argument("--runs", type=str, default=None, help="Comma-separated NAME=PATH list.")
    p_ext.add_argument(
        "--core-methods",
        type=str,
        default=",".join(DEFAULT_CORE_METHODS),
        help="Comma-separated method names used to detect prediction disagreements.",
    )
    p_ext.add_argument("--reference", type=str, default="Full")
    p_ext.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR_128F)

    p_score = sub.add_parser("score", help="Score evidence retention vs wrong predictions.")
    p_score.add_argument("--annotations", type=Path, required=True)
    p_score.add_argument("--runs", type=str, required=True, help="Comma-separated NAME=PATH list.")
    p_score.add_argument("--reference", type=str, default="Full")
    p_score.add_argument("--min-evidence-tokens", type=int, default=1)
    p_score.add_argument("--temporal-patch-size", type=int, default=2)
    p_score.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR_128F)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.command == "extract":
        run_specs = parse_runs_arg(args.runs)
        core_methods = [m.strip() for m in args.core_methods.split(",") if m.strip()]
        _, summary = extract_disagreements(
            manifest_path=args.manifest,
            run_specs=run_specs,
            core_methods=core_methods,
            reference=args.reference,
            out_dir=args.out_dir,
        )
        print(
            f"[diagnose_failures] extracted {summary['disagreement_count']}/{summary['total_questions']} "
            f"disagreement cases -> {summary['out_jsonl']}"
        )
        return 0

    run_specs = parse_runs_arg(args.runs)
    report = score_failure_attribution(
        annotations_path=args.annotations,
        run_specs=run_specs,
        reference=args.reference,
        min_evidence_tokens=int(args.min_evidence_tokens),
        temporal_patch_size=int(args.temporal_patch_size),
        out_dir=args.out_dir,
    )
    print(f"[diagnose_failures] scored {report['num_annotated_cases']} cases -> {args.out_dir / 'FAILURE_ATTRIBUTION.md'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
