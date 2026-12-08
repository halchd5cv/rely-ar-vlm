"""CPU-only evidence-bounded failure decomposition on the 32 dev videos (96q, 512f).

Cross-joins archived predictions across Candidate (merge_only & hard_drop),
Uniform, FullVideoNative (512f), STC, deterministic VideoMemComp, and deterministic
FluxMem with Video-MME metadata to quantify verified error mechanisms without
speculating beyond observable evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.cloud_vlm import OPTION_LETTERS, _sanitize_json_value  # noqa: E402

ERROR_CATEGORIES = (
    "merge_pollution_verified",
    "selection_loss_full512_right",
    "selection_or_noise_other_compressed_right",
    "uncertain_all_wrong",
)

DEFAULT_PATHS = {
    "meta": REPO_ROOT / "research/results/visual_memory_pilot_archive/videomme_unseen_long32_128f.jsonl",
    "cand_merge": REPO_ROOT / "research/results/baselines_2026/spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl",
    "cand_hard": REPO_ROOT / "research/results/baselines_2026/spatial_selector_512f_cap1900/spatial2x2_cap1900/predictions.jsonl",
    "uniform": REPO_ROOT / "research/results/baselines_2026/spatial_selector_512f_cap1900/uniform_cap1900/predictions.jsonl",
    "full512": REPO_ROOT / "research/results/baselines_2026/native_videos_long32_512f/full_video_native/predictions.jsonl",
    "stc": REPO_ROOT / "research/results/baselines_2026/stage2_baselines_512f_cap1900/stc_gaussian_512f_cap1900/predictions.jsonl",
    "vmc": REPO_ROOT / "research/results/baselines_2026/det_96q_and_fa2_run37/vmc_512f_96q_det/predictions.jsonl",
    "flux": REPO_ROOT / "research/results/baselines_2026/det_96q_and_fa2_run37/flux_512f_96q_det/predictions.jsonl",
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"JSONL not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _index_by_key(rows: Sequence[dict[str, Any]], label: str) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        vid = str(row.get("video_id") or row.get("videoID") or "").strip()
        qid = str(row.get("question_id") or row.get("id") or "").strip()
        key = (vid, qid)
        if key in out:
            raise ValueError(f"Duplicate key {key} in {label}")
        out[key] = row
    return out


def compute_gt_margin(option_logits: dict[str, Any] | None, answer: str) -> float | None:
    """Computes ``logit(answer) - max(logit(other options))``."""
    if not isinstance(option_logits, dict) or answer not in option_logits or option_logits[answer] is None:
        return None
    gt = float(option_logits[answer])
    others = [float(option_logits[l]) for l in OPTION_LETTERS if l != answer and option_logits.get(l) is not None]
    if not others:
        return None
    return float(gt - max(others))


def classify_candidate_error(
    *,
    cand_merge_correct: bool,
    cand_hard_correct: bool,
    full512_correct: bool,
    uniform_correct: bool,
    stc_correct: bool,
    vmc_correct: bool,
    flux_correct: bool,
) -> str:
    """Classifies a Candidate (merge_only) outcome using strictly observable method evidence."""
    if cand_merge_correct:
        return "correct"
    if cand_hard_correct:
        return "merge_pollution_verified"
    if full512_correct:
        return "selection_loss_full512_right"
    if uniform_correct or stc_correct or vmc_correct or flux_correct:
        return "selection_or_noise_other_compressed_right"
    return "uncertain_all_wrong"


def analyze_dev32_files(paths: dict[str, Path]) -> dict[str, Any]:
    """Runs complete failure decomposition across all aligned dev32 methods."""
    indexed = {name: _index_by_key(_load_jsonl(path), name) for name, path in paths.items()}
    base_keys = sorted(indexed["cand_merge"].keys())
    if not base_keys:
        raise ValueError("No questions in cand_merge")
    for name, m in indexed.items():
        if sorted(m.keys()) != base_keys:
            raise ValueError(f"Key mismatch between cand_merge and {name}")

    method_keys = ("cand_merge", "cand_hard", "uniform", "full512", "stc", "vmc", "flux")
    method_correct = {m: 0 for m in method_keys}
    partition_counts = {
        "all_four_correct": 0,
        "cand_wrong_some_baseline_right": 0,
        "cand_right_some_baseline_wrong": 0,
        "all_four_wrong": 0,
    }
    error_counts = {cat: 0 for cat in ERROR_CATEGORIES}
    merge_gain_verified = 0

    by_task: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, **{m: 0 for m in method_keys}, **{c: 0 for c in ERROR_CATEGORIES}, "merge_gain": 0}
    )
    by_domain: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, **{m: 0 for m in method_keys}, **{c: 0 for c in ERROR_CATEGORIES}}
    )
    by_video: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "n": 0,
            "domain": "",
            **{m: 0 for m in method_keys},
            "cand_wrong_some_baseline_right": 0,
            **{c: 0 for c in ERROR_CATEGORIES},
        }
    )

    cand_error_items: list[dict[str, Any]] = []

    for key in base_keys:
        vid, qid = key
        meta = indexed["meta"][key]
        domain = str(meta.get("domain", "unknown"))
        task_type = str(meta.get("task_type", "unknown"))
        answer = str(meta.get("answer", "")).strip().upper()

        ok = {m: bool(int(indexed[m][key]["correct"])) for m in method_keys}
        for m in method_keys:
            if ok[m]:
                method_correct[m] += 1

        # Partition Candidate (merge_only) vs {STC, VideoMemComp, FluxMem}
        base_any = ok["stc"] or ok["vmc"] or ok["flux"]
        base_all = ok["stc"] and ok["vmc"] and ok["flux"]
        if ok["cand_merge"] and base_all:
            partition_counts["all_four_correct"] += 1
        elif (not ok["cand_merge"]) and base_any:
            partition_counts["cand_wrong_some_baseline_right"] += 1
        elif ok["cand_merge"] and (not base_all):
            partition_counts["cand_right_some_baseline_wrong"] += 1
        else:
            partition_counts["all_four_wrong"] += 1

        err_cat = classify_candidate_error(
            cand_merge_correct=ok["cand_merge"],
            cand_hard_correct=ok["cand_hard"],
            full512_correct=ok["full512"],
            uniform_correct=ok["uniform"],
            stc_correct=ok["stc"],
            vmc_correct=ok["vmc"],
            flux_correct=ok["flux"],
        )
        is_merge_gain = (not ok["cand_hard"]) and ok["cand_merge"]
        if is_merge_gain:
            merge_gain_verified += 1
        if err_cat != "correct":
            error_counts[err_cat] += 1

        t_bucket = by_task[task_type]
        t_bucket["n"] += 1
        for m in method_keys:
            t_bucket[m] += int(ok[m])
        if err_cat != "correct":
            t_bucket[err_cat] += 1
        if is_merge_gain:
            t_bucket["merge_gain"] += 1

        d_bucket = by_domain[domain]
        d_bucket["n"] += 1
        for m in method_keys:
            d_bucket[m] += int(ok[m])
        if err_cat != "correct":
            d_bucket[err_cat] += 1

        v_bucket = by_video[vid]
        v_bucket["n"] += 1
        v_bucket["domain"] = domain
        for m in method_keys:
            v_bucket[m] += int(ok[m])
        if (not ok["cand_merge"]) and base_any:
            v_bucket["cand_wrong_some_baseline_right"] += 1
        if err_cat != "correct":
            v_bucket[err_cat] += 1

        if err_cat != "correct":
            cm_row = indexed["cand_merge"][key]
            right_methods = [m for m in ("cand_hard", "full512", "uniform", "stc", "vmc", "flux") if ok[m]]
            cand_error_items.append(
                {
                    "video_id": vid,
                    "question_id": qid,
                    "domain": domain,
                    "task_type": task_type,
                    "error_category": err_cat,
                    "answer": answer,
                    "cand_pred": str(cm_row.get("pred")),
                    "cand_gt_margin": compute_gt_margin(cm_row.get("option_logits"), answer),
                    "cand_entropy": cm_row.get("option_entropy"),
                    "right_methods": right_methods,
                    "question": str(meta.get("question", "")).strip(),
                }
            )

    n_q = len(base_keys)
    n_v = len(by_video)
    return {
        "num_questions": n_q,
        "num_videos": n_v,
        "method_correct": method_correct,
        "method_acc": {m: float(c / n_q) for m, c in method_correct.items()},
        "four_method_partition": partition_counts,
        "candidate_error_count": sum(error_counts.values()),
        "candidate_error_taxonomy": error_counts,
        "merge_gain_verified": int(merge_gain_verified),
        "merge_net_effect": int(merge_gain_verified - error_counts["merge_pollution_verified"]),
        "by_task_type": dict(sorted(by_task.items())),
        "by_domain": dict(sorted(by_domain.items())),
        "by_video": [
            {"video_id": vid, **vals}
            for vid, vals in sorted(
                by_video.items(),
                key=lambda kv: (-kv[1]["cand_wrong_some_baseline_right"], kv[0]),
            )
        ],
        "candidate_error_items": cand_error_items,
    }


def render_failure_markdown(report: dict[str, Any]) -> str:
    """Renders the dev32 failure decomposition summary as Markdown."""
    n_q = report["num_questions"]
    mc = report["method_correct"]
    part = report["four_method_partition"]
    err = report["candidate_error_taxonomy"]
    n_err = report["candidate_error_count"]

    lines = [
        "# Dev32 (96q, 512f) Evidence-Bounded Failure Decomposition",
        "",
        f"- Scope: `{report['num_videos']} dev videos / {n_q} questions` (zero Run 39 blind data used)",
        "",
        "## 1. Method Correctness Overview (Same 96q Dev Set)",
        "",
        "| Method | Correct / 96 | Acc |",
        "|---|---:|---:|",
    ]
    labels = {
        "cand_merge": "Candidate (merge_only, cap1900)",
        "cand_hard": "Candidate (hard_drop, cap1900)",
        "uniform": "Uniform (cap1900)",
        "full512": "FullVideoNative (512f uncompressed)",
        "stc": "STC (gaussian, cap1900)",
        "vmc": "VideoMemComp (kv1750, det)",
        "flux": "FluxMem (2,4,0.32, det)",
    }
    for m, lbl in labels.items():
        lines.append(f"| `{lbl}` | `{mc[m]} / {n_q}` | `{report['method_acc'][m]:.1%}` |")

    lines.extend(
        [
            "",
            "## 2. Candidate vs {STC, VideoMemComp, FluxMem} Disagreement Partition",
            "",
            f"- `all_four_correct`: `{part['all_four_correct']} / {n_q}`",
            f"- `cand_wrong_some_baseline_right`: `{part['cand_wrong_some_baseline_right']} / {n_q}`",
            f"- `cand_right_some_baseline_wrong`: `{part['cand_right_some_baseline_wrong']} / {n_q}`",
            f"- `all_four_wrong`: `{part['all_four_wrong']} / {n_q}`",
            "",
            f"## 3. Candidate Error Taxonomy (`{n_err}` wrong questions, Strictly Observable Evidence)",
            "",
            "| Error Category | Count | Share of Errors | Verifiable Evidence Meaning |",
            "|---|---:|---:|---|",
            f"| `merge_pollution_verified` | `{err['merge_pollution_verified']}` | `{err['merge_pollution_verified'] / max(1, n_err):.1%}` | `hard_drop` right, `merge_only` wrong (same selected indices) |",
            f"| `selection_loss_full512_right` | `{err['selection_loss_full512_right']}` | `{err['selection_loss_full512_right'] / max(1, n_err):.1%}` | `hard_drop` & `merge_only` wrong, uncompressed `FullVideoNative(512f)` right |",
            f"| `selection_or_noise_other_compressed_right` | `{err['selection_or_noise_other_compressed_right']}` | `{err['selection_or_noise_other_compressed_right'] / max(1, n_err):.1%}` | `FullVideoNative(512f)` & Candidate wrong, >=1 compressed baseline right |",
            f"| `uncertain_all_wrong` | `{err['uncertain_all_wrong']}` | `{err['uncertain_all_wrong'] / max(1, n_err):.1%}` | All 512f methods wrong (unverified without frame-level labels) |",
            "",
            f"- Verified merge gains (`hard_drop` wrong -> `merge_only` right): `{report['merge_gain_verified']}` | "
            f"Verified merge pollutions: `{err['merge_pollution_verified']}` | Net merge effect: `{report['merge_net_effect']:+d}`",
            "",
            "## 4. Breakdown by `task_type`",
            "",
            "| Task Type | N | Cand | Hard | Full512 | STC | VMC | Flux | MergePoll | SelLoss(F512) | OtherComp | Uncertain |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ttype, tv in report["by_task_type"].items():
        lines.append(
            f"| `{ttype}` | `{tv['n']}` | `{tv['cand_merge']}` | `{tv['cand_hard']}` | `{tv['full512']}` | "
            f"`{tv['stc']}` | `{tv['vmc']}` | `{tv['flux']}` | `{tv['merge_pollution_verified']}` | "
            f"`{tv['selection_loss_full512_right']}` | `{tv['selection_or_noise_other_compressed_right']}` | `{tv['uncertain_all_wrong']}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Top Videos with `cand_wrong_some_baseline_right`",
            "",
            "| Video ID | Domain | N | Cand | STC | VMC | Flux | CandWrong/BaseRight | Error Breakdown |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for v in report["by_video"][:12]:
        if v["cand_wrong_some_baseline_right"] == 0:
            continue
        eb = (
            f"MP={v['merge_pollution_verified']}, SL={v['selection_loss_full512_right']}, "
            f"OC={v['selection_or_noise_other_compressed_right']}, U={v['uncertain_all_wrong']}"
        )
        lines.append(
            f"| `{v['video_id']}` | `{v['domain']}` | `{v['n']}` | `{v['cand_merge']}` | "
            f"`{v['stc']}` | `{v['vmc']}` | `{v['flux']}` | `{v['cand_wrong_some_baseline_right']}` | `{eb}` |"
        )

    lines.extend(
        [
            "",
            "## 6. Recoverable Candidate Error Cases (`merge_pollution` / `selection_loss` / `other_compressed_right`)",
            "",
            "| QID | Task Type | Error Category | Right Methods | GT Margin | Question |",
            "|---|---|---|---|---:|---|",
        ]
    )
    for item in report["candidate_error_items"]:
        if item["error_category"] == "uncertain_all_wrong":
            continue
        margin_str = f"{item['cand_gt_margin']:+.3f}" if item["cand_gt_margin"] is not None else "-"
        q_short = item["question"].replace("|", "\\|")[:72]
        lines.append(
            f"| `{item['video_id']}/{item['question_id']}` | `{item['task_type']}` | `{item['error_category']}` | "
            f"`{','.join(item['right_methods'])}` | `{margin_str}` | {q_short} |"
        )

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decompose dev32 (96q, 512f) failure mechanisms")
    parser.add_argument("--meta", type=Path, default=DEFAULT_PATHS["meta"])
    parser.add_argument("--cand-merge", type=Path, default=DEFAULT_PATHS["cand_merge"])
    parser.add_argument("--cand-hard", type=Path, default=DEFAULT_PATHS["cand_hard"])
    parser.add_argument("--uniform", type=Path, default=DEFAULT_PATHS["uniform"])
    parser.add_argument("--full512", type=Path, default=DEFAULT_PATHS["full512"])
    parser.add_argument("--stc", type=Path, default=DEFAULT_PATHS["stc"])
    parser.add_argument("--vmc", type=Path, default=DEFAULT_PATHS["vmc"])
    parser.add_argument("--flux", type=Path, default=DEFAULT_PATHS["flux"])
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = {
        "meta": args.meta,
        "cand_merge": args.cand_merge,
        "cand_hard": args.cand_hard,
        "uniform": args.uniform,
        "full512": args.full512,
        "stc": args.stc,
        "vmc": args.vmc,
        "flux": args.flux,
    }
    report = analyze_dev32_files(paths)
    md = render_failure_markdown(report)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "failure_summary.json").write_text(
        json.dumps(_sanitize_json_value(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "FAILURE_DECOMPOSITION.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
