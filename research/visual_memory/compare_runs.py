"""Reproducible cross-file paired statistical comparison for visual memory predictions.

Joins per-question prediction JSONL files strictly by ``(video_id, question_id)``
at a specified ``budget_ratio``, asserts identical question sets and ground-truth
answers across files, and outputs video-grouped Bootstrap 95% CIs, cluster sign-flip
permutation p-values, and exact two-sided McNemar tests.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.metrics import (  # noqa: E402
    exact_mcnemar_pvalue,
    grouped_paired_bootstrap,
)


def _parse_spec(spec: str) -> tuple[Path, str]:
    """Splits ``path:method`` from the right so Windows drive colons stay intact."""
    if ":" not in spec:
        raise ValueError(f"Expected FILE:METHOD specification, got {spec!r}")
    file_part, method_part = spec.rsplit(":", 1)
    if not file_part.strip() or not method_part.strip():
        raise ValueError(f"Invalid FILE:METHOD specification: {spec!r}")
    return Path(file_part.strip()), method_part.strip()


def _parse_spec_with_budget(spec: str) -> tuple[Path, str, float | None]:
    """Splits ``FILE:METHOD[@BUDGET]`` from the right so Windows drive colons stay intact."""
    path, method_part = _parse_spec(spec)
    if "@" in method_part:
        method_name, budget_str = method_part.rsplit("@", 1)
        if not method_name.strip() or not budget_str.strip():
            raise ValueError(f"Invalid FILE:METHOD@BUDGET specification: {spec!r}")
        return path, method_name.strip(), float(budget_str.strip())
    return path, method_part, None


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Applies step-down Holm-Bonferroni family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, max(0.0, p_val) * float(m - rank))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = float(running_max)
    return adjusted


def load_method_predictions(
    path: Path,
    method: str,
    budget_ratio: float,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Loads predictions for ``(method, budget_ratio)`` keyed by ``(video_id, question_id)``."""
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file not found: {path}")

    if not 0 < budget_ratio <= 1:
        raise ValueError(f"Invalid requested budget: {budget_ratio}")
    records: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("method") != method:
                continue
            if float(row.get("budget_ratio", -1.0)) != budget_ratio:
                continue
            vid = str(row.get("video_id", "")).strip()
            qid = str(row.get("question_id", "")).strip()
            if not vid or not qid:
                raise ValueError(f"Missing video_id/question_id at {path}:{line_no}")
            key = (vid, qid)
            if key in records:
                raise ValueError(
                    f"Duplicate (video_id={vid!r}, question_id={qid!r}) for {method}@{budget_ratio} in {path}"
                )
            answer = str(row.get("answer", "")).strip().upper()
            pred = str(row.get("pred", "")).strip().upper()
            invalid = row.get("non_finite_logits", False)
            letters = ("A", "B", "C", "D")
            if answer not in letters or not isinstance(invalid, bool):
                raise ValueError(f"Invalid answer or non_finite_logits at {key} in {path}")
            if pred not in letters and not (invalid and pred == "INVALID"):
                raise ValueError(f"Missing or invalid prediction at {key} in {path}")
            correct = int(not invalid and pred == answer)
            if row.get("correct") != correct:
                raise ValueError(f"Incorrect stored score at {key} in {path}: expected {correct}")
            records[key] = dict(row, correct=correct)

    if not records:
        raise ValueError(f"No rows found for method={method!r} at budget_ratio={budget_ratio} in {path}")
    return records


def compare_prediction_files(
    primary_path: Path,
    primary_method: str,
    baseline_specs: Sequence[tuple[Path, str] | tuple[Path, str, float | None]],
    *,
    budget_ratio: float = 0.20,
    primary_budget: float | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compares a primary method against baselines across prediction files with strict key/answer checks."""
    eff_primary_budget = float(budget_ratio) if primary_budget is None else float(primary_budget)
    primary_map = load_method_predictions(primary_path, primary_method, eff_primary_budget)
    sorted_keys = sorted(primary_map.keys())
    primary_key_set = set(sorted_keys)
    group_ids = [k[0] for k in sorted_keys]
    primary_scores = [float(primary_map[k]["correct"]) for k in sorted_keys]
    primary_answers = {k: str(primary_map[k]["answer"]).strip().upper() for k in sorted_keys}

    comparisons: dict[str, dict[str, Any]] = {}
    pending_rows: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []

    for spec_item in baseline_specs:
        if len(spec_item) == 3:
            base_path, base_method, base_budget_opt = spec_item
        else:
            base_path, base_method = spec_item
            base_budget_opt = None
        eff_base_budget = float(budget_ratio) if base_budget_opt is None else float(base_budget_opt)
        base_map = load_method_predictions(base_path, base_method, eff_base_budget)
        base_key_set = set(base_map.keys())
        if base_key_set != primary_key_set:
            missing = len(primary_key_set - base_key_set)
            extra = len(base_key_set - primary_key_set)
            raise ValueError(
                f"Question key mismatch for {base_method} in {base_path}: "
                f"missing={missing}, extra={extra}"
            )

        for k in sorted_keys:
            base_ans = str(base_map[k]["answer"]).strip().upper()
            if base_ans != primary_answers[k]:
                raise ValueError(
                    f"Ground-truth answer mismatch at {k}: "
                    f"{primary_method}={primary_answers[k]!r} vs {base_method}={base_ans!r}"
                )

        base_scores = [float(base_map[k]["correct"]) for k in sorted_keys]
        bs = grouped_paired_bootstrap(group_ids, primary_scores, base_scores, n_boot=n_boot, seed=seed)
        mc = exact_mcnemar_pvalue([x > 0.5 for x in primary_scores], [x > 0.5 for x in base_scores])
        comp_key = f"{primary_method}_vs_{base_method}"
        entry = {
            "baseline_file": str(base_path),
            "baseline_method": base_method,
            "baseline_budget": eff_base_budget,
            "primary_correct": int(sum(x > 0.5 for x in primary_scores)),
            "baseline_correct": int(sum(x > 0.5 for x in base_scores)),
            "bootstrap": bs,
            "mcnemar": mc,
        }
        base_label = f"`{base_method}`" if eff_base_budget == eff_primary_budget else f"`{base_method}` @ {eff_base_budget:g}"
        pending_rows.append((comp_key, base_label, entry, bs))

    holm_pvals = holm_bonferroni_adjust([row[3]["p_value"] for row in pending_rows])
    md_lines = [
        f"| Comparison (`{primary_method}` @ {eff_primary_budget:g}) | Mean ΔAcc | 95% Bootstrap CI | Perm. p | Holm p | McNemar (`n10/n01`, p) |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for (comp_key, base_label, entry, bs), p_holm in zip(pending_rows, holm_pvals):
        entry["perm_p_holm"] = float(p_holm)
        comparisons[comp_key] = entry
        mc = entry["mcnemar"]
        md_lines.append(
            f"| vs {base_label} | {bs['mean_delta']:+.3f} | "
            f"[{bs['ci_low']:+.3f}, {bs['ci_high']:+.3f}] | {bs['p_value']:.4f} | "
            f"{p_holm:.4f} | {int(mc['n10_a_only'])} / {int(mc['n01_b_only'])}, p={mc['p_value']:.4f} |"
        )

    return {
        "primary_file": str(primary_path),
        "primary_method": primary_method,
        "budget_ratio": eff_primary_budget,
        "primary_budget": eff_primary_budget,
        "num_questions": len(sorted_keys),
        "num_videos": len(set(group_ids)),
        "primary_correct": int(sum(x > 0.5 for x in primary_scores)),
        "comparisons": comparisons,
        "markdown": "\n".join(md_lines),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-file paired comparison for visual memory runs")
    parser.add_argument("--primary", required=True, help="Primary FILE:METHOD[@BUDGET] spec")
    parser.add_argument(
        "--baselines",
        required=True,
        help="Comma-separated FILE:METHOD[@BUDGET] specs to compare against",
    )
    parser.add_argument("--budget-ratio", type=float, default=0.20)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    primary_path, primary_method, primary_budget = _parse_spec_with_budget(args.primary)
    baseline_specs = [_parse_spec_with_budget(tok) for tok in args.baselines.split(",") if tok.strip()]
    if not baseline_specs:
        raise ValueError("--baselines must contain at least one FILE:METHOD spec")

    report = compare_prediction_files(
        primary_path=primary_path,
        primary_method=primary_method,
        baseline_specs=baseline_specs,
        budget_ratio=float(args.budget_ratio),
        primary_budget=primary_budget,
        n_boot=int(args.n_boot),
        seed=int(args.seed),
    )
    print(report["markdown"])
    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
