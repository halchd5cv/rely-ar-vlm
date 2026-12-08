"""Aggregates multi-round interleaved timing runs (collect_profile=False) across methods."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.cloud_vlm import OPTION_LETTERS, _sanitize_json_value  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Predictions JSONL not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_summary_meta(pred_path: Path) -> dict[str, Any]:
    summary_path = pred_path.parent / "summary.json"
    if not summary_path.is_file():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _index_by_key(rows: Sequence[dict[str, Any]], label: str) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row["video_id"]), str(row["question_id"]))
        if key in out:
            raise ValueError(f"Duplicate key {key} in {label}")
        out[key] = row
    return out


def _distribution_stats(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "median": 0.0, "iqr": 0.0, "min": 0.0, "max": 0.0}
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def summarize_interleaved_arms(arm_specs: Sequence[tuple[str, Sequence[Path]]]) -> dict[str, Any]:
    """Computes per-item across-round median latency distributions and inter-round consistency."""
    if not arm_specs:
        raise ValueError("arm_specs must not be empty")

    arms_out: list[dict[str, Any]] = []
    for label, round_paths in arm_specs:
        if not round_paths:
            raise ValueError(f"Arm {label!r} has no round files")

        round_maps: list[dict[tuple[str, str], dict[str, Any]]] = []
        round_forward_medians: list[float] = []
        profile_warnings: list[str] = []

        for r_idx, r_path in enumerate(round_paths, start=1):
            rows = _load_jsonl(r_path)
            if not rows:
                raise ValueError(f"Empty predictions in {r_path}")
            rmap = _index_by_key(rows, f"{label}:r{r_idx}")
            round_maps.append(rmap)
            round_forward_medians.append(float(np.median([float(r.get("forward_ms", 0.0)) for r in rows])))

            meta = _load_summary_meta(r_path)
            if meta.get("collect_profile") is True:
                profile_warnings.append(f"round_{r_idx}: collect_profile=True in {r_path.parent.name}")

        base_keys = sorted(round_maps[0].keys())
        for r_idx, rmap in enumerate(round_maps[1:], start=2):
            if sorted(rmap.keys()) != base_keys:
                raise ValueError(f"Question key mismatch in {label} round {r_idx}")

        per_q_fwd_med: list[float] = []
        per_q_wall_med: list[float] = []
        per_q_prep_med: list[float] = []
        all_peak_gpu: list[float] = []
        all_kv_mib: list[float] = []
        inter_round_pred_flips = 0
        inter_round_max_logit_diff = 0.0

        for key in base_keys:
            q_rows = [rm[key] for rm in round_maps]
            per_q_fwd_med.append(float(np.median([float(r.get("forward_ms", 0.0)) for r in q_rows])))
            per_q_wall_med.append(float(np.median([float(r.get("wall_ms", 0.0)) for r in q_rows])))
            per_q_prep_med.append(float(np.median([float(r.get("prep_ms", 0.0)) for r in q_rows])))
            all_peak_gpu.extend(float(r.get("peak_gpu_mib", 0.0)) for r in q_rows)
            all_kv_mib.extend(float(r.get("kv_mib", 0.0)) for r in q_rows)

            preds = {str(r.get("pred")) for r in q_rows}
            if len(preds) > 1:
                inter_round_pred_flips += 1

            for letter in OPTION_LETTERS:
                vals = []
                for r in q_rows:
                    ol = r.get("option_logits") or {}
                    if letter in ol and ol[letter] is not None:
                        vals.append(float(ol[letter]))
                if len(vals) >= 2:
                    inter_round_max_logit_diff = max(inter_round_max_logit_diff, max(vals) - min(vals))

        first_rows = list(round_maps[0].values())
        correct_r1 = sum(int(r.get("correct", 0)) for r in first_rows)
        arms_out.append(
            {
                "label": str(label),
                "num_rounds": len(round_paths),
                "num_questions": len(base_keys),
                "num_videos": len({k[0] for k in base_keys}),
                "correct_r1": int(correct_r1),
                "clean_timing": len(profile_warnings) == 0,
                "profile_warnings": profile_warnings,
                "forward_ms": _distribution_stats(per_q_fwd_med),
                "wall_ms": _distribution_stats(per_q_wall_med),
                "prep_ms": _distribution_stats(per_q_prep_med),
                "round_forward_medians_ms": round_forward_medians,
                "peak_gpu_mib_max": float(max(all_peak_gpu)) if all_peak_gpu else 0.0,
                "kv_mib_mean": float(np.mean(all_kv_mib)) if all_kv_mib else 0.0,
                "kv_mib_max": float(np.max(all_kv_mib)) if all_kv_mib else 0.0,
                "inter_round_pred_flips": int(inter_round_pred_flips),
                "inter_round_max_logit_diff": float(inter_round_max_logit_diff),
            }
        )

    return {"arms": arms_out}


def render_timing_markdown(report: dict[str, Any]) -> str:
    """Renders multi-round interleaved timing summary as Markdown."""
    lines = [
        "# Interleaved Timing Report (No Profiler Overhead)",
        "",
        "Per-question metrics use across-round medians before aggregating across questions (median / IQR / min–max).",
        "",
        "| Arm | Rounds | Q / V | Clean | Forward med (IQR) [min–max] ms | Wall med (IQR) [min–max] ms | Peak GPU (MiB) | KV mean/max (MiB) | Round Flips | Max |ΔLogit| |",
        "|---|---:|---:|---|---|---|---|---|---:|---:|",
    ]
    for a in report["arms"]:
        f = a["forward_ms"]
        w = a["wall_ms"]
        fwd_str = f"{f['median']:.1f} ({f['iqr']:.1f}) [{f['min']:.1f}–{f['max']:.1f}]"
        wall_str = f"{w['median']:.1f} ({w['iqr']:.1f}) [{w['min']:.1f}–{w['max']:.1f}]"
        kv_str = f"{a['kv_mib_mean']:.2f} / {a['kv_mib_max']:.2f}"
        clean_str = "YES" if a["clean_timing"] else "WARN"
        lines.append(
            f"| `{a['label']}` | `{a['num_rounds']}` | `{a['num_questions']}/{a['num_videos']}` | `{clean_str}` | "
            f"`{fwd_str}` | `{wall_str}` | `{a['peak_gpu_mib_max']:.1f}` | `{kv_str}` | "
            f"`{a['inter_round_pred_flips']}` | `{a['inter_round_max_logit_diff']:.6f}` |"
        )

    warnings = [w for a in report["arms"] for w in a.get("profile_warnings") or []]
    if warnings:
        lines.extend(["", "## Warnings", ""])
        for w in warnings:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n"


def _parse_arm_spec(spec: str) -> tuple[str, list[Path]]:
    if "=" not in spec:
        raise ValueError(f"Expected LABEL=PATH1,PATH2,..., got {spec!r}")
    label, paths_str = spec.split("=", 1)
    label = label.strip()
    paths = [Path(p.strip()) for p in paths_str.split(",") if p.strip()]
    if not label or not paths:
        raise ValueError(f"Invalid --arm spec: {spec!r}")
    return label, paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize multi-round interleaved timing runs")
    parser.add_argument("--arm", action="append", required=True, help="LABEL=ROUND1_JSONL,ROUND2_JSONL,...")
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    arm_specs = [_parse_arm_spec(s) for s in args.arm]
    report = summarize_interleaved_arms(arm_specs)
    md = render_timing_markdown(report)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "timing_summary.json").write_text(
        json.dumps(_sanitize_json_value(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "TIMING_REPORT.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
