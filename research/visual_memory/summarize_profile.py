"""Aggregates module-level timing profiles, observed KV high-watermarks, and parity checks."""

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
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _select_or_compress_ms(row: dict[str, Any]) -> float:
    if "select_ms" in row:
        return float(row["select_ms"])
    if "prune_ms" in row:
        return float(row["prune_ms"])
    if "compress_ms" in row:
        return float(row["compress_ms"])
    if "stage1_ms" in row or "kv_compress_ms" in row:
        return float(row.get("stage1_ms", 0.0)) + float(row.get("kv_compress_ms", 0.0))
    return 0.0


def _stat_pair(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "median": float(np.median(arr))}


def _index_by_key(rows: Sequence[dict[str, Any]], label: str) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row["video_id"]), str(row["question_id"]))
        if key in out:
            raise ValueError(f"Duplicate key {key} in {label}")
        out[key] = row
    return out


def summarize_profile_arms(
    arm_specs: Sequence[tuple[str, Path]],
    ref_specs: Sequence[tuple[str, Path]] = (),
) -> dict[str, Any]:
    """Summarizes module timings, boundary-observed KV high-watermarks, and parity."""
    if not arm_specs:
        raise ValueError("arm_specs must not be empty")

    ref_by_label: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for label, ref_path in ref_specs:
        ref_by_label[str(label)] = _index_by_key(_load_jsonl(ref_path), f"ref:{label}")

    arms_out: list[dict[str, Any]] = []
    for label, pred_path in arm_specs:
        rows = _load_jsonl(pred_path)
        if not rows:
            raise ValueError(f"Empty predictions in {pred_path}")

        summary_path = pred_path.parent / "summary.json"
        summary_meta = (
            json.loads(summary_path.read_text(encoding="utf-8"))
            if summary_path.is_file()
            else {}
        )

        prep_vals = [float(r.get("prep_ms", 0.0)) for r in rows]
        vit_vals = [float(r.get("vit_ms", 0.0)) for r in rows]
        sel_comp_vals = [_select_or_compress_ms(r) for r in rows]
        merge_vals = [float(r.get("merge_ms", 0.0)) for r in rows]
        prefill_vals = [float(r.get("prefill_ms", 0.0)) for r in rows]
        fwd_vals = [float(r.get("forward_ms", 0.0)) for r in rows]
        wall_vals = [float(r.get("wall_ms", 0.0)) for r in rows]

        kv_vals = [float(r["kv_mib"]) for r in rows]
        obs_kv_vals = [float(r["observed_peak_kv_mib"]) for r in rows if r.get("observed_peak_kv_mib") is not None]
        final_layer_vals = [
            int(r["final_max_layer_kv_len"])
            if r.get("final_max_layer_kv_len") is not None
            else int(r["max_layer_kv_len"])
            for r in rows
            if r.get("final_max_layer_kv_len") is not None or r.get("max_layer_kv_len") is not None
        ]
        obs_layer_vals = [
            int(r["observed_peak_max_layer_kv_len"])
            for r in rows
            if r.get("observed_peak_max_layer_kv_len") is not None
        ]
        obs_stages = sorted({str(r["observed_peak_kv_stage"]) for r in rows if r.get("observed_peak_kv_stage") is not None})
        peak_gpu_vals = [float(r.get("peak_gpu_mib", 0.0)) for r in rows]

        parity_checked = None
        parity_max_logit_diff = None
        parity_pred_flips = None
        if str(label) in ref_by_label:
            ref_map = ref_by_label[str(label)]
            arm_map = _index_by_key(rows, f"arm:{label}")
            missing = [k for k in arm_map if k not in ref_map]
            if missing:
                raise ValueError(f"Reference for {label} missing {len(missing)} keys: {missing[:5]}")
            max_diff = 0.0
            flips = 0
            for k, r in arm_map.items():
                ref_r = ref_map[k]
                if str(r.get("pred")) != str(ref_r.get("pred")):
                    flips += 1
                r_logits = r.get("option_logits") or {}
                ref_logits = ref_r.get("option_logits") or {}
                for letter in OPTION_LETTERS:
                    if letter in r_logits and letter in ref_logits:
                        max_diff = max(max_diff, abs(float(r_logits[letter]) - float(ref_logits[letter])))
            parity_checked = len(arm_map)
            parity_max_logit_diff = float(max_diff)
            parity_pred_flips = int(flips)

        arms_out.append(
            {
                "label": str(label),
                "predictions_path": str(pred_path),
                "num_questions": len(rows),
                "num_videos": len({str(r["video_id"]) for r in rows}),
                "non_finite_count": int(sum(1 for r in rows if r.get("non_finite_logits"))),
                "collect_profile": summary_meta.get("collect_profile"),
                "warmup_items": summary_meta.get("warmup_items"),
                "attn_impl": summary_meta.get("attn_impl"),
                "audit_timing_scope": summary_meta.get("audit_timing_scope"),
                "torch_version": summary_meta.get("torch_version"),
                "transformers_version": summary_meta.get("transformers_version"),
                "prep_ms": _stat_pair(prep_vals),
                "vit_ms": _stat_pair(vit_vals),
                "select_or_compress_ms": _stat_pair(sel_comp_vals),
                "merge_ms": _stat_pair(merge_vals),
                "prefill_ms": _stat_pair(prefill_vals),
                "forward_ms": _stat_pair(fwd_vals),
                "wall_ms": _stat_pair(wall_vals),
                "final_kv_mib_mean": float(np.mean(kv_vals)),
                "final_kv_mib_max": float(np.max(kv_vals)),
                "observed_peak_kv_mib_mean": float(np.mean(obs_kv_vals)) if obs_kv_vals else None,
                "observed_peak_kv_mib_max": float(np.max(obs_kv_vals)) if obs_kv_vals else None,
                "final_max_layer_kv_len_max": int(max(final_layer_vals)) if final_layer_vals else None,
                "observed_peak_max_layer_kv_len_max": int(max(obs_layer_vals)) if obs_layer_vals else None,
                "observed_peak_kv_stages": obs_stages,
                "max_peak_gpu_mib": float(max(peak_gpu_vals)) if peak_gpu_vals else 0.0,
                "parity_checked_questions": parity_checked,
                "parity_max_logit_diff": parity_max_logit_diff,
                "parity_pred_flips": parity_pred_flips,
            }
        )

    return {
        "note": (
            "Diagnostic profile & boundary-observed KV high-watermark summary on representative dev subset. "
            "Not a replacement for formal interleaved timing without profiler overhead; boundary KV "
            "measurements do not capture transient allocator temporaries inside attention kernels."
        ),
        "arms": arms_out,
    }


def render_profile_markdown(report: dict[str, Any]) -> str:
    """Renders module timing, KV high-watermark, and parity tables in Markdown."""
    lines = [
        "# Module Profile & Observed Process-KV High-Watermark Report",
        "",
        f"> {report['note']}",
        "",
        "## 1. Module Timing Breakdown (mean / median ms)",
        "",
        "| Arm | Q / V | Warmup | Prep | ViT | Select / Comp | Merge | Prefill | Forward | Wall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in report["arms"]:
        lines.append(
            f"| `{a['label']}` | `{a['num_questions']}/{a['num_videos']}` | "
            f"`{a['warmup_items'] if a['warmup_items'] is not None else '-'}` | "
            f"`{a['prep_ms']['mean']:.1f}/{a['prep_ms']['median']:.1f}` | "
            f"`{a['vit_ms']['mean']:.1f}/{a['vit_ms']['median']:.1f}` | "
            f"`{a['select_or_compress_ms']['mean']:.1f}/{a['select_or_compress_ms']['median']:.1f}` | "
            f"`{a['merge_ms']['mean']:.1f}/{a['merge_ms']['median']:.1f}` | "
            f"`{a['prefill_ms']['mean']:.1f}/{a['prefill_ms']['median']:.1f}` | "
            f"`{a['forward_ms']['mean']:.1f}/{a['forward_ms']['median']:.1f}` | "
            f"`{a['wall_ms']['mean']:.1f}/{a['wall_ms']['median']:.1f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Final KV vs Boundary-Observed Process KV & GPU Peak",
            "",
            "| Arm | Final KV mean / max (MiB) | Obs Peak KV mean / max (MiB) | Final Max-Layer | Obs Peak Layer | Peak Stage(s) | Peak GPU (MiB) |",
            "|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    for a in report["arms"]:
        obs_kv = (
            f"{a['observed_peak_kv_mib_mean']:.2f} / {a['observed_peak_kv_mib_max']:.2f}"
            if a["observed_peak_kv_mib_mean"] is not None
            else "-"
        )
        fin_l = str(a["final_max_layer_kv_len_max"]) if a["final_max_layer_kv_len_max"] is not None else "-"
        obs_l = str(a["observed_peak_max_layer_kv_len_max"]) if a["observed_peak_max_layer_kv_len_max"] is not None else "-"
        stages = ",".join(a["observed_peak_kv_stages"]) if a["observed_peak_kv_stages"] else "-"
        lines.append(
            f"| `{a['label']}` | `{a['final_kv_mib_mean']:.2f} / {a['final_kv_mib_max']:.2f}` | "
            f"`{obs_kv}` | `{fin_l}` | `{obs_l}` | `{stages}` | `{a['max_peak_gpu_mib']:.1f}` |"
        )

    parity_arms = [a for a in report["arms"] if a["parity_checked_questions"] is not None]
    if parity_arms:
        lines.extend(
            [
                "",
                "## 3. Parity Check vs Archived Predictions",
                "",
                "| Arm | Checked Q | Non-Finite | Max |ΔLogit| | Pred Flips |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for a in parity_arms:
            lines.append(
                f"| `{a['label']}` | `{a['parity_checked_questions']}` | `{a['non_finite_count']}` | "
                f"`{a['parity_max_logit_diff']:.6f}` | `{a['parity_pred_flips']}` |"
            )

    return "\n".join(lines) + "\n"


def _parse_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected LABEL=PATH, got {spec!r}")
    label, path_str = spec.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Empty label in {spec!r}")
    return label, Path(path_str.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize module profiles, observed KV high-watermarks, and parity")
    parser.add_argument("--arm", action="append", required=True, help="LABEL=PREDICTIONS_JSONL")
    parser.add_argument("--ref", action="append", default=[], help="Optional parity ref LABEL=PREDICTIONS_JSONL")
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    arm_specs = [_parse_spec(s) for s in args.arm]
    ref_specs = [_parse_spec(s) for s in args.ref]
    report = summarize_profile_arms(arm_specs, ref_specs)
    md = render_profile_markdown(report)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "profile_summary.json").write_text(
            json.dumps(_sanitize_json_value(report), indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        (args.out_dir / "PROFILE_REPORT.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
