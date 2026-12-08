"""Aggregates module-level timing profiles, observed KV high-watermarks, and parity gates."""

from __future__ import annotations

import argparse
import json
import math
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


def _validate_option_logits(row: dict[str, Any]) -> tuple[dict[str, float] | None, bool, bool]:
    """Directly validates option_logits completeness and finiteness.

    Returns ``(parsed_logits_or_none, has_missing_keys, has_non_finite_value)``.
    """
    flag_non_finite = bool(row.get("non_finite_logits", False))
    raw = row.get("option_logits")
    if not isinstance(raw, dict):
        return None, True, True

    missing = False
    non_finite = flag_non_finite
    parsed: dict[str, float] = {}
    for letter in OPTION_LETTERS:
        if letter not in raw or raw[letter] is None:
            missing = True
            continue
        try:
            val = float(raw[letter])
        except (TypeError, ValueError):
            non_finite = True
            continue
        if not math.isfinite(val):
            non_finite = True
        else:
            parsed[letter] = val
    if missing or non_finite:
        return None, missing, non_finite
    return parsed, False, False


def summarize_profile_arms(
    arm_specs: Sequence[tuple[str, Path]],
    ref_specs: Sequence[tuple[str, Path]] = (),
    *,
    require_refs: bool = False,
    max_pred_flips: int = 0,
    max_logit_diff: float | None = None,
) -> dict[str, Any]:
    """Summarizes module timings, boundary-observed KV high-watermarks, and parity gates."""
    if not arm_specs:
        raise ValueError("arm_specs must not be empty")

    ref_by_label: dict[str, tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]] = {}
    ref_load_errors: dict[str, str] = {}
    for label, ref_path in ref_specs:
        lbl = str(label)
        if not ref_path.is_file():
            ref_load_errors[lbl] = f"reference file not found: {ref_path}"
            continue
        ref_by_label[lbl] = (_index_by_key(_load_jsonl(ref_path), f"ref:{lbl}"), _load_summary_meta(ref_path))

    arms_out: list[dict[str, Any]] = []
    global_failures: list[str] = []
    arm_key_sets: dict[str, set[tuple[str, str]]] = {}
    observed_attn_impls: set[str] = set()
    observed_dtypes: set[str] = set()

    for label, pred_path in arm_specs:
        lbl = str(label)
        rows = _load_jsonl(pred_path)
        if not rows:
            raise ValueError(f"Empty predictions in {pred_path}")

        arm_map = _index_by_key(rows, f"arm:{lbl}")
        arm_key_sets[lbl] = set(arm_map.keys())
        summary_meta = _load_summary_meta(pred_path)
        if summary_meta.get("attn_impl") is not None:
            observed_attn_impls.add(str(summary_meta["attn_impl"]))
        if summary_meta.get("dtype") is not None:
            observed_dtypes.add(str(summary_meta["dtype"]))

        arm_failures: list[str] = []
        missing_logits_count = 0
        non_finite_count = 0
        parsed_arm_logits: dict[tuple[str, str], dict[str, float]] = {}
        for key, row in arm_map.items():
            parsed, is_missing, is_nf = _validate_option_logits(row)
            if is_missing:
                missing_logits_count += 1
            if is_nf:
                non_finite_count += 1
            if parsed is not None:
                parsed_arm_logits[key] = parsed

        if missing_logits_count > 0:
            arm_failures.append(f"missing_option_logits={missing_logits_count}")
        if non_finite_count > 0:
            arm_failures.append(f"non_finite_logits={non_finite_count}")

        prep_vals = [float(r.get("prep_ms", 0.0)) for r in rows]
        vit_vals = [float(r.get("vit_ms", 0.0)) for r in rows]
        sel_comp_vals = [_select_or_compress_ms(r) for r in rows]
        merge_vals = [float(r.get("merge_ms", 0.0)) for r in rows]
        prefill_vals = [float(r.get("prefill_ms", 0.0)) for r in rows]
        fwd_vals = [float(r.get("forward_ms", 0.0)) for r in rows]
        wall_vals = [float(r.get("wall_ms", 0.0)) for r in rows]

        kv_vals = [float(r["kv_mib"]) for r in rows]
        obs_kv_vals = [float(r["observed_peak_kv_mib"]) for r in rows if r.get("observed_peak_kv_mib") is not None]
        obs_live_kv_vals = [
            float(r["observed_peak_live_kv_storage_mib"])
            for r in rows
            if r.get("observed_peak_live_kv_storage_mib") is not None
        ]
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
        obs_live_stages = sorted(
            {
                str(r["observed_peak_live_kv_storage_stage"])
                for r in rows
                if r.get("observed_peak_live_kv_storage_stage") is not None
            }
        )
        obs_layer_stages = sorted(
            {
                str(r["observed_peak_max_layer_kv_stage"])
                for r in rows
                if r.get("observed_peak_max_layer_kv_stage") is not None
            }
        )
        peak_gpu_vals = [float(r.get("peak_gpu_mib", 0.0)) for r in rows]

        parity_checked = None
        parity_max_logit_diff = None
        parity_pred_flips = None

        if lbl in ref_load_errors:
            arm_failures.append(ref_load_errors[lbl])
        elif lbl in ref_by_label:
            ref_map, ref_meta = ref_by_label[lbl]
            missing_keys = [k for k in arm_map if k not in ref_map]
            if missing_keys:
                arm_failures.append(f"ref_missing_keys={len(missing_keys)}")
            else:
                if (
                    summary_meta.get("attn_impl") is not None
                    and ref_meta.get("attn_impl") is not None
                    and str(summary_meta["attn_impl"]) != str(ref_meta["attn_impl"])
                ):
                    arm_failures.append(
                        f"attn_impl_mismatch(arm={summary_meta['attn_impl']},ref={ref_meta['attn_impl']})"
                    )

                max_diff = 0.0
                flips = 0
                ref_bad_logits = 0
                for key, r in arm_map.items():
                    ref_r = ref_map[key]
                    if str(r.get("pred")) != str(ref_r.get("pred")):
                        flips += 1
                    ref_parsed, ref_missing, ref_nf = _validate_option_logits(ref_r)
                    if ref_missing or ref_nf or ref_parsed is None:
                        ref_bad_logits += 1
                        continue
                    arm_parsed = parsed_arm_logits.get(key)
                    if arm_parsed is None:
                        continue
                    for letter in OPTION_LETTERS:
                        max_diff = max(max_diff, abs(arm_parsed[letter] - ref_parsed[letter]))

                parity_checked = len(arm_map)
                parity_max_logit_diff = float(max_diff)
                parity_pred_flips = int(flips)
                if ref_bad_logits > 0:
                    arm_failures.append(f"ref_invalid_option_logits={ref_bad_logits}")
                if flips > int(max_pred_flips):
                    arm_failures.append(f"parity_pred_flips={flips}>{int(max_pred_flips)}")
                if max_logit_diff is not None and max_diff > float(max_logit_diff):
                    arm_failures.append(f"parity_max_logit_diff={max_diff:.6f}>{float(max_logit_diff):.6f}")
        elif require_refs:
            arm_failures.append("missing_reference")

        arm_gate_status = "PASS" if not arm_failures else "FAIL"
        if arm_failures:
            global_failures.append(f"{lbl}: {', '.join(arm_failures)}")

        arms_out.append(
            {
                "label": lbl,
                "predictions_path": str(pred_path),
                "num_questions": len(rows),
                "num_videos": len({str(r["video_id"]) for r in rows}),
                "non_finite_count": int(non_finite_count),
                "missing_option_logits_count": int(missing_logits_count),
                "collect_profile": summary_meta.get("collect_profile"),
                "warmup_items": summary_meta.get("warmup_items"),
                "attn_impl": summary_meta.get("attn_impl"),
                "dtype": summary_meta.get("dtype"),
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
                "observed_peak_live_kv_storage_mib_mean": (
                    float(np.mean(obs_live_kv_vals)) if obs_live_kv_vals else None
                ),
                "observed_peak_live_kv_storage_mib_max": (
                    float(np.max(obs_live_kv_vals)) if obs_live_kv_vals else None
                ),
                "final_max_layer_kv_len_max": int(max(final_layer_vals)) if final_layer_vals else None,
                "observed_peak_max_layer_kv_len_max": int(max(obs_layer_vals)) if obs_layer_vals else None,
                "observed_peak_kv_stages": obs_stages,
                "observed_peak_live_kv_storage_stages": obs_live_stages,
                "observed_peak_max_layer_kv_stages": obs_layer_stages,
                "max_peak_gpu_mib": float(max(peak_gpu_vals)) if peak_gpu_vals else 0.0,
                "parity_checked_questions": parity_checked,
                "parity_max_logit_diff": parity_max_logit_diff,
                "parity_pred_flips": parity_pred_flips,
                "gate_status": arm_gate_status,
                "gate_failures": arm_failures,
            }
        )

    if len(arm_key_sets) > 1:
        it = iter(arm_key_sets.items())
        base_lbl, base_keys = next(it)
        for other_lbl, other_keys in it:
            if other_keys != base_keys:
                global_failures.append(
                    f"question_key_set_mismatch({base_lbl}={len(base_keys)},{other_lbl}={len(other_keys)})"
                )
    if len(observed_attn_impls) > 1:
        global_failures.append(f"inconsistent_attn_impl={sorted(observed_attn_impls)}")
    if len(observed_dtypes) > 1:
        global_failures.append(f"inconsistent_dtype={sorted(observed_dtypes)}")

    overall_gate_status = "PASS" if not global_failures else "FAIL"
    return {
        "note": (
            "Diagnostic profile & boundary-observed KV high-watermark summary on representative dev subset. "
            "Not a replacement for formal interleaved timing without profiler overhead; primary KV bytes, "
            "deduplicated live KV storage bytes (explicit proxy/rebuild buffers), and PyTorch allocator "
            "peak GPU memory are reported separately."
        ),
        "gate_status": overall_gate_status,
        "gate_failures": global_failures,
        "require_refs": bool(require_refs),
        "max_pred_flips": int(max_pred_flips),
        "max_logit_diff": float(max_logit_diff) if max_logit_diff is not None else None,
        "arms": arms_out,
    }


def render_profile_markdown(report: dict[str, Any]) -> str:
    """Renders module timing, KV high-watermark, and parity gate tables in Markdown."""
    lines = [
        "# Module Profile & Observed Process-KV High-Watermark Report",
        "",
        f"> {report['note']}",
        "",
        f"**Overall Gate**: `{report['gate_status']}`",
    ]
    if report.get("gate_failures"):
        lines.append("")
        lines.append("**Gate Failures**:")
        for failure in report["gate_failures"]:
            lines.append(f"- `{failure}`")

    lines.extend(
        [
            "",
            "## 1. Module Timing Breakdown (mean / median ms)",
            "",
            "| Arm | Q / V | Warmup | Prep | ViT | Select / Comp | Merge | Prefill | Forward | Wall |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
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
            "## 2. Final KV vs Observed Process KV (Primary vs Live Storage) & Allocator GPU Peak",
            "",
            "| Arm | Final KV mean/max (MiB) | Primary Peak KV mean/max (MiB) | Live Storage KV mean/max (MiB) | Final Max-Layer | Obs Peak Layer (Stage) | Peak GPU (MiB) |",
            "|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    for a in report["arms"]:
        obs_kv = (
            f"{a['observed_peak_kv_mib_mean']:.2f} / {a['observed_peak_kv_mib_max']:.2f}"
            if a["observed_peak_kv_mib_mean"] is not None
            else "-"
        )
        live_kv = (
            f"{a['observed_peak_live_kv_storage_mib_mean']:.2f} / {a['observed_peak_live_kv_storage_mib_max']:.2f}"
            if a.get("observed_peak_live_kv_storage_mib_mean") is not None
            else "-"
        )
        fin_l = str(a["final_max_layer_kv_len_max"]) if a["final_max_layer_kv_len_max"] is not None else "-"
        obs_l = str(a["observed_peak_max_layer_kv_len_max"]) if a["observed_peak_max_layer_kv_len_max"] is not None else "-"
        layer_stages = ",".join(a.get("observed_peak_max_layer_kv_stages") or a.get("observed_peak_kv_stages") or [])
        obs_l_str = f"{obs_l} ({layer_stages})" if layer_stages and obs_l != "-" else obs_l
        lines.append(
            f"| `{a['label']}` | `{a['final_kv_mib_mean']:.2f} / {a['final_kv_mib_max']:.2f}` | "
            f"`{obs_kv}` | `{live_kv}` | `{fin_l}` | `{obs_l_str}` | `{a['max_peak_gpu_mib']:.1f}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Parity & Integrity Gate",
            "",
            "| Arm | Checked Q | Missing Logits | Non-Finite | Max |ΔLogit| | Pred Flips | Gate |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for a in report["arms"]:
        checked = str(a["parity_checked_questions"]) if a["parity_checked_questions"] is not None else "-"
        max_d = f"{a['parity_max_logit_diff']:.6f}" if a["parity_max_logit_diff"] is not None else "-"
        flips = str(a["parity_pred_flips"]) if a["parity_pred_flips"] is not None else "-"
        lines.append(
            f"| `{a['label']}` | `{checked}` | `{a['missing_option_logits_count']}` | `{a['non_finite_count']}` | "
            f"`{max_d}` | `{flips}` | `{a['gate_status']}` |"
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
    parser = argparse.ArgumentParser(description="Summarize module profiles, observed KV high-watermarks, and parity gates")
    parser.add_argument("--arm", action="append", required=True, help="LABEL=PREDICTIONS_JSONL")
    parser.add_argument("--ref", action="append", default=[], help="Optional parity ref LABEL=PREDICTIONS_JSONL")
    parser.add_argument("--require-refs", action="store_true", help="Fail gate if any arm lacks an existing --ref")
    parser.add_argument("--max-pred-flips", type=int, default=0, help="Maximum allowed prediction flips per arm")
    parser.add_argument("--max-logit-diff", type=float, default=None, help="Optional maximum allowed |delta logit|")
    parser.add_argument("--strict-gate", action="store_true", help="Exit with code 1 when Overall Gate is FAIL")
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    arm_specs = [_parse_spec(s) for s in args.arm]
    ref_specs = [_parse_spec(s) for s in args.ref]
    report = summarize_profile_arms(
        arm_specs,
        ref_specs=ref_specs,
        require_refs=bool(args.require_refs),
        max_pred_flips=int(args.max_pred_flips),
        max_logit_diff=args.max_logit_diff,
    )
    md = render_profile_markdown(report)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "profile_summary.json").write_text(
            json.dumps(_sanitize_json_value(report), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (args.out_dir / "PROFILE_REPORT.md").write_text(md, encoding="utf-8")
    print(md)
    if args.strict_gate and report["gate_status"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
