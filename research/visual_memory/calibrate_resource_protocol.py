"""Small-dev-video resource calibration and formal budget-matching audit utility.

Prepares fixed, accuracy-blind calibration manifests (covering shape and prompt-text
boundaries) and summarizes candidate-vs-baseline resource footprints (``kept_vis_tokens``,
``kv_mib``, ``max_layer_kv_len``, ``peak_gpu_mib``, ``forward_ms``, ``wall_ms``) under
the formal matching criteria without exposing accuracy or prediction labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.cloud_vlm import _sanitize_json_value  # noqa: E402

DEFAULT_CALIBRATION_VIDEO_IDS: tuple[str, ...] = (
    "7tLtu3QT2OI",  # 512f total_vis=12800 (smaller grid), txt=[84..402]
    "1wzgMHrkrys",  # 512f total_vis=15360, shortest text / KV lower bound [118..139]
    "1O1TfTrEnss",  # 512f total_vis=15360, median text [159..335]
    "2LDriAWltwM",  # 512f total_vis=15360, longest text / KV upper bound [193..739]
)

MATCH_STATUS_PRIORITY: dict[str, int] = {
    "strict_matched": 0,
    "band_matched": 1,
    "under_budget": 2,
    "unmatched_over_budget": 3,
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def filter_manifest_by_videos(
    manifest_path: Path,
    out_manifest_path: Path,
    video_ids: Sequence[str] = DEFAULT_CALIBRATION_VIDEO_IDS,
) -> dict[str, Any]:
    """Filters a Video-MME JSONL manifest to the fixed calibration ``video_ids``."""
    requested = [str(v) for v in video_ids]
    requested_set = set(requested)
    if not requested:
        raise ValueError("video_ids must not be empty")

    source_bytes = manifest_path.read_bytes()
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    items = [json.loads(line) for line in source_bytes.decode("utf-8").splitlines() if line.strip()]

    filtered = [item for item in items if str(item.get("video_id", "")) in requested_set]
    found_videos = {str(item["video_id"]) for item in filtered}
    missing = [v for v in requested if v not in found_videos]
    if missing:
        raise ValueError(f"Calibration video_ids missing from {manifest_path}: {missing}")

    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out_text = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in filtered)
    out_manifest_path.write_text(out_text, encoding="utf-8")
    cal_sha256 = hashlib.sha256(out_manifest_path.read_bytes()).hexdigest()

    return {
        "source_manifest": str(manifest_path),
        "out_manifest": str(out_manifest_path),
        "source_manifest_sha256": source_sha256,
        "calibration_manifest_sha256": cal_sha256,
        "video_ids": requested,
        "num_videos": len(found_videos),
        "num_questions": len(filtered),
    }


def _index_records_by_key(records: Sequence[dict[str, Any]], label: str) -> dict[tuple[str, str], dict[str, Any]]:
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for row in records:
        key = (str(row["video_id"]), str(row["question_id"]))
        if key in indexed:
            raise ValueError(f"Duplicate (video_id, question_id)={key} in {label}")
        indexed[key] = row
    return indexed


def _classify_match(
    *,
    arm_mean_kv: float,
    ref_mean_kv: float,
    max_delta_kv: float,
    kv_tol_mib: float,
    band_pct: float,
) -> str:
    lower_bound = ref_mean_kv * (1.0 - float(band_pct))
    rel_diff = abs(arm_mean_kv - ref_mean_kv) / max(ref_mean_kv, 1e-9)
    if max_delta_kv <= float(kv_tol_mib):
        if lower_bound <= arm_mean_kv <= ref_mean_kv:
            return "strict_matched"
        if arm_mean_kv < lower_bound:
            return "under_budget"
    if rel_diff <= float(band_pct):
        return "band_matched"
    return "unmatched_over_budget"


def selection_rank_key(entry: dict[str, Any]) -> tuple[int, float, float]:
    """Ranks calibrated configs purely by resource match tier and KV/token proximity."""
    status = str(entry.get("match_status", "unmatched_over_budget"))
    priority = MATCH_STATUS_PRIORITY.get(status, 99)
    kv_gap = abs(float(entry.get("delta_kv_mib_mean", 0.0)))
    tok_gap = abs(float(entry.get("delta_kept_vis_mean", 0.0)))
    return (priority, kv_gap, tok_gap)


def evaluate_resource_match(
    arm_records: Sequence[dict[str, Any]],
    ref_records: Sequence[dict[str, Any]],
    *,
    kv_tol_mib: float = 2.0,
    band_pct: float = 0.05,
) -> dict[str, Any]:
    """Evaluates resource-only alignment of ``arm_records`` against ``ref_records``.

    Note: Accuracy/prediction fields (``correct``, ``acc``, ``pred``) are intentionally
    excluded so calibration selects parameters strictly from resource measurements.
    """
    if not arm_records:
        raise ValueError("arm_records must not be empty")
    if float(kv_tol_mib) < 0.0:
        raise ValueError(f"kv_tol_mib must be >= 0, got {kv_tol_mib}")
    if float(band_pct) < 0.0:
        raise ValueError(f"band_pct must be >= 0, got {band_pct}")

    arm_map = _index_records_by_key(arm_records, "arm_records")
    ref_map = _index_records_by_key(ref_records, "ref_records")

    missing = [k for k in arm_map if k not in ref_map]
    if missing:
        raise ValueError(f"arm_records contains {len(missing)} keys absent from ref_records: {missing[:5]}")

    keys = list(arm_map.keys())
    paired_arm = [arm_map[k] for k in keys]
    paired_ref = [ref_map[k] for k in keys]

    arm_kept = np.asarray([float(r["kept_vis_tokens"]) for r in paired_arm], dtype=np.float64)
    ref_kept = np.asarray([float(r["kept_vis_tokens"]) for r in paired_ref], dtype=np.float64)
    arm_total_vis = np.asarray([float(r["total_vis_tokens"]) for r in paired_arm], dtype=np.float64)
    arm_kv = np.asarray([float(r["kv_mib"]) for r in paired_arm], dtype=np.float64)
    ref_kv = np.asarray([float(r["kv_mib"]) for r in paired_ref], dtype=np.float64)
    delta_kv = arm_kv - ref_kv
    delta_kept = arm_kept - ref_kept

    arm_mean_kv = float(np.mean(arm_kv))
    ref_mean_kv = float(np.mean(ref_kv))
    max_delta_kv = float(np.max(delta_kv))
    rel_kv_diff = (arm_mean_kv - ref_mean_kv) / max(ref_mean_kv, 1e-9)
    match_status = _classify_match(
        arm_mean_kv=arm_mean_kv,
        ref_mean_kv=ref_mean_kv,
        max_delta_kv=max_delta_kv,
        kv_tol_mib=float(kv_tol_mib),
        band_pct=float(band_pct),
    )

    max_layer_vals = [int(r["max_layer_kv_len"]) for r in paired_arm if r.get("max_layer_kv_len") is not None]
    peak_gpu_vals = [float(r.get("peak_gpu_mib", 0.0)) for r in paired_arm]
    fwd_vals = [float(r.get("forward_ms", 0.0)) for r in paired_arm]
    wall_vals = [float(r.get("wall_ms", 0.0)) for r in paired_arm]

    return {
        "num_questions": len(keys),
        "num_videos": len({k[0] for k in keys}),
        "arm_total_vis_mean": float(np.mean(arm_total_vis)),
        "ref_kept_vis_min": float(np.min(ref_kept)),
        "ref_kept_vis_mean": float(np.mean(ref_kept)),
        "ref_kept_vis_max": float(np.max(ref_kept)),
        "arm_kept_vis_min": float(np.min(arm_kept)),
        "arm_kept_vis_mean": float(np.mean(arm_kept)),
        "arm_kept_vis_max": float(np.max(arm_kept)),
        "delta_kept_vis_mean": float(np.mean(delta_kept)),
        "ref_kv_mib_min": float(np.min(ref_kv)),
        "ref_kv_mib_mean": ref_mean_kv,
        "ref_kv_mib_max": float(np.max(ref_kv)),
        "arm_kv_mib_min": float(np.min(arm_kv)),
        "arm_kv_mib_mean": arm_mean_kv,
        "arm_kv_mib_max": float(np.max(arm_kv)),
        "delta_kv_mib_min": float(np.min(delta_kv)),
        "delta_kv_mib_mean": float(np.mean(delta_kv)),
        "delta_kv_mib_max": max_delta_kv,
        "num_questions_over_kv_tol": int(np.sum(delta_kv > float(kv_tol_mib))),
        "num_videos_over_kv_tol": len({k[0] for k, d in zip(keys, delta_kv) if d > float(kv_tol_mib)}),
        "rel_kv_diff": float(rel_kv_diff),
        "arm_max_layer_kv_len_mean": float(np.mean(max_layer_vals)) if max_layer_vals else None,
        "arm_max_layer_kv_len_max": int(max(max_layer_vals)) if max_layer_vals else None,
        "arm_max_peak_gpu_mib": float(max(peak_gpu_vals)) if peak_gpu_vals else 0.0,
        "arm_mean_forward_ms": float(np.mean(fwd_vals)) if fwd_vals else 0.0,
        "arm_mean_wall_ms": float(np.mean(wall_vals)) if wall_vals else 0.0,
        "match_status": match_status,
    }


def summarize_calibration_arms(
    *,
    ref_predictions_path: Path,
    arm_specs: Sequence[tuple[str, Path]],
    kv_tol_mib: float = 2.0,
    band_pct: float = 0.05,
) -> dict[str, Any]:
    """Summarizes multiple calibrated arms against a reference prediction JSONL."""
    ref_records = _load_jsonl(ref_predictions_path)
    arms_out: list[dict[str, Any]] = []
    for label, pred_path in arm_specs:
        arm_records = _load_jsonl(pred_path)
        metrics = evaluate_resource_match(
            arm_records,
            ref_records,
            kv_tol_mib=float(kv_tol_mib),
            band_pct=float(band_pct),
        )
        arms_out.append(
            {
                "label": str(label),
                "predictions_path": str(pred_path),
                **metrics,
            }
        )

    ranked = sorted(arms_out, key=selection_rank_key)
    recommended = ranked[0]["label"] if ranked else None
    return {
        "protocol_note": "Accuracy/prediction fields excluded; selection uses resource alignment only.",
        "ref_predictions_path": str(ref_predictions_path),
        "kv_tol_mib": float(kv_tol_mib),
        "band_pct": float(band_pct),
        "recommended_by_resource": recommended,
        "arms": arms_out,
    }


def render_calibration_markdown(report: dict[str, Any]) -> str:
    """Renders a resource-only calibration comparison table in Markdown."""
    lines = [
        "# Resource Calibration Summary (Accuracy-Blind)",
        "",
        f"> {report['protocol_note']}",
        f"> Reference: `{report['ref_predictions_path']}` | "
        f"`kv_tol_mib={report['kv_tol_mib']:.2f}` | `band_pct={report['band_pct']:.1%}`",
        "",
        "| Arm | Q / V | Kept Vis (min / mean / max) | Ref Vis Mean | Final KV MiB (min / mean / max) | ΔKV mean / max (MiB) | Over-tol Q / V | Rel KV | Final Max-Layer KV | Peak GPU (MiB) | Fwd / Wall (ms) | Status |",
        "|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for arm in report["arms"]:
        max_layer_str = (
            f"{arm['arm_max_layer_kv_len_max']}"
            if arm.get("arm_max_layer_kv_len_max") is not None
            else "-"
        )
        lines.append(
            f"| `{arm['label']}` | `{arm['num_questions']}/{arm['num_videos']}` | "
            f"`{arm['arm_kept_vis_min']:.0f} / {arm['arm_kept_vis_mean']:.1f} / {arm['arm_kept_vis_max']:.0f}` | "
            f"`{arm['ref_kept_vis_mean']:.1f}` | "
            f"`{arm['arm_kv_mib_min']:.2f} / {arm['arm_kv_mib_mean']:.2f} / {arm['arm_kv_mib_max']:.2f}` | "
            f"`{arm['delta_kv_mib_mean']:+.2f} / {arm['delta_kv_mib_max']:+.2f}` | "
            f"`{arm['num_questions_over_kv_tol']} / {arm['num_videos_over_kv_tol']}` | "
            f"`{arm['rel_kv_diff']:+.2%}` | "
            f"`{max_layer_str}` | "
            f"`{arm['arm_max_peak_gpu_mib']:.1f}` | "
            f"`{arm['arm_mean_forward_ms']:.1f} / {arm['arm_mean_wall_ms']:.1f}` | "
            f"`{arm['match_status']}` |"
        )
    if report.get("recommended_by_resource"):
        lines.extend(["", f"- Best resource-aligned arm: `{report['recommended_by_resource']}`"])
    return "\n".join(lines) + "\n"


def _parse_arm_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected --arm LABEL=PATH, got {spec!r}")
    label, raw_path = spec.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Empty arm label in {spec!r}")
    return label, Path(raw_path.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare calibration manifests and audit resource matching")
    parser.add_argument("--action", choices=["prepare-manifest", "summarize"], required=True)
    parser.add_argument("--manifest", type=Path, default=None, help="Source Video-MME JSONL manifest")
    parser.add_argument("--out-manifest", type=Path, default=None, help="Filtered calibration JSONL path")
    parser.add_argument(
        "--video-ids",
        nargs="+",
        default=list(DEFAULT_CALIBRATION_VIDEO_IDS),
        help="Calibration video IDs (default: 4 fixed shape/text-boundary dev videos)",
    )
    parser.add_argument("--ref-predictions", type=Path, default=None, help="Reference candidate predictions.jsonl")
    parser.add_argument("--arm", action="append", default=[], help="Arm spec LABEL=PREDICTIONS_JSONL (repeatable)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for summarize action")
    parser.add_argument("--kv-tol-mib", type=float, default=2.0)
    parser.add_argument("--band-pct", type=float, default=0.05)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.action == "prepare-manifest":
        if args.manifest is None or args.out_manifest is None:
            raise ValueError("prepare-manifest requires --manifest and --out-manifest")
        meta = filter_manifest_by_videos(args.manifest, args.out_manifest, args.video_ids)
        print(json.dumps(_sanitize_json_value(meta), indent=2, ensure_ascii=False))
        return 0

    if args.ref_predictions is None or not args.arm:
        raise ValueError("summarize requires --ref-predictions and at least one --arm LABEL=PATH")
    arm_specs = [_parse_arm_spec(s) for s in args.arm]
    report = summarize_calibration_arms(
        ref_predictions_path=args.ref_predictions,
        arm_specs=arm_specs,
        kv_tol_mib=float(args.kv_tol_mib),
        band_pct=float(args.band_pct),
    )
    md = render_calibration_markdown(report)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "calibration_summary.json").write_text(
            json.dumps(_sanitize_json_value(report), indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        (args.out_dir / "CALIBRATION_REPORT.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
