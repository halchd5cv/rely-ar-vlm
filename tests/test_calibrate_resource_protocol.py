"""Unit tests for ``research.visual_memory.calibrate_resource_protocol``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.calibrate_resource_protocol import (  # noqa: E402
    DEFAULT_CALIBRATION_VIDEO_IDS,
    evaluate_resource_match,
    filter_manifest_by_videos,
    main as calibrate_main,
    render_calibration_markdown,
    summarize_calibration_arms,
)


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_filter_manifest_by_videos_preserves_order_and_checks_missing(tmp_path: Path) -> None:
    src = tmp_path / "src.jsonl"
    out = tmp_path / "sub" / "cal.jsonl"
    rows = [
        {"video_id": "v_other", "question_id": "v_other-1"},
        {"video_id": "v2", "question_id": "v2-1"},
        {"video_id": "v1", "question_id": "v1-1"},
        {"video_id": "v2", "question_id": "v2-2"},
    ]
    _write_jsonl(src, rows)

    meta = filter_manifest_by_videos(src, out, ["v1", "v2"])
    assert meta["num_videos"] == 2
    assert meta["num_questions"] == 3
    assert len(meta["source_manifest_sha256"]) == 64
    assert len(meta["calibration_manifest_sha256"]) == 64
    loaded = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["question_id"] for r in loaded] == ["v2-1", "v1-1", "v2-2"]

    with pytest.raises(ValueError, match="missing"):
        filter_manifest_by_videos(src, out, ["v1", "v_missing"])


def test_evaluate_resource_match_classifications_and_accuracy_blindness() -> None:
    ref = [
        {
            "video_id": "v1",
            "question_id": "q1",
            "total_vis_tokens": 15360,
            "kept_vis_tokens": 1900,
            "kv_mib": 100.0,
            "correct": 1,
            "pred": "A",
        },
        {
            "video_id": "v2",
            "question_id": "q2",
            "total_vis_tokens": 12800,
            "kept_vis_tokens": 1900,
            "kv_mib": 100.0,
            "correct": 0,
            "pred": "B",
        },
    ]

    strict_arm = [
        {**ref[0], "kept_vis_tokens": 1880, "kv_mib": 98.5, "correct": 0, "pred": "C"},
        {**ref[1], "kept_vis_tokens": 1890, "kv_mib": 99.5, "correct": 0, "pred": "D"},
    ]
    res_strict = evaluate_resource_match(strict_arm, ref, kv_tol_mib=2.0, band_pct=0.05)
    assert res_strict["match_status"] == "strict_matched"
    assert res_strict["delta_kv_mib_mean"] == pytest.approx(-1.0)
    assert "correct" not in res_strict and "acc" not in res_strict and "pred" not in res_strict

    under_arm = [
        {**ref[0], "kept_vis_tokens": 1600, "kv_mib": 88.0},
        {**ref[1], "kept_vis_tokens": 1600, "kv_mib": 88.0},
    ]
    assert evaluate_resource_match(under_arm, ref, kv_tol_mib=2.0, band_pct=0.05)["match_status"] == "under_budget"

    band_arm = [
        {**ref[0], "kept_vis_tokens": 1940, "kv_mib": 103.0, "max_layer_kv_len": 2200},
        {**ref[1], "kept_vis_tokens": 1940, "kv_mib": 103.0, "max_layer_kv_len": 2250},
    ]
    res_band = evaluate_resource_match(band_arm, ref, kv_tol_mib=2.0, band_pct=0.05)
    assert res_band["match_status"] == "band_matched"
    assert res_band["arm_max_layer_kv_len_max"] == 2250

    over_arm = [
        {**ref[0], "kept_vis_tokens": 2100, "kv_mib": 112.0},
        {**ref[1], "kept_vis_tokens": 2100, "kv_mib": 112.0},
    ]
    assert evaluate_resource_match(over_arm, ref, kv_tol_mib=2.0, band_pct=0.05)["match_status"] == "unmatched_over_budget"


def test_cli_prepare_manifest_and_summarize_end_to_end(tmp_path: Path) -> None:
    manifest_src = tmp_path / "full_manifest.jsonl"
    manifest_out = tmp_path / "dev4_manifest.jsonl"
    ref_path = tmp_path / "ref.jsonl"
    vmc_path = tmp_path / "vmc.jsonl"
    flux_path = tmp_path / "flux.jsonl"
    out_dir = tmp_path / "summary"

    manifest_rows = [
        {"video_id": vid, "question_id": f"{vid}-{i}", "question": "q", "options": ["A", "B", "C", "D"], "answer": "A", "duration": "long"}
        for vid in list(DEFAULT_CALIBRATION_VIDEO_IDS) + ["extra_vid"]
        for i in range(3)
    ]
    _write_jsonl(manifest_src, manifest_rows)

    assert calibrate_main(
        ["--action", "prepare-manifest", "--manifest", str(manifest_src), "--out-manifest", str(manifest_out)]
    ) == 0
    cal_rows = [json.loads(l) for l in manifest_out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(cal_rows) == 12
    assert {r["video_id"] for r in cal_rows} == set(DEFAULT_CALIBRATION_VIDEO_IDS)

    ref_rows = [
        {
            "video_id": r["video_id"],
            "question_id": r["question_id"],
            "total_vis_tokens": 15360,
            "kept_vis_tokens": 1900,
            "kv_mib": 110.0,
            "peak_gpu_mib": 19400.0,
            "forward_ms": 2200.0,
            "wall_ms": 2900.0,
            "correct": 1,
        }
        for r in manifest_rows
    ]
    vmc_rows = [
        {
            "video_id": r["video_id"],
            "question_id": r["question_id"],
            "total_vis_tokens": 15360,
            "kept_vis_tokens": 1880,
            "kv_mib": 109.0,
            "max_layer_kv_len": 2100,
            "peak_gpu_mib": 20100.0,
            "forward_ms": 4000.0,
            "wall_ms": 4600.0,
            "correct": 0,
        }
        for r in cal_rows
    ]
    flux_rows = [
        {
            "video_id": r["video_id"],
            "question_id": r["question_id"],
            "total_vis_tokens": 15360,
            "kept_vis_tokens": 4500,
            "kv_mib": 250.0,
            "peak_gpu_mib": 19800.0,
            "forward_ms": 2400.0,
            "wall_ms": 3100.0,
            "correct": 1,
        }
        for r in cal_rows
    ]
    _write_jsonl(ref_path, ref_rows)
    _write_jsonl(vmc_path, vmc_rows)
    _write_jsonl(flux_path, flux_rows)

    assert calibrate_main(
        [
            "--action", "summarize",
            "--ref-predictions", str(ref_path),
            "--arm", f"vmc_kv1750={vmc_path}",
            "--arm", f"flux_compact={flux_path}",
            "--out-dir", str(out_dir),
        ]
    ) == 0

    summary_json = json.loads((out_dir / "calibration_summary.json").read_text(encoding="utf-8"))
    md = (out_dir / "CALIBRATION_REPORT.md").read_text(encoding="utf-8")
    assert summary_json["recommended_by_resource"] == "vmc_kv1750"
    assert summary_json["arms"][0]["match_status"] == "strict_matched"
    assert summary_json["arms"][1]["match_status"] == "unmatched_over_budget"
    for forbidden in ('"correct"', '"acc"', '"pred"'):
        assert forbidden not in json.dumps(summary_json)
    assert "Accuracy" in md  # Only in the disclaimer header ("Accuracy-Blind")
    assert render_calibration_markdown(summary_json) == md
    assert summarize_calibration_arms(ref_predictions_path=ref_path, arm_specs=[("vmc", vmc_path)])["recommended_by_resource"] == "vmc"
