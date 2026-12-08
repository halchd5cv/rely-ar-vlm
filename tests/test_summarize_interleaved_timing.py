"""Unit tests for research.visual_memory.summarize_interleaved_timing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from research.visual_memory.summarize_interleaved_timing import main as timing_main
from research.visual_memory.summarize_interleaved_timing import summarize_interleaved_arms


def _write_round(
    directory: Path,
    *,
    rows: list[dict],
    collect_profile: bool = False,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    pred_path = directory / "predictions.jsonl"
    pred_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    (directory / "summary.json").write_text(
        json.dumps({"collect_profile": collect_profile}),
        encoding="utf-8",
    )
    return pred_path


def _row(vid: str, qid: str, fwd: float, wall: float, pred: str = "A", logit_a: float = 2.0) -> dict:
    return {
        "video_id": vid,
        "question_id": qid,
        "forward_ms": fwd,
        "wall_ms": wall,
        "prep_ms": wall - fwd,
        "peak_gpu_mib": 19000.0,
        "kv_mib": 110.0,
        "pred": pred,
        "correct": 1 if pred == "A" else 0,
        "option_logits": {"A": logit_a, "B": 1.0, "C": 0.5, "D": 0.1},
    }


def test_summarize_interleaved_arms_medians_iqr_and_profile_warning(tmp_path: Path) -> None:
    r1 = _write_round(
        tmp_path / "cand_r1",
        rows=[
            _row("v1", "q1", 100.0, 120.0, "A", 2.0),
            _row("v2", "q2", 200.0, 220.0, "A", 2.0),
        ],
        collect_profile=False,
    )
    r2 = _write_round(
        tmp_path / "cand_r2",
        rows=[
            _row("v1", "q1", 110.0, 130.0, "A", 2.0),
            _row("v2", "q2", 210.0, 230.0, "A", 2.0),
        ],
        collect_profile=False,
    )
    r3 = _write_round(
        tmp_path / "cand_r3",
        rows=[
            _row("v1", "q1", 120.0, 140.0, "A", 2.0),
            _row("v2", "q2", 220.0, 240.0, "A", 2.0),
        ],
        collect_profile=False,
    )

    bad_r1 = _write_round(
        tmp_path / "bad_r1",
        rows=[
            _row("v1", "q1", 300.0, 320.0, "A", 2.0),
            _row("v2", "q2", 400.0, 420.0, "B", 0.5),
        ],
        collect_profile=True,
    )
    bad_r2 = _write_round(
        tmp_path / "bad_r2",
        rows=[
            _row("v1", "q1", 310.0, 330.0, "A", 2.25),
            _row("v2", "q2", 410.0, 430.0, "A", 2.0),
        ],
        collect_profile=False,
    )

    rep = summarize_interleaved_arms([("Candidate", [r1, r2, r3]), ("Noisy", [bad_r1, bad_r2])])
    cand = rep["arms"][0]
    assert cand["clean_timing"] is True
    assert cand["inter_round_pred_flips"] == 0
    assert cand["inter_round_max_logit_diff"] == pytest.approx(0.0)
    # Per-q across-round medians for Candidate are 110.0 and 210.0 -> overall median=160.0, iqr=50.0, min=110.0, max=210.0
    assert cand["forward_ms"]["median"] == pytest.approx(160.0)
    assert cand["forward_ms"]["iqr"] == pytest.approx(50.0)
    assert cand["forward_ms"]["min"] == pytest.approx(110.0)
    assert cand["forward_ms"]["max"] == pytest.approx(210.0)

    noisy = rep["arms"][1]
    assert noisy["clean_timing"] is False
    assert len(noisy["profile_warnings"]) == 1
    assert noisy["inter_round_pred_flips"] == 1
    assert noisy["inter_round_max_logit_diff"] == pytest.approx(1.5)


def test_summarize_interleaved_timing_cli(tmp_path: Path) -> None:
    r1 = _write_round(tmp_path / "r1", rows=[_row("v1", "q1", 100.0, 120.0)])
    r2 = _write_round(tmp_path / "r2", rows=[_row("v1", "q1", 104.0, 124.0)])
    out_dir = tmp_path / "out"
    rc = timing_main(["--arm", f"Candidate={r1},{r2}", "--out-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "TIMING_REPORT.md").is_file()
    summary = json.loads((out_dir / "timing_summary.json").read_text(encoding="utf-8"))
    assert summary["arms"][0]["forward_ms"]["median"] == pytest.approx(102.0)
