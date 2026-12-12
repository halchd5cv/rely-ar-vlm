"""Unit tests for Experiment E1 pre- vs post-compression flip analysis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from research.visual_memory.analyze_compression_flips import (
    DEFAULT_E1_PATHS,
    analyze_compression_flips,
    classify_128_512_subgroup,
    compute_top1_top2_gap,
    compute_transition_matrix,
    render_e1_markdown,
    summarize_temporal_coverage,
    validate_prediction_records,
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_transition_matrix_and_gaps():
    keys = [("v1", "q1"), ("v1", "q2"), ("v2", "q3"), ("v2", "q4")]
    ref = {
        ("v1", "q1"): {"correct": 1},
        ("v1", "q2"): {"correct": 1},
        ("v2", "q3"): {"correct": 0},
        ("v2", "q4"): {"correct": 0},
    }
    cmp = {
        ("v1", "q1"): {"correct": 1},
        ("v1", "q2"): {"correct": 0},
        ("v2", "q3"): {"correct": 1},
        ("v2", "q4"): {"correct": 0},
    }
    t = compute_transition_matrix(ref, cmp, keys)
    assert t["f1_c1"] == 1
    assert t["f1_c0"] == 1
    assert t["f0_c1"] == 1
    assert t["f0_c0"] == 1
    assert t["net_delta"] == 0
    assert t["f0_c1_share_of_all"] == pytest.approx(0.25)
    assert t["f0_c1_share_of_ref_wrong"] == pytest.approx(0.5)

    assert compute_top1_top2_gap({"A": 10.0, "B": 9.75, "C": 8.0, "D": 7.0}) == pytest.approx(0.25)
    assert compute_top1_top2_gap(None) is None


def test_subgroups_and_temporal_coverage():
    assert classify_128_512_subgroup(full128_ok=True, full512_ok=False, cand512_ok=True) == "long_context_recovery_candidate"
    assert classify_128_512_subgroup(full128_ok=False, full512_ok=False, cand512_ok=True) == "both_full_wrong_compressed_right"
    assert classify_128_512_subgroup(full128_ok=True, full512_ok=True, cand512_ok=False) == "both_full_right_compressed_wrong"
    assert classify_128_512_subgroup(full128_ok=False, full512_ok=True, cand512_ok=False) == "only_512f_full_right_compressed_wrong"

    cov = summarize_temporal_coverage([0, 4, 2, 0, 2, 2])
    assert cov is not None
    assert cov["num_tgrids"] == pytest.approx(6.0)
    assert cov["zero_tgrid_frac"] == pytest.approx(2.0 / 6.0)
    assert cov["early_share"] == pytest.approx(0.4)
    assert cov["mid_share"] == pytest.approx(0.2)
    assert cov["late_share"] == pytest.approx(0.4)
    assert summarize_temporal_coverage(None) is None


def test_validate_prediction_records_rejects_inconsistent_correct_flag():
    meta = {("v1", "q1"): {"answer": "B"}}
    bad = {("v1", "q1"): {"answer": "B", "pred": "A", "correct": 1, "option_logits": {"A": 2.0, "B": 1.0, "C": 0.0, "D": 0.0}}}
    with pytest.raises(ValueError, match="Correctness flag mismatch"):
        validate_prediction_records(bad, meta, "bad_arm")


def test_end_to_end_synthetic_e1(tmp_path: Path):
    meta_rows = [
        {"video_id": "v1", "question_id": "q1", "answer": "A", "task_type": "Action Reasoning", "domain": "Life", "question": "Q1"},
        {"video_id": "v2", "question_id": "q2", "answer": "B", "task_type": "Object Reasoning", "domain": "Knowledge", "question": "Q2"},
    ]

    def rec(vid, qid, ans, pred, logits, kept_per_tgrid=None):
        return {
            "video_id": vid,
            "question_id": qid,
            "answer": ans,
            "pred": pred,
            "correct": int(pred == ans),
            "option_logits": logits,
            "kept_per_tgrid": kept_per_tgrid,
        }

    meta_p = _write_jsonl(tmp_path / "meta.jsonl", meta_rows)
    # q1: full128=1, full512=0, cand512=1 -> long_context_recovery_candidate (F0->C1)
    # q2: full128=1, full512=1, cand512=0 -> both_full_right_compressed_wrong (F1->C0)
    l_ok_a = {"A": 3.0, "B": 1.0, "C": 0.0, "D": 0.0}
    l_bad_b = {"A": 2.1, "B": 2.0, "C": 0.0, "D": 0.0}
    l_ok_b = {"A": 1.0, "B": 3.0, "C": 0.0, "D": 0.0}
    l_bad_a = {"A": 1.0, "B": 2.0, "C": 0.0, "D": 0.0}

    paths = {
        "meta": meta_p,
        "full128": _write_jsonl(tmp_path / "full128.jsonl", [rec("v1", "q1", "A", "A", l_ok_a), rec("v2", "q2", "B", "B", l_ok_b)]),
        "cand128": _write_jsonl(tmp_path / "cand128.jsonl", [rec("v1", "q1", "A", "A", l_ok_a), rec("v2", "q2", "B", "A", l_bad_b)]),
        "uniform128": _write_jsonl(tmp_path / "uni128.jsonl", [rec("v1", "q1", "A", "A", l_ok_a), rec("v2", "q2", "B", "B", l_ok_b)]),
        "full512": _write_jsonl(tmp_path / "full512.jsonl", [rec("v1", "q1", "A", "B", l_bad_a), rec("v2", "q2", "B", "B", l_ok_b)]),
        "cand_merge": _write_jsonl(tmp_path / "cm.jsonl", [rec("v1", "q1", "A", "A", l_ok_a, [2, 2, 2]), rec("v2", "q2", "B", "A", l_bad_b, [0, 3, 3])]),
        "cand_hard": _write_jsonl(tmp_path / "ch.jsonl", [rec("v1", "q1", "A", "A", l_ok_a), rec("v2", "q2", "B", "A", l_bad_b)]),
        "uniform512": _write_jsonl(tmp_path / "u512.jsonl", [rec("v1", "q1", "A", "A", l_ok_a), rec("v2", "q2", "B", "B", l_ok_b)]),
        "stc": _write_jsonl(tmp_path / "stc.jsonl", [rec("v1", "q1", "A", "A", l_ok_a), rec("v2", "q2", "B", "B", l_ok_b)]),
        "vmc": _write_jsonl(tmp_path / "vmc.jsonl", [rec("v1", "q1", "A", "B", l_bad_a), rec("v2", "q2", "B", "B", l_ok_b)]),
        "flux": _write_jsonl(tmp_path / "flux.jsonl", [rec("v1", "q1", "A", "A", l_ok_a), rec("v2", "q2", "B", "B", l_ok_b)]),
    }
    report = analyze_compression_flips(paths, near_tie_threshold=0.5)
    assert report["subgroup_128_512_counts"]["long_context_recovery_candidate"] == 1
    assert report["subgroup_128_512_counts"]["both_full_right_compressed_wrong"] == 1
    assert report["diagnostic_subset"]["num_videos"] == 2
    assert report["diagnostic_subset"]["num_flip_questions"] == 2
    md = render_e1_markdown(report)
    assert "Experiment E1" in md
    assert "v1/q1" in md
    assert "v2/q2" in md


def test_archived_dev32_paths_run_if_present():
    if all(p.is_file() for p in DEFAULT_E1_PATHS.values()):
        report = analyze_compression_flips(DEFAULT_E1_PATHS)
        assert report["num_questions"] == 96
        assert report["transitions_512f_vs_full512"]["cand_merge"]["f0_c1"] == 16
        assert report["transitions_512f_vs_full512"]["cand_merge"]["f1_c0"] == 9
        assert sum(row["n"] for row in report["paired_groups"]) == 96
        assert sum(row["cand_merge"] for row in report["paired_groups"]) == 52
        assert len({(q["video_id"], q["question_id"]) for q in report["all_questions"]}) == 96
