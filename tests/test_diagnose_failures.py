"""Unit tests for ``research.visual_memory.diagnose_failures``."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.diagnose_failures import (  # noqa: E402
    extract_disagreements,
    main as diagnose_main,
    score_failure_attribution,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _make_pred(
    qid: str,
    vid: str,
    ans: str,
    pred: str,
    *,
    kept: int,
    kv_mib: float = 50.0,
    kept_per_tgrid: list[int] | None = None,
    vit_encoded_tgrids: list[int] | None = None,
) -> dict[str, Any]:
    logits = {"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0}
    logits[pred] = 3.5
    row: dict[str, Any] = {
        "question_id": qid,
        "video_id": vid,
        "answer": ans,
        "pred": pred,
        "correct": int(pred == ans),
        "kept_vis_tokens": kept,
        "kv_mib": kv_mib,
        "option_entropy": 0.4,
        "option_logits": logits,
    }
    if kept_per_tgrid is not None:
        row["kept_per_tgrid"] = kept_per_tgrid
    if vit_encoded_tgrids is not None:
        row["vit_encoded_tgrids"] = vit_encoded_tgrids
    return row


def test_extract_disagreements_priority_and_metrics(tmp_path: Path) -> None:
    manifest = _write_jsonl(
        tmp_path / "manifest.jsonl",
        [
            {
                "question_id": "q1",
                "video_id": "v1",
                "duration": "long",
                "domain": "Knowledge",
                "sub_category": "History",
                "task_type": "Action Reasoning",
                "question": "What happened first?",
                "options": ["A. X", "B. Y", "C. Z", "D. W"],
                "answer": "A",
                "frame_paths": [f"f{i}.jpg" for i in range(8)],
            },
            {
                "question_id": "q2",
                "video_id": "v1",
                "duration": "long",
                "domain": "Knowledge",
                "sub_category": "History",
                "task_type": "Object Recognition",
                "question": "What color is the shirt?",
                "options": ["A. Red", "B. Blue", "C. Green", "D. Black"],
                "answer": "B",
                "frame_paths": [f"f{i}.jpg" for i in range(8)],
            },
            {
                "question_id": "q3",
                "video_id": "v2",
                "duration": "long",
                "domain": "Film",
                "sub_category": "Drama",
                "task_type": "Plot Summary",
                "question": "Who entered last?",
                "options": ["A. Amy", "B. Bob", "C. Cat", "D. Dan"],
                "answer": "C",
                "frame_paths": [f"f{i}.jpg" for i in range(8)],
            },
            {
                "question_id": "q4",
                "video_id": "v2",
                "duration": "long",
                "domain": "Film",
                "sub_category": "Drama",
                "task_type": "Plot Summary",
                "question": "All agree question",
                "options": ["A. 1", "B. 2", "C. 3", "D. 4"],
                "answer": "D",
                "frame_paths": [f"f{i}.jpg" for i in range(8)],
            },
        ],
    )

    p_full = _write_jsonl(
        tmp_path / "full.jsonl",
        [
            _make_pred("q1", "v1", "A", "A", kept=320, kv_mib=100.0),
            _make_pred("q2", "v1", "B", "B", kept=320, kv_mib=100.0),
            _make_pred("q3", "v2", "C", "A", kept=320, kv_mib=100.0),
            _make_pred("q4", "v2", "D", "D", kept=320, kv_mib=100.0),
        ],
    )
    # q1: Stream25 wrong (P1); q2: Stream25 right, STC_g25 wrong (P2); q3: Full wrong, Stream25 right (P3); q4: all D.
    p_stream = _write_jsonl(
        tmp_path / "stream25.jsonl",
        [
            _make_pred("q1", "v1", "A", "B", kept=80, kv_mib=30.0),
            _make_pred("q2", "v1", "B", "B", kept=80, kv_mib=30.0),
            _make_pred("q3", "v2", "C", "C", kept=76, kv_mib=29.0),
            _make_pred("q4", "v2", "D", "D", kept=80, kv_mib=30.0),
        ],
    )
    p_stc = _write_jsonl(
        tmp_path / "stc25.jsonl",
        [
            _make_pred("q1", "v1", "A", "A", kept=78, kv_mib=29.5),
            _make_pred("q2", "v1", "B", "D", kept=78, kv_mib=29.5),
            _make_pred("q3", "v2", "C", "A", kept=78, kv_mib=29.5),
            _make_pred("q4", "v2", "D", "D", kept=78, kv_mib=29.5),
        ],
    )

    out_dir = tmp_path / "diag_out"
    cases, summary = extract_disagreements(
        manifest_path=manifest,
        run_specs=[("Full", p_full), ("Stream25", p_stream), ("STC_g25", p_stc)],
        core_methods=["Full", "Stream25", "STC_g25"],
        out_dir=out_dir,
    )

    assert summary["total_questions"] == 4
    assert summary["disagreement_count"] == 3
    assert [c["question_id"] for c in cases] == ["q1", "q2", "q3"]
    assert [c["priority_tag"] for c in cases] == [
        "P1_Full_ok_Stream_bad",
        "P2_Full_ok_STC_bad",
        "P3_Full_bad_Comp_ok",
    ]
    assert cases[0]["methods"]["Stream25"]["logit_margin"] == pytest.approx(2.5)
    assert cases[0]["evidence_frame_spans"] == []
    assert summary["method_stats"]["Stream25"]["kept_min"] == 76
    assert summary["method_stats"]["Stream25"]["kept_max"] == 80
    assert (out_dir / "disagreement_cases.jsonl").is_file()
    assert (out_dir / "DISAGREEMENT_CASES.md").is_file()


def test_score_failure_attribution_all_four_categories(tmp_path: Path) -> None:
    annotations = _write_jsonl(
        tmp_path / "ann.jsonl",
        [
            {"question_id": "q_drop", "video_id": "v1", "evidence_frame_spans": [[2, 3]], "evidence_type": "single_moment"},
            {"question_id": "q_cache", "video_id": "v1", "evidence_frame_spans": [[4, 5]], "evidence_type": "single_moment"},
            {"question_id": "q_retain", "video_id": "v2", "evidence_frame_spans": [[0, 1]], "evidence_type": "single_moment"},
            {"question_id": "q_global", "video_id": "v2", "evidence_frame_spans": [], "evidence_type": "global_summary"},
        ],
    )

    # 8 frames -> 4 tgrids (0..3). Spans: [2,3]->tgrid 1, [4,5]->tgrid 2, [0,1]->tgrid 0.
    p_full = _write_jsonl(
        tmp_path / "full.jsonl",
        [
            _make_pred("q_drop", "v1", "A", "A", kept=32, kept_per_tgrid=[8, 8, 8, 8]),
            _make_pred("q_cache", "v1", "B", "B", kept=32, kept_per_tgrid=[8, 8, 8, 8]),
            _make_pred("q_retain", "v2", "C", "C", kept=32, kept_per_tgrid=[8, 8, 8, 8]),
            _make_pred("q_global", "v2", "D", "D", kept=32, kept_per_tgrid=[8, 8, 8, 8]),
        ],
    )
    p_cand = _write_jsonl(
        tmp_path / "cand.jsonl",
        [
            # tgrid 1 has 0 tokens -> evidence_dropped
            _make_pred("q_drop", "v1", "A", "B", kept=8, kept_per_tgrid=[4, 0, 2, 2], vit_encoded_tgrids=[0, 1, 2, 3]),
            # tgrid 2 has 2 tokens, but tgrid 2 was NOT encoded (cached) -> evidence_vit_cached
            _make_pred("q_cache", "v1", "B", "C", kept=8, kept_per_tgrid=[2, 2, 2, 2], vit_encoded_tgrids=[0, 1, 3]),
            # tgrid 0 has 4 tokens and WAS encoded -> retained_still_wrong
            _make_pred("q_retain", "v2", "C", "A", kept=8, kept_per_tgrid=[4, 2, 1, 1], vit_encoded_tgrids=[0, 1, 2, 3]),
            # global_summary -> global_or_unannotated
            _make_pred("q_global", "v2", "D", "A", kept=8, kept_per_tgrid=[2, 2, 2, 2], vit_encoded_tgrids=[0, 2]),
        ],
    )

    out_dir = tmp_path / "score_out"
    report = score_failure_attribution(
        annotations_path=annotations,
        run_specs=[("Full", p_full), ("STC_g25", p_cand)],
        out_dir=out_dir,
    )
    counts = report["methods"]["STC_g25"]["ref_ok_method_bad_by_category"]
    assert counts["evidence_dropped"] == 1
    assert counts["evidence_vit_cached"] == 1
    assert counts["retained_still_wrong"] == 1
    assert counts["global_or_unannotated"] == 1
    assert (out_dir / "failure_attribution.json").is_file()
    assert (out_dir / "FAILURE_ATTRIBUTION.md").is_file()

    rc = diagnose_main(
        [
            "score",
            "--annotations",
            str(annotations),
            "--runs",
            f"Full={p_full},STC_g25={p_cand}",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0


def test_score_multi_segment_partial_drop_counts_as_evidence_dropped(tmp_path: Path) -> None:
    annotations = _write_jsonl(
        tmp_path / "ann_multi.jsonl",
        [
            {
                "question_id": "q_multi",
                "video_id": "v1",
                "evidence_frame_spans": [[0, 1], [4, 5]],
                "evidence_type": "multi_segment",
            },
        ],
    )
    p_full = _write_jsonl(
        tmp_path / "full.jsonl",
        [_make_pred("q_multi", "v1", "A", "A", kept=32, kept_per_tgrid=[8, 8, 8, 8])],
    )
    # First span (tgrid 0) has 4 tokens, second span (tgrid 2) has 0 -> must be evidence_dropped.
    p_cand = _write_jsonl(
        tmp_path / "cand.jsonl",
        [_make_pred("q_multi", "v1", "A", "B", kept=8, kept_per_tgrid=[4, 4, 0, 0])],
    )
    report = score_failure_attribution(
        annotations_path=annotations,
        run_specs=[("Full", p_full), ("Stream25", p_cand)],
        out_dir=tmp_path / "out_multi",
    )
    counts = report["methods"]["Stream25"]["ref_ok_method_bad_by_category"]
    assert counts["evidence_dropped"] == 1
    assert counts["retained_still_wrong"] == 0
    assert report["cases"][0]["per_span_kept"] == [4, 0]
