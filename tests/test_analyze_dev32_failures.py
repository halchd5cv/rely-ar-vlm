"""Unit tests for research.visual_memory.analyze_dev32_failures."""

from __future__ import annotations

import json
from pathlib import Path

from research.visual_memory.analyze_dev32_failures import classify_candidate_error, main as analyze_main


def test_classify_candidate_error_taxonomy() -> None:
    assert (
        classify_candidate_error(
            cand_merge_correct=True,
            cand_hard_correct=False,
            full512_correct=False,
            uniform_correct=False,
            stc_correct=False,
            vmc_correct=False,
            flux_correct=False,
        )
        == "correct"
    )
    assert (
        classify_candidate_error(
            cand_merge_correct=False,
            cand_hard_correct=True,
            full512_correct=True,
            uniform_correct=False,
            stc_correct=False,
            vmc_correct=False,
            flux_correct=False,
        )
        == "merge_pollution_verified"
    )
    assert (
        classify_candidate_error(
            cand_merge_correct=False,
            cand_hard_correct=False,
            full512_correct=True,
            uniform_correct=False,
            stc_correct=True,
            vmc_correct=False,
            flux_correct=False,
        )
        == "selection_loss_full512_right"
    )
    assert (
        classify_candidate_error(
            cand_merge_correct=False,
            cand_hard_correct=False,
            full512_correct=False,
            uniform_correct=False,
            stc_correct=False,
            vmc_correct=True,
            flux_correct=False,
        )
        == "selection_or_noise_other_compressed_right"
    )
    assert (
        classify_candidate_error(
            cand_merge_correct=False,
            cand_hard_correct=False,
            full512_correct=False,
            uniform_correct=False,
            stc_correct=False,
            vmc_correct=False,
            flux_correct=False,
        )
        == "uncertain_all_wrong"
    )


def test_analyze_dev32_failures_cli(tmp_path: Path) -> None:
    meta_rows = [
        {"video_id": "v1", "question_id": "q1", "domain": "Knowledge", "task_type": "Counting", "answer": "A", "question": "How many?"},
        {"video_id": "v1", "question_id": "q2", "domain": "Knowledge", "task_type": "Reasoning", "answer": "B", "question": "Why?"},
        {"video_id": "v2", "question_id": "q3", "domain": "Sports", "task_type": "Counting", "answer": "C", "question": "Who scored?"},
    ]
    meta_path = tmp_path / "meta.jsonl"
    meta_path.write_text("\n".join(json.dumps(r) for r in meta_rows) + "\n", encoding="utf-8")

    def _write_preds(name: str, corrects: list[int]) -> Path:
        p = tmp_path / f"{name}.jsonl"
        rows = []
        for mr, c in zip(meta_rows, corrects):
            ans = mr["answer"]
            rows.append(
                {
                    "video_id": mr["video_id"],
                    "question_id": mr["question_id"],
                    "correct": c,
                    "pred": ans if c else "D",
                    "option_logits": {ans: 2.0 if c else 1.0, "D": 1.5 if not c else 0.0},
                    "option_entropy": 0.5,
                }
            )
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        return p

    out_dir = tmp_path / "out"
    rc = analyze_main(
        [
            "--meta", str(meta_path),
            "--cand-merge", str(_write_preds("cm", [1, 0, 0])),
            "--cand-hard", str(_write_preds("ch", [0, 1, 0])),
            "--uniform", str(_write_preds("un", [0, 0, 0])),
            "--full512", str(_write_preds("f5", [1, 1, 0])),
            "--stc", str(_write_preds("st", [1, 0, 1])),
            "--vmc", str(_write_preds("vm", [1, 0, 0])),
            "--flux", str(_write_preds("fl", [1, 0, 0])),
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "failure_summary.json").read_text(encoding="utf-8"))
    assert summary["merge_gain_verified"] == 1
    assert summary["candidate_error_taxonomy"]["merge_pollution_verified"] == 1
    assert summary["candidate_error_taxonomy"]["selection_or_noise_other_compressed_right"] == 1
    assert (out_dir / "FAILURE_DECOMPOSITION.md").is_file()
