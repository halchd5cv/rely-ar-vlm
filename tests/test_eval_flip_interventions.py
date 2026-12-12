"""Unit tests for E2-E4 causal flip-intervention suite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from research.visual_memory.cloud_vlm import build_mcqa_prompt
from research.visual_memory.eval_flip_interventions import (
    DEFAULT_SUBSET_JSON,
    _compute_video_rope_position_ids,
    _video_type_ids,
    build_cyclic_option_permutations,
    build_progressive_distractor_indices,
    build_temporal_segment_indices,
    compact_visual_position_ids,
    load_flip_subset,
    main,
    select_matched_k_random_indices,
)


def test_rebuilt_prompt_passes_required_rope_types():
    def rope(input_ids, mm_token_type_ids):
        assert mm_token_type_ids.shape == input_ids.shape
        return mm_token_type_ids, None

    for tokens in ([10, 99, 99, 11], [10, 99, 99, 12, 13]):
        ids = np.array([tokens])
        result = _compute_video_rope_position_ids(
            rope, input_ids=ids, attention_mask=np.ones_like(ids),
            video_grid_thw=None, mm_token_type_ids=_video_type_ids(ids, 99),
        )
        assert result.tolist() == [[0, 2, 2] + [0] * (len(tokens) - 3)]


def test_build_cyclic_option_permutations_strips_prefixes():
    perms = build_cyclic_option_permutations(
        ["A. red", "B. blue", "C: green", "D) yellow"],
        "B",
    )
    assert len(perms) == 4
    assert perms[0]["options"] == ["A. red", "B. blue", "C. green", "D. yellow"]
    assert perms[0]["answer"] == "B"
    # shift=1: old index 1 ("blue") moves to position 2 ("C")
    assert perms[1]["options"] == ["A. yellow", "B. red", "C. blue", "D. green"]
    assert perms[1]["answer"] == "C"
    # Ensure build_mcqa_prompt does not produce duplicate prefixes
    prompt = build_mcqa_prompt("What color?", perms[2]["options"])
    assert perms[2]["answer"] == "D"
    assert "A. B." not in prompt
    assert "A. green" in prompt
    assert "D. blue" in prompt


def test_temporal_segments_and_progressive_distractors():
    segs = build_temporal_segment_indices(total_vis=64, num_tgrids=16, num_segments=8)
    assert len(segs) == 8
    assert sum(int(s.size) for s in segs) == 64
    assert np.array_equal(np.concatenate(segs), np.arange(64))

    prog = build_progressive_distractor_indices(segs, best_seg_id=3, add_counts=(0, 1, 3, 7))
    assert [k for k, _ in prog] == [0, 1, 3, 7]
    assert [int(idx.size) for _, idx in prog] == [8, 16, 32, 64]
    for _, idx in prog:
        assert np.all(np.diff(idx) > 0)
        assert set(segs[3].tolist()).issubset(set(idx.tolist()))


def test_select_matched_k_random_indices_deterministic():
    a = select_matched_k_random_indices(100, 20, seed=42)
    b = select_matched_k_random_indices(100, 20, seed=42)
    c = select_matched_k_random_indices(100, 20, seed=43)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.size == 20
    assert np.all(np.diff(a) > 0)


def test_compact_visual_position_ids_3d_mrope():
    # Sequence: 2 pre-text + 8 visual (4 tgrids x 2 patches) + 3 post-text = 13 tokens
    # Visual temporal coords: [2, 2, 3, 3, 4, 4, 5, 5], spatial H=[0,1]*4, W=[1,0]*4
    t_row = np.array([0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8], dtype=np.int64)
    h_row = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 6, 7, 8], dtype=np.int64)
    w_row = np.array([0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 6, 7, 8], dtype=np.int64)
    pos = np.stack([t_row, h_row, w_row], axis=0)[:, None, :]  # (3, 1, 13)
    vis_mask = np.array([False, False] + [True] * 8 + [False, False, False])
    # Keep tgrid 0 (tokens 2,3) and tgrid 3 (tokens 8,9) -> 2+4+3 = 9 tokens
    keep_mask = np.array([True, True, True, True, False, False, False, False, True, True, True, True, True])

    comp = compact_visual_position_ids(pos, vis_mask, keep_mask)
    assert comp.shape == (3, 1, 9)
    # Visual temporal coords compacted from [2,2,5,5] to [2,2,3,3]
    assert comp[0, 0, 2:6].tolist() == [2, 2, 3, 3]
    # Spatial H and W preserved untouched
    assert comp[1, 0, 2:6].tolist() == [0, 1, 0, 1]
    assert comp[2, 0, 2:6].tolist() == [1, 0, 1, 0]
    # Post-text shifted contiguously from [6,7,8] to [4,5,6]
    assert comp[0, 0, 6:9].tolist() == [4, 5, 6]
    assert comp[1, 0, 6:9].tolist() == [4, 5, 6]


def test_load_flip_subset_and_dry_run(tmp_path: Path):
    subset_data = {
        "questions": [
            {"video_id": "v1", "question_id": "q1", "quadrant": "f0_c1", "subgroup_128_512": "long_context_recovery_candidate"},
            {"video_id": "v2", "question_id": "q2", "quadrant": "f1_c0", "subgroup_128_512": "only_512f_full_right_compressed_wrong"},
        ]
    }
    subset_p = tmp_path / "subset.json"
    subset_p.write_text(json.dumps(subset_data), encoding="utf-8")

    manifest_rows = [
        {"video_id": "v1", "question_id": "q1", "answer": "A", "task_type": "Action", "question": "Q1", "options": ["a", "b", "c", "d"], "frame_paths": []},
        {"video_id": "v1", "question_id": "q_other", "answer": "B", "task_type": "Action", "question": "Qo", "options": ["a", "b", "c", "d"], "frame_paths": []},
        {"video_id": "v2", "question_id": "q2", "answer": "C", "task_type": "Object", "question": "Q2", "options": ["a", "b", "c", "d"], "frame_paths": []},
    ]
    manifest_p = tmp_path / "manifest.jsonl"
    manifest_p.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    items = load_flip_subset(subset_p, manifest_p)
    assert len(items) == 2
    assert {it["question_id"]: it["quadrant"] for it in items} == {"q1": "f0_c1", "q2": "f1_c0"}

    out_dir = tmp_path / "dry_out"
    rc = main(["--mode", "dry-run", "--subset-json", str(subset_p), "--manifest", str(manifest_p), "--out-dir", str(out_dir)])
    assert rc == 0
    for fn in ("e2_budget_ladder.jsonl", "e2_window_isolation.jsonl", "e3_controls.jsonl", "e4_mrope_and_padding.jsonl", "summary_e2_e4.json", "SUMMARY_E2_E4.md"):
        assert (out_dir / fn).is_file()
    summary = json.loads((out_dir / "summary_e2_e4.json").read_text(encoding="utf-8"))
    assert summary["num_questions"] == 2
    assert summary["num_videos"] == 2


def test_real_e1_subset_dry_run(tmp_path: Path):
    if DEFAULT_SUBSET_JSON.is_file():
        out_dir = tmp_path / "e1_dry"
        rc = main(["--mode", "dry-run", "--subset-json", str(DEFAULT_SUBSET_JSON), "--out-dir", str(out_dir)])
        assert rc == 0
        summary = json.loads((out_dir / "summary_e2_e4.json").read_text(encoding="utf-8"))
        assert summary["num_videos"] == 18
        assert summary["num_questions"] == 25


def test_fixed_and_random_controls_are_label_independent():
    from research.visual_memory.eval_flip_interventions import window_controls
    segs = build_temporal_segment_indices(64, 8, num_segments=8)
    def controls(best):
        return {arm: (anchor, idx.tolist()) for arm, anchor, idx in window_controls(segs, best, "v")
                if not arm.startswith("best")}
    assert controls(1) == controls(7)
    assert controls(1)["fixed_plus_7"][1] == list(range(64))


def test_nested_grids_and_donor_preserve_evidence():
    from research.visual_memory.eval_flip_interventions import nested_grid_controls, donor_padding
    grids = list(dict(nested_grid_controls(512, 256)).values())
    assert [len(g) for g in grids] == [64, 128, 256, 512]
    assert all(set(a) < set(b) for a, b in zip(grids, grids[1:]))
    src = np.arange(8)
    donor = np.array([11, 12, 13, 14])
    out = donor_padding(src, donor, np.array([2, 3]))
    assert out.tolist() == [11, 11, 2, 3, 13, 13, 14, 14]
    assert donor.tolist() == [11, 12, 13, 14]
