"""Unit and dry-run integration tests for ``research.visual_memory.eval_native_videos``."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.compare_runs import compare_prediction_files  # noqa: E402
from research.visual_memory.eval_native_videos import (  # noqa: E402
    _build_dry_run_components,
    _build_timestamps_from_grid,
    _compute_kept_per_tgrid,
    _infer_kept_visual_tokens,
    _infer_post_merge_hw,
    build_4d_causal_logw_attention_mask_np,
    effective_method_label,
    evaluate_native_videos_items,
    main as eval_native_videos_main,
    merge_dropped_into_kept_intra_tgrid_np,
    select_uniform_temporal_indices_np,
)
from research.visual_memory.run_probes import (  # noqa: E402
    select_streaming_zero_probe,
    select_streaming_zero_probe_with_scores,
)
from research.visual_memory.run_stage1_diagnostics import (  # noqa: E402
    DIAG_ARMS,
    compute_merge_spatial_geometry,
    main as run_stage1_diagnostics_main,
    select_within_tgrid_fixed_quota,
)


def test_select_uniform_temporal_indices_and_grid_timestamps() -> None:
    idx = select_uniform_temporal_indices_np(10, 4)
    assert idx.tolist() == [0, 3, 6, 9]
    assert np.array_equal(select_uniform_temporal_indices_np(5, 8), np.arange(5, dtype=np.int64))
    assert select_uniform_temporal_indices_np(5, 0).size == 0

    ts = _build_timestamps_from_grid(24, np.array([[3, 4, 2]], dtype=np.int64))
    assert ts.shape == (24,)
    assert ts[:8].tolist() == [0.0] * 8
    assert ts[8:16].tolist() == [1.0] * 8
    assert ts[16:24].tolist() == [2.0] * 8

    n_tg, counts = _compute_kept_per_tgrid(24, np.array([0, 7, 16, 23], dtype=np.int64), np.array([[3, 4, 2]]))
    assert n_tg == 3
    assert counts == [2, 0, 2]
    n_tg_full, counts_full = _compute_kept_per_tgrid(24, None, np.array([[3, 4, 2]]))
    assert n_tg_full == 3
    assert counts_full == [8, 8, 8]


def test_infer_kept_visual_tokens_uses_native_stats_and_out_seq_len() -> None:
    out = type(
        "Out",
        (),
        {"logits": np.zeros((1, 1, 20), dtype=np.float32), "out_seq_len": 960, "native_stats": {"kept_vis_tokens": 950}},
    )()
    assert _infer_kept_visual_tokens(out, input_seq_len=3850, total_vis_tokens=3800) == 950


def test_evaluate_native_videos_streaming_uniform_and_non_finite() -> None:
    model, processor, items = _build_dry_run_components(num_frames=16)  # 8 grids x 8 = 64 vis tokens
    seen_calls: list[dict[str, Any]] = []
    orig_forward = model.forward

    def spy_forward(**kwargs: Any) -> Any:
        seen_calls.append(kwargs)
        return orig_forward(**kwargs)

    model.forward = spy_forward  # type: ignore[method-assign]

    rec_s, sum_s = evaluate_native_videos_items(
        items=items[:2],
        model=model,
        processor=processor,
        method="StreamingZeroProbe",
        budget_ratio=0.25,
        use_submods=False,
        load_pil_frames=False,
    )
    assert len(rec_s) == 2
    assert seen_calls[0]["method"] == "StreamingZeroProbe"
    assert rec_s[0]["kept_vis_tokens"] == 16
    assert rec_s[0]["num_tgrids"] == 8
    assert len(rec_s[0]["kept_per_tgrid"]) == 8
    assert sum(rec_s[0]["kept_per_tgrid"]) == rec_s[0]["kept_vis_tokens"]
    assert rec_s[0]["actual_retention_ratio"] == pytest.approx(0.25)
    assert sum_s["mean_kept_vis_tokens"] == pytest.approx(16.0)

    rec_u, sum_u = evaluate_native_videos_items(
        items=items[:2],
        model=model,
        processor=processor,
        method="UniformTemporalPruner",
        budget_ratio=0.50,
        use_submods=False,
        load_pil_frames=False,
    )
    assert rec_u[0]["kept_vis_tokens"] == 32
    assert rec_u[0]["num_tgrids"] == 8
    assert sum(rec_u[0]["kept_per_tgrid"]) == 32
    assert sum_u["mean_actual_retention_ratio"] == pytest.approx(0.50)

    def nan_forward(**kwargs: Any) -> Any:
        seq_len = int(kwargs["input_ids"].shape[1])
        logits = np.zeros((1, 1, 20), dtype=np.float32)
        logits[0, -1, 10] = float("nan")
        return type("Out", (), {"logits": logits, "past_key_values": None, "out_seq_len": seq_len})()

    model.forward = nan_forward  # type: ignore[method-assign]
    rec_nan, sum_nan = evaluate_native_videos_items(
        items=items[:1],
        model=model,
        processor=processor,
        method="FullVideoNative",
        budget_ratio=0.25,
        use_submods=False,
        load_pil_frames=False,
    )
    assert rec_nan[0]["non_finite_logits"] is True
    assert rec_nan[0]["pred"] == "INVALID"
    assert sum_nan["non_finite_count"] == 1


def test_cli_dry_run_and_compare_runs_compatibility(tmp_path: Path) -> None:
    stream_dir = tmp_path / "streaming_050"
    uni_dir = tmp_path / "uniform_050"

    assert eval_native_videos_main(
        ["--mode", "dry-run", "--method", "StreamingZeroProbe", "--budget-ratio", "0.50", "--out-dir", str(stream_dir)]
    ) == 0
    assert eval_native_videos_main(
        ["--mode", "dry-run", "--method", "UniformTemporalPruner", "--budget-ratio", "0.50", "--out-dir", str(uni_dir)]
    ) == 0

    report = compare_prediction_files(
        primary_path=stream_dir / "predictions.jsonl",
        primary_method="StreamingZeroProbe",
        baseline_specs=[(uni_dir / "predictions.jsonl", "UniformTemporalPruner")],
        budget_ratio=0.50,
        n_boot=200,
        seed=7,
    )
    assert report["num_questions"] == 6
    comp = report["comparisons"]["StreamingZeroProbe_vs_UniformTemporalPruner"]
    assert comp["primary_correct"] == 3
    assert comp["baseline_correct"] == 3
    assert "perm_p_holm" in comp
    summary_data = json.loads((stream_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_data["method"] == "StreamingZeroProbe"


def test_intra_tgrid_merge_centroid_threshold_and_4d_logw_mask() -> None:
    # 2 tgrids, 3 tokens per grid = 6 tokens total, dim = 2.
    # Grid 0: token 0 kept [1, 0]; token 1 similar [1, 0.2] (cos~0.98 >= 0.5 -> merge);
    #         token 2 orthogonal [0, 1] (cos=0.0 < 0.5 -> skip).
    # Grid 1: token 3 kept [0, 1]; token 4 similar [0.1, 1] -> merge; token 5 kept [1, 0].
    feats = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.2],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.1, 1.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )
    kept_idx = np.array([0, 3, 5], dtype=np.int64)
    merged, weights, n_merged = merge_dropped_into_kept_intra_tgrid_np(
        feats, kept_idx, num_tgrids=2, merge_threshold=0.5
    )
    assert n_merged == 2
    assert weights.tolist() == pytest.approx([2.0, 2.0, 1.0])
    assert int(weights.sum()) == len(kept_idx) + n_merged
    assert merged.shape == (3, 2)
    assert merged[0].tolist() == pytest.approx([1.0, 0.1])
    assert merged[1].tolist() == pytest.approx([0.05, 1.0])
    assert merged[2].tolist() == pytest.approx([1.0, 0.0])

    # 4D causal + log(w) mask on seq_len=5 (visual positions 0, 1, 2; text 3, 4).
    mask = build_4d_causal_logw_attention_mask_np(5, [0, 1, 2], weights)
    assert mask.shape == (1, 1, 5, 5)
    # Query at text pos 4 can attend to all keys: gets log(2) at 0, 1 and 0.0 at 2, 3, 4.
    assert mask[0, 0, 4, 0] == pytest.approx(np.log(2.0))
    assert mask[0, 0, 4, 1] == pytest.approx(np.log(2.0))
    assert mask[0, 0, 4, 2] == pytest.approx(0.0)
    assert mask[0, 0, 4, 3] == pytest.approx(0.0)
    # Strict causality: query 1 cannot attend to key 2.
    assert mask[0, 0, 1, 2] < -1e8


def test_merge_ablation_dry_run_three_modes_compare_runs_compatible(tmp_path: Path) -> None:
    d_hard = tmp_path / "hard_drop_025"
    d_merge = tmp_path / "merge_only_025"
    d_logw = tmp_path / "merge_logw_025"

    for mode, out_d in (
        ("hard_drop", d_hard),
        ("merge_only", d_merge),
        ("merge_with_logw", d_logw),
    ):
        assert eval_native_videos_main(
            [
                "--mode",
                "dry-run",
                "--method",
                "StreamingZeroProbe",
                "--budget-ratio",
                "0.25",
                "--merge-mode",
                mode,
                "--merge-threshold",
                "0.0",
                "--out-dir",
                str(out_d),
            ]
        ) == 0

    s_merge = json.loads((d_merge / "summary.json").read_text(encoding="utf-8"))
    s_logw = json.loads((d_logw / "summary.json").read_text(encoding="utf-8"))
    assert s_merge["method"] == "StreamingZeroProbe_merge_only"
    assert s_logw["method"] == "StreamingZeroProbe_merge_with_logw"
    assert s_merge["mean_merged_dropped_tokens"] > 0
    assert s_logw["mean_anchor_weight"] > 1.0

    report = compare_prediction_files(
        primary_path=d_logw / "predictions.jsonl",
        primary_method="StreamingZeroProbe_merge_with_logw",
        baseline_specs=[
            (d_hard / "predictions.jsonl", "StreamingZeroProbe"),
            (d_merge / "predictions.jsonl", "StreamingZeroProbe_merge_only"),
        ],
        budget_ratio=0.25,
        n_boot=200,
        seed=7,
    )
    assert "StreamingZeroProbe_merge_with_logw_vs_StreamingZeroProbe" in report["comparisons"]
    assert "StreamingZeroProbe_merge_with_logw_vs_StreamingZeroProbe_merge_only" in report["comparisons"]


def test_zero_bias_control_preserves_merge_budget_and_causality(tmp_path: Path) -> None:
    for mode in ("merge_only", "merge_zero_bias"):
        assert eval_native_videos_main([
            "--mode", "dry-run", "--method", "StreamingZeroProbe",
            "--budget-ratio", "0.25", "--merge-mode", mode,
            "--merge-threshold", "0.0", "--out-dir", str(tmp_path / mode),
        ]) == 0
    left = [json.loads(line) for line in (tmp_path / "merge_only" / "predictions.jsonl").read_text().splitlines()]
    right = [json.loads(line) for line in (tmp_path / "merge_zero_bias" / "predictions.jsonl").read_text().splitlines()]
    assert len(left) == len(right)
    for a, b in zip(left, right):
        for key in ("kept_vis_tokens", "kept_per_tgrid", "merged_dropped_tokens", "mean_anchor_weight"):
            assert a[key] == b[key]
        assert b["method"] == "StreamingZeroProbe_merge_zero_bias"
    mask = build_4d_causal_logw_attention_mask_np(5, [0, 2], np.ones(2))
    assert np.all(mask[0, 0][np.tril_indices(5)] == 0)
    assert np.all(mask[0, 0][np.triu_indices(5, 1)] < -1e8)


def test_spatial_coverage_selector_covers_all_2x2_blocks_and_is_strict_causal() -> None:
    # 2 frames x (6x10 = 60 tokens per frame = 120 tokens), budget=30 (avg 15/frame = 15 2x2 blocks).
    # Create a clumped frame where top-left blocks have strong orthogonal anomalies and rest are mild.
    rng = np.random.default_rng(123)
    feats = np.tile(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (120, 1))
    feats += rng.normal(0.0, 0.01, size=feats.shape).astype(np.float32)
    # Clump high orthogonal signals inside top-left 2x2 block (rows 0..1, cols 0..1) on both frames.
    for f_off in (0, 60):
        for y in (0, 1):
            for x in (0, 1):
                idx = f_off + y * 10 + x
                feats[idx] = 0.0
                feats[idx, 1 + (y * 2 + x)] = 5.0
    ts = np.repeat(np.array([0.0, 1.0], dtype=np.float32), 60)

    kept_base = select_streaming_zero_probe(feats, ts, budget=30, spatial_block_size=0)
    kept_base_default = select_streaming_zero_probe(feats, ts, budget=30)
    assert np.array_equal(kept_base, kept_base_default)

    kept_sp = select_streaming_zero_probe(
        feats, ts, budget=30, spatial_block_size=2, spatial_grid_hw=(6, 10)
    )
    assert kept_sp.size == 30

    # Verify all 15 2x2 blocks are covered on frame 0 and frame 1 with spatial_block_size=2.
    for f_idx in (0, 1):
        sub_sp = kept_sp[(kept_sp >= f_idx * 60) & (kept_sp < (f_idx + 1) * 60)] - f_idx * 60
        blocks_sp = {((int(p) // 10) // 2, (int(p) % 10) // 2) for p in sub_sp}
        assert len(blocks_sp) == 15

    # Strict causality: identical prefix produces identical kept indices at the end of frame 0,
    # even when frame 1 differs completely.
    feats_alt = feats.copy()
    feats_alt[60:] = rng.normal(size=(60, 8)).astype(np.float32)
    kept_p1 = select_streaming_zero_probe(
        feats[:60], ts[:60], budget=15, spatial_block_size=2, spatial_grid_hw=(6, 10)
    )
    kept_p2 = select_streaming_zero_probe(
        feats_alt[:60], ts[:60], budget=15, spatial_block_size=2, spatial_grid_hw=(6, 10)
    )
    assert np.array_equal(kept_p1, kept_p2)


def test_spatial_block_size_cli_dry_run_and_helpers(tmp_path: Path) -> None:
    assert effective_method_label("StreamingZeroProbe", "hard_drop", 0) == "StreamingZeroProbe"
    assert effective_method_label("StreamingZeroProbe", "hard_drop", 2) == "StreamingZeroProbe_spatial2x2"
    assert effective_method_label("StreamingZeroProbe", "merge_with_logw", 2) == "StreamingZeroProbe_spatial2x2_merge_with_logw"
    assert _infer_post_merge_hw(3840, np.array([[64, 12, 20]], dtype=np.int64)) == (6, 10)
    assert _infer_post_merge_hw(64, np.array([[8, 4, 2]], dtype=np.int64)) == (4, 2)

    out_sp = tmp_path / "spatial_025"
    assert eval_native_videos_main(
        [
            "--mode", "dry-run",
            "--method", "StreamingZeroProbe",
            "--budget-ratio", "0.25",
            "--spatial-block-size", "2",
            "--out-dir", str(out_sp),
        ]
    ) == 0
    summary = json.loads((out_sp / "summary.json").read_text(encoding="utf-8"))
    assert summary["method"] == "StreamingZeroProbe_spatial2x2"
    assert summary["spatial_block_size"] == 2
    rows = [json.loads(l) for l in (out_sp / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert all(r["method"] == "StreamingZeroProbe_spatial2x2" and r["spatial_block_size"] == 2 for r in rows)


def test_reverse_intra_frame_dedup_and_with_scores_parity() -> None:
    # Single frame of 6 identical vectors: forward (tril) gives token 0 higher novelty than tokens 1..5;
    # reverse (triu) gives the last token (index 5) higher novelty than tokens 0..4.
    feats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (6, 1))
    ts = np.zeros(6, dtype=np.float32)

    kept_fwd, scores_fwd = select_streaming_zero_probe_with_scores(
        feats, ts, budget=2, intra_frame_dedup_order="forward"
    )
    kept_rev, scores_rev = select_streaming_zero_probe_with_scores(
        feats, ts, budget=2, intra_frame_dedup_order="reverse"
    )
    assert np.array_equal(kept_fwd, select_streaming_zero_probe(feats, ts, budget=2))
    assert np.array_equal(kept_rev, select_streaming_zero_probe(feats, ts, budget=2, intra_frame_dedup_order="reverse"))
    assert int(kept_fwd[0]) == 0
    assert int(kept_rev[-1]) == 5
    assert scores_fwd[0] > scores_fwd[5]
    assert scores_rev[5] > scores_rev[0]

    with pytest.raises(ValueError, match="intra_frame_dedup_order"):
        select_streaming_zero_probe(feats, ts, budget=2, intra_frame_dedup_order="invalid")

    # Verify select_within_tgrid_fixed_quota matches orig_stream when quotas match.
    rng = np.random.default_rng(19)
    feats2 = rng.normal(size=(24, 8)).astype(np.float32)
    ts2 = np.repeat(np.array([0.0, 1.0, 2.0], dtype=np.float32), 8)
    kept2, raw2 = select_streaming_zero_probe_with_scores(feats2, ts2, budget=9, spatial_block_size=0)
    quotas2 = [int(np.sum((kept2 >= t * 8) & (kept2 < (t + 1) * 8))) for t in range(3)]
    repro = select_within_tgrid_fixed_quota(raw2, quotas2, spatial_block_size=0, spatial_grid_hw=(4, 2))
    assert np.array_equal(repro, kept2)


def test_run_stage1_diagnostics_dry_run_and_merge_geom(tmp_path: Path) -> None:
    # Geometry check: 1 frame 4x2, keep (0,0) and (2,1), dropped (0,1) identical to (0,0) -> L2 dist 1.0, same 2x2 block.
    feats = np.zeros((8, 4), dtype=np.float32)
    feats[0, 0] = 1.0  # (0, 0)
    feats[1, 0] = 1.0  # (0, 1) -> merges into (0, 0), dist=1.0, same 2x2 block
    feats[5, 1] = 1.0  # (2, 1)
    geom = compute_merge_spatial_geometry(feats, np.array([0, 5]), (4, 2), num_tgrids=1, block_size=2, merge_threshold=0.5)
    assert geom["merged"] == pytest.approx(1.0)
    assert geom["mean_l2_dist"] == pytest.approx(1.0)
    assert geom["same_block_merged"] == pytest.approx(1.0)

    diag_dir = tmp_path / "stage1_dry"
    assert run_stage1_diagnostics_main(["--mode", "dry-run", "--out-dir", str(diag_dir)]) == 0
    report = json.loads((diag_dir / "stage1_diagnostics.json").read_text(encoding="utf-8"))
    assert report["num_questions"] == 6
    assert report["diagonal_reconciliation"]["c00_exact_match"] == 6
    assert (diag_dir / "STAGE1_DIAGNOSTICS.md").is_file()
    for arm_key, _ in DIAG_ARMS:
        assert (diag_dir / arm_key / "predictions.jsonl").is_file()
        assert (diag_dir / arm_key / "summary.json").is_file()
