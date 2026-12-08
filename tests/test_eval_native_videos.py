"""Unit and dry-run integration tests for ``research.visual_memory.eval_native_videos``."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory import eval_native_videos as eval_native_videos_mod  # noqa: E402
from research.visual_memory.compare_runs import compare_prediction_files  # noqa: E402
from research.visual_memory.eval_native_videos import (  # noqa: E402
    _build_dry_run_components,
    _build_timestamps_from_grid,
    _compute_kept_per_tgrid,
    _infer_kept_visual_tokens,
    _infer_post_merge_hw,
    build_4d_causal_logw_attention_mask_np,
    compute_query_visual_relevance,
    effective_method_label,
    evaluate_native_videos_items,
    main as eval_native_videos_main,
    merge_dropped_into_kept_intra_tgrid_np,
    select_uniform_temporal_indices_np,
)
from research.visual_memory.run_probes import (  # noqa: E402
    StreamingVisualMemoryBuffer,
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


def test_symmetric_dedup_duplicate_clusters_no_collapse() -> None:
    # Case 1: Single frame of 12 identical tokens (all cos=1.0).
    # Representative at rank 0 must remain strictly higher-scoring than duplicates (no collapse).
    feats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (12, 1))
    ts = np.zeros(12, dtype=np.float32)

    kept_b0, scores_b0 = select_streaming_zero_probe_with_scores(
        feats, ts, budget=3, spatial_block_size=0, intra_frame_dedup_order="symmetric"
    )
    assert kept_b0.size == 3
    assert int(kept_b0[0]) == 0
    assert float(scores_b0[0]) > float(np.max(scores_b0[1:]))

    kept_b2, _ = select_streaming_zero_probe_with_scores(
        feats, ts, budget=3, spatial_block_size=2, spatial_grid_hw=(3, 4), intra_frame_dedup_order="symmetric"
    )
    assert kept_b2.size == 3
    assert int(kept_b2[0]) == 0

    # Case 2: 2 orthogonal clusters of 6 identical tokens each (budget=2).
    # Symmetric dedup must keep exactly 1 representative from EACH cluster, even when cluster A has higher distinctness.
    c_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    c_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    # 7 of A and 5 of B -> distinctness differs, yet each cluster's top-ranked member has max_within_sim=0.0.
    feats_2c = np.vstack([np.tile(c_a, (7, 1)), np.tile(c_b, (5, 1))])
    kept_2c, scores_2c = select_streaming_zero_probe_with_scores(
        feats_2c, ts, budget=2, spatial_block_size=0, intra_frame_dedup_order="symmetric"
    )
    assert kept_2c.tolist() == [0, 7]
    assert float(scores_2c[0]) > float(scores_2c[1])
    assert float(scores_2c[7]) > float(scores_2c[8])


def test_symmetric_dedup_ties_and_numpy_torch_parity() -> None:
    rng = np.random.default_rng(314)
    # Mix distinct random vectors with exact duplicates to exercise both ties and priorities across 3 frames.
    f0 = rng.normal(size=(12, 8)).astype(np.float32)
    f0[3] = f0[0].copy()
    f1 = rng.normal(size=(12, 8)).astype(np.float32)
    f1[7] = f1[2].copy()
    f2 = np.tile(np.array([0.5, -0.5, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (12, 1))
    feats = np.concatenate([f0, f1, f2], axis=0)
    ts = np.repeat(np.array([0.0, 1.0, 2.0], dtype=np.float32), 12)

    kept_np_0 = select_streaming_zero_probe(
        feats, ts, budget=9, spatial_block_size=0, intra_frame_dedup_order="symmetric"
    )
    kept_np_2 = select_streaming_zero_probe(
        feats, ts, budget=9, spatial_block_size=2, spatial_grid_hw=(3, 4), intra_frame_dedup_order="symmetric"
    )
    assert kept_np_0.size == 9 and kept_np_2.size == 9

    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    if torch is not None:
        for sb, hw, exp_np in ((0, None, kept_np_0), (2, (3, 4), kept_np_2)):
            buf_t = StreamingVisualMemoryBuffer(
                capacity=9,
                spatial_block_size=sb,
                spatial_grid_hw=hw,
                intra_frame_dedup_order="symmetric",
            )
            feats_t = torch.from_numpy(feats)
            for fid in range(3):
                buf_t.ingest_frame(
                    feats_t[fid * 12 : (fid + 1) * 12],
                    frame_id=fid,
                    token_indices=torch.arange(fid * 12, (fid + 1) * 12, dtype=torch.long),
                )
            assert np.array_equal(buf_t.get_indices(), exp_np)


def test_symmetric_dedup_spatial_permutation_equivariance() -> None:
    rng = np.random.default_rng(2027)
    n_frames, m = 4, 12
    # Construct structured frames with near-duplicates so raster scan order strongly affects forward tril.
    base_frame = rng.normal(size=(m, 16)).astype(np.float32)
    frames = []
    for t in range(n_frames):
        fr = base_frame + rng.normal(0.0, 0.05, size=(m, 16)).astype(np.float32)
        # Copy token 0 into tokens 4 and 8 with tiny jitter so forward/reverse order matters.
        fr[4] = fr[0] + rng.normal(0.0, 0.001, size=(16,)).astype(np.float32)
        fr[8] = fr[0] + rng.normal(0.0, 0.001, size=(16,)).astype(np.float32)
        frames.append(fr)
    feats = np.concatenate(frames, axis=0)
    ts = np.repeat(np.arange(n_frames, dtype=np.float32), m)

    perm = np.arange(m - 1, -1, -1, dtype=np.int64)
    feats_perm = np.concatenate([fr[perm] for fr in frames], axis=0)

    def _unpermute(kept: np.ndarray) -> np.ndarray:
        mapped = [(int(idx) // m) * m + int(perm[int(idx) % m]) for idx in kept]
        return np.sort(np.asarray(mapped, dtype=np.int64))

    kept_sym_orig = select_streaming_zero_probe(
        feats, ts, budget=8, spatial_block_size=0, intra_frame_dedup_order="symmetric"
    )
    kept_sym_perm = select_streaming_zero_probe(
        feats_perm, ts, budget=8, spatial_block_size=0, intra_frame_dedup_order="symmetric"
    )
    assert np.array_equal(_unpermute(kept_sym_perm), kept_sym_orig)

    # Confirm forward (tril) is NOT permutation-equivariant on the same input.
    kept_fwd_orig = select_streaming_zero_probe(
        feats, ts, budget=8, spatial_block_size=0, intra_frame_dedup_order="forward"
    )
    kept_fwd_perm = select_streaming_zero_probe(
        feats_perm, ts, budget=8, spatial_block_size=0, intra_frame_dedup_order="forward"
    )
    assert not np.array_equal(_unpermute(kept_fwd_perm), kept_fwd_orig)


def test_symmetric_dedup_cli_dry_run_save_kept_indices_and_compare(tmp_path: Path) -> None:
    assert effective_method_label("StreamingZeroProbe", "merge_only", 2, "symmetric") == (
        "StreamingZeroProbe_spatial2x2_symdedup_merge_only"
    )
    fwd_dir = tmp_path / "fwd_025"
    sym_dir = tmp_path / "sym_025"

    assert eval_native_videos_main(
        [
            "--mode", "dry-run",
            "--method", "StreamingZeroProbe",
            "--budget-ratio", "0.25",
            "--spatial-block-size", "2",
            "--merge-mode", "merge_only",
            "--merge-threshold", "0.5",
            "--intra-frame-dedup-order", "forward",
            "--save-kept-indices",
            "--out-dir", str(fwd_dir),
        ]
    ) == 0
    assert eval_native_videos_main(
        [
            "--mode", "dry-run",
            "--method", "StreamingZeroProbe",
            "--budget-ratio", "0.25",
            "--spatial-block-size", "2",
            "--merge-mode", "merge_only",
            "--merge-threshold", "0.5",
            "--intra-frame-dedup-order", "symmetric",
            "--save-kept-indices",
            "--out-dir", str(sym_dir),
        ]
    ) == 0

    sym_summary = json.loads((sym_dir / "summary.json").read_text(encoding="utf-8"))
    assert sym_summary["method"] == "StreamingZeroProbe_spatial2x2_symdedup_merge_only"
    assert sym_summary["intra_frame_dedup_order"] == "symmetric"
    assert sym_summary["mean_kept_vis_tokens"] == pytest.approx(16.0)

    sym_rows = [json.loads(l) for l in (sym_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in sym_rows:
        assert len(r["input_sha256_16"]) == 16
        assert len(r["kept_indices_sha256_16"]) == 16
        assert isinstance(r["kept_indices"], list)
        assert len(r["kept_indices"]) == r["kept_vis_tokens"]

    report = compare_prediction_files(
        primary_path=sym_dir / "predictions.jsonl",
        primary_method="StreamingZeroProbe_spatial2x2_symdedup_merge_only",
        baseline_specs=[(fwd_dir / "predictions.jsonl", "StreamingZeroProbe_spatial2x2_merge_only")],
        budget_ratio=0.25,
        n_boot=200,
        seed=7,
    )
    assert report["num_questions"] == 6
    assert "StreamingZeroProbe_spatial2x2_symdedup_merge_only_vs_StreamingZeroProbe_spatial2x2_merge_only" in report["comparisons"]


def test_audit_hash_runs_outside_wall_and_forward_timing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model, processor, items = _build_dry_run_components(num_frames=16)
    events: list[str] = []
    orig_forward = model.forward
    orig_hash = eval_native_videos_mod._compute_input_sha256_16

    def timed_forward(**kwargs: Any) -> Any:
        events.append("forward")
        return orig_forward(**kwargs)

    def slow_hash(inputs: dict[str, Any]) -> str:
        events.append("audit_hash")
        time.sleep(0.045)
        return orig_hash(inputs)

    model.forward = timed_forward  # type: ignore[method-assign]
    monkeypatch.setattr(eval_native_videos_mod, "_compute_input_sha256_16", slow_hash)

    records, summary = evaluate_native_videos_items(
        items=items[:1],
        model=model,
        processor=processor,
        method="StreamingZeroProbe",
        budget_ratio=0.25,
        use_submods=False,
        load_pil_frames=False,
    )
    assert events == ["forward", "audit_hash"]
    assert records[0]["wall_ms"] < 40.0
    assert records[0]["forward_ms"] < 40.0
    assert isinstance(records[0]["input_sha256_16"], str) and len(records[0]["input_sha256_16"]) == 16
    assert summary["audit_timing_scope"] == "outside_wall_and_forward"
    assert summary["compute_audit_hashes"] is True
    assert summary["save_kept_indices"] is False

    no_hash_dir = tmp_path / "no_hashes"
    assert eval_native_videos_main(
        [
            "--mode", "dry-run",
            "--method", "StreamingZeroProbe",
            "--budget-ratio", "0.25",
            "--max-samples", "1",
            "--no-audit-hashes",
            "--out-dir", str(no_hash_dir),
        ]
    ) == 0
    no_hash_summary = json.loads((no_hash_dir / "summary.json").read_text(encoding="utf-8"))
    no_hash_row = json.loads((no_hash_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert no_hash_summary["compute_audit_hashes"] is False
    assert no_hash_summary["audit_timing_scope"] == "outside_wall_and_forward"
    assert no_hash_row["input_sha256_16"] is None
    assert no_hash_row["kept_indices_sha256_16"] is None


def test_query_visual_relevance_and_selector_ablation(tmp_path: Path) -> None:
    vis_feats = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    query_embeds = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    rel = compute_query_visual_relevance(vis_feats, query_embeds)
    assert rel.shape == (4,)
    assert float(np.min(rel)) == pytest.approx(0.0)
    assert float(np.max(rel)) == pytest.approx(1.0)
    assert int(np.argmax(rel)) == 2

    # Zero query_weight must match baseline bit-for-bit; positive query_weight prioritizes token 2.
    rng = np.random.default_rng(19)
    feats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (8, 1))
    feats += rng.normal(0.0, 0.01, size=feats.shape).astype(np.float32)
    feats[5] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    ts = np.repeat(np.array([0.0, 1.0], dtype=np.float32), 4)
    q_emb = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    q_rel = compute_query_visual_relevance(feats, q_emb)

    base_idx = select_streaming_zero_probe(feats, ts, budget=2, spatial_block_size=0)
    zero_qw_idx = select_streaming_zero_probe(
        feats, ts, budget=2, spatial_block_size=0, query_relevance=q_rel, query_weight=0.0
    )
    assert np.array_equal(base_idx, zero_qw_idx)

    # Make token 7 distractingly novel so query-blind prefers another token unless query_weight=0.9 boosts token 5
    feats[7] = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    feats[6] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    q_rel2 = compute_query_visual_relevance(feats, q_emb)
    qw_idx = select_streaming_zero_probe(
        feats, ts, budget=2, spatial_block_size=0, query_relevance=q_rel2, query_weight=0.9
    )
    assert 5 in qw_idx

    # Dry-run CLI propagates query_weight into summary and effective method label
    assert effective_method_label("StreamingZeroProbe", "merge_only", spatial_block_size=2, query_weight=0.5) == (
        "StreamingZeroProbe_spatial2x2_merge_only_qw050"
    )
    out_dir = tmp_path / "qw_dryrun"
    assert (
        eval_native_videos_main(
            [
                "--mode", "dry-run",
                "--method", "StreamingZeroProbe",
                "--budget-ratio", "0.25",
                "--spatial-block-size", "2",
                "--merge-mode", "merge_only",
                "--query-weight", "0.5",
                "--out-dir", str(out_dir),
            ]
        )
        == 0
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["query_weight"] == pytest.approx(0.5)
    assert summary["method"] == "StreamingZeroProbe_spatial2x2_merge_only_qw050"
