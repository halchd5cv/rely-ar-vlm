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
    evaluate_native_videos_items,
    main as eval_native_videos_main,
    select_uniform_temporal_indices_np,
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
