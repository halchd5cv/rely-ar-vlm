"""Unit and dry-run integration tests for ``research.visual_memory.eval_stc``."""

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

from research.visual_memory.compare_runs import (  # noqa: E402
    compare_prediction_files,
    holm_bonferroni_adjust,
    main as compare_runs_main,
)
from research.visual_memory.eval_stc import (  # noqa: E402
    STCEngine,
    _build_dry_run_components,
    _compute_per_grid_budgets,
    _infer_kept_visual_tokens,
    evaluate_stc_items,
    main as eval_stc_main,
    select_dynamic_grid_indices_np,
    stc_prune_visual_tokens_np,
)


def test_select_dynamic_grid_indices_keyframes_and_metrics() -> None:
    # 6 grids: keyframes {0, 2, 4}; non-keyframes {1, 3, 5}.
    # Make grid 3 strongly diverge from keyframe 2, while 1 and 5 stay identical to 0 and 4.
    rng = np.random.default_rng(123)
    base0 = rng.normal(size=(4, 8)).astype(np.float32)
    base2 = rng.normal(size=(4, 8)).astype(np.float32)
    base4 = rng.normal(size=(4, 8)).astype(np.float32)
    patches = np.stack(
        [
            base0,
            base0.copy(),
            base2,
            -base2 * 3.0,  # most dynamic non-keyframe
            base4,
            base4.copy(),
        ],
        axis=0,
    )

    for metric in ("cosine", "l1", "l2", "dot"):
        encoded, ref_map = select_dynamic_grid_indices_np(
            patches, cache_interval=2, update_token_ratio=0.35, metric=metric
        )
        assert encoded == [0, 2, 3, 4]
        assert ref_map == [0, 0, 2, 3, 4, 4]

    # update_token_ratio=1.0 encodes all grids without caching.
    enc_all, ref_all = select_dynamic_grid_indices_np(
        patches, cache_interval=2, update_token_ratio=1.0, metric="cosine"
    )
    assert enc_all == [0, 1, 2, 3, 4, 5]
    assert ref_all == [0, 1, 2, 3, 4, 5]


def test_stc_prune_visual_tokens_gaussian_and_dual_anchor() -> None:
    # 2 grids x 6 tokens x 8 dims: tokens 0..4 are near-identical background, token 5 is distinct outlier.
    # Make dims 4..7 carry the stable discriminative signal (lower variance across bg) while dims 0..3 are noisy.
    bg = np.array([1.0, -1.0, 0.5, -0.5, 1.0, 0.0, 0.2, 0.2], dtype=np.float32)
    outlier = np.array([1.0, -1.0, 0.5, -0.5, 0.0, 1.0, 0.2, 0.2], dtype=np.float32)
    noise = np.array([0.8, -0.8, 0.9, -0.9, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    grid0 = np.stack([bg + noise, bg - noise, bg + 0.5 * noise, bg - 0.5 * noise, bg, outlier], axis=0)
    grid1 = np.stack([bg + noise, bg - noise, bg + 0.5 * noise, bg - 0.5 * noise, outlier, bg], axis=0)
    feats = np.concatenate([grid0, grid1], axis=0)

    for strategy in ("gaussian", "dual_anchor"):
        kept = stc_prune_visual_tokens_np(
            feats,
            num_grids=2,
            tokens_per_frame=2,
            prune_strategy=strategy,
            channel_keep_ratio=0.5,
            spatial_temporal_alpha=0.5,
            encode_chunk_size=1,
        )
        assert kept.shape == (4,)
        # Within each frame, indices are sorted and include the outlier (5 in grid 0, 10=6+4 in grid 1).
        assert kept[0] < kept[1] < 6
        assert 6 <= kept[2] < kept[3] < 12
        assert 5 in kept[:2]
        assert 10 in kept[2:]


def test_stc_prune_streaming_causality() -> None:
    # Modifying future grid 1 must not alter selection on grid 0 when encode_chunk_size=1.
    rng = np.random.default_rng(7)
    grid0 = rng.normal(size=(8, 12)).astype(np.float32)
    grid1_a = rng.normal(size=(8, 12)).astype(np.float32)
    grid1_b = rng.normal(scale=10.0, size=(8, 12)).astype(np.float32)

    kept_a = stc_prune_visual_tokens_np(
        np.concatenate([grid0, grid1_a], axis=0),
        num_grids=2,
        tokens_per_frame=3,
        encode_chunk_size=1,
    )
    kept_b = stc_prune_visual_tokens_np(
        np.concatenate([grid0, grid1_b], axis=0),
        num_grids=2,
        tokens_per_frame=3,
        encode_chunk_size=1,
    )
    assert np.array_equal(kept_a[:3], kept_b[:3])


def test_infer_kept_visual_tokens_uses_stc_stats_and_out_seq_len() -> None:
    full_out = type(
        "Out",
        (),
        {"logits": np.zeros((1, 1, 20), dtype=np.float32), "out_seq_len": 3850, "stc_stats": None},
    )()
    assert _infer_kept_visual_tokens(full_out, input_seq_len=3850, total_vis_tokens=3800) == 3800

    stc_out = type(
        "Out",
        (),
        {
            "logits": np.zeros((1, 1, 20), dtype=np.float32),
            "out_seq_len": 1000,
            "stc_stats": {"kept_vis_tokens": 950},
        },
    )()
    assert _infer_kept_visual_tokens(stc_out, input_seq_len=3850, total_vis_tokens=3800) == 950


def test_evaluate_stc_passes_kwargs_and_tracks_vit_cache() -> None:
    model, processor, items = _build_dry_run_components(num_frames=16)  # 8 grids x 8 vis tokens = 64
    seen_calls: list[dict[str, Any]] = []
    orig_forward = model.forward

    def spy_forward(**kwargs: Any) -> Any:
        seen_calls.append(kwargs)
        return orig_forward(**kwargs)

    model.forward = spy_forward  # type: ignore[method-assign]

    records, summary = evaluate_stc_items(
        items=items[:2],
        model=model,
        processor=processor,
        method="STC",
        budget_ratio=0.25,
        cache_interval=2,
        update_token_ratio=0.25,
        prune_strategy="dual_anchor",
        load_pil_frames=False,
    )
    assert len(records) == 2
    assert seen_calls[0]["use_stc"] is True
    assert seen_calls[0]["cacher_strategy"] == "selective"
    assert seen_calls[0]["prune_strategy"] == "dual_anchor"

    assert records[0]["is_cold"] is True
    assert records[1]["is_cold"] is False
    assert records[0]["total_vis_tokens"] == 64
    assert records[0]["kept_vis_tokens"] == 16
    assert records[0]["num_tgrids"] == 8
    assert len(records[0]["kept_per_tgrid"]) == 8
    assert sum(records[0]["kept_per_tgrid"]) == 16
    assert records[0]["actual_retention_ratio"] == pytest.approx(0.25)
    assert records[0]["vit_total_grids"] == 8
    assert records[0]["vit_encoded_grids"] == 5  # 4 keyframes + 1 dynamic non-keyframe
    assert records[0]["vit_cached_grids"] == 3
    assert len(records[0]["vit_encoded_tgrids"]) == 5
    assert summary["vit_cache_reuse_ratio"] == pytest.approx(3.0 / 8.0)

    # STC_PrunerOnly forces cacher_strategy="none" (0 cached grids).
    rec_po, sum_po = evaluate_stc_items(
        items=items[:1],
        model=model,
        processor=processor,
        method="STC_PrunerOnly",
        budget_ratio=0.25,
        cacher_strategy="selective",  # overridden by method
        load_pil_frames=False,
    )
    assert rec_po[0]["cacher_strategy"] == "none"
    assert rec_po[0]["vit_cached_grids"] == 0
    assert rec_po[0]["vit_encoded_tgrids"] == list(range(8))
    assert sum(rec_po[0]["kept_per_tgrid"]) == rec_po[0]["kept_vis_tokens"]
    assert sum_po["vit_cache_reuse_ratio"] == pytest.approx(0.0)


def test_evaluate_stc_handles_non_finite_logits() -> None:
    model, processor, items = _build_dry_run_components(num_frames=8)

    def nan_forward(**kwargs: Any) -> Any:
        seq_len = int(kwargs["input_ids"].shape[1])
        logits = np.zeros((1, 1, 20), dtype=np.float32)
        logits[0, -1, 10] = float("nan")
        return type("Out", (), {"logits": logits, "past_key_values": None, "out_seq_len": seq_len})()

    model.forward = nan_forward  # type: ignore[method-assign]
    records, summary = evaluate_stc_items(
        items=items[:1],
        model=model,
        processor=processor,
        method="FullVideoNative",
        budget_ratio=0.25,
        load_pil_frames=False,
    )
    assert records[0]["non_finite_logits"] is True
    assert records[0]["pred"] == "INVALID"
    assert records[0]["correct"] == 0
    assert summary["non_finite_count"] == 1


def test_cli_dry_run_and_compare_runs_compatibility(tmp_path: Path) -> None:
    stc_dir = tmp_path / "stc"
    full_dir = tmp_path / "full_native"

    assert eval_stc_main(
        [
            "--mode",
            "dry-run",
            "--method",
            "STC",
            "--budget-ratio",
            "0.25",
            "--prune-strategy",
            "gaussian",
            "--out-dir",
            str(stc_dir),
        ]
    ) == 0
    assert eval_stc_main(
        [
            "--mode",
            "dry-run",
            "--method",
            "FullVideoNative",
            "--budget-ratio",
            "0.25",
            "--out-dir",
            str(full_dir),
        ]
    ) == 0

    stc_pred = stc_dir / "predictions.jsonl"
    full_pred = full_dir / "predictions.jsonl"
    assert stc_pred.is_file()
    assert (stc_dir / "summary.json").is_file()
    assert (stc_dir / "RESULTS.md").is_file()

    report = compare_prediction_files(
        primary_path=stc_pred,
        primary_method="STC",
        baseline_specs=[(full_pred, "FullVideoNative")],
        budget_ratio=0.25,
        n_boot=200,
        seed=7,
    )
    assert report["num_questions"] == 6
    assert report["num_videos"] == 2
    comp = report["comparisons"]["STC_vs_FullVideoNative"]
    assert comp["primary_correct"] == 3
    assert comp["baseline_correct"] == 3
    summary_data = json.loads((stc_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_data["method"] == "STC"
    assert summary_data["vit_cache_reuse_ratio"] > 0.0


def test_compare_runs_supports_cross_budget_at_syntax(tmp_path: Path) -> None:
    stc_dir = tmp_path / "stc_050"
    full_dir = tmp_path / "full_025"
    out_json = tmp_path / "cross_budget.json"

    assert eval_stc_main(
        ["--mode", "dry-run", "--method", "STC", "--budget-ratio", "0.50", "--out-dir", str(stc_dir)]
    ) == 0
    assert eval_stc_main(
        ["--mode", "dry-run", "--method", "FullVideoNative", "--budget-ratio", "0.25", "--out-dir", str(full_dir)]
    ) == 0

    rc = compare_runs_main(
        [
            "--primary",
            f"{stc_dir / 'predictions.jsonl'}:STC@0.50",
            "--baselines",
            f"{full_dir / 'predictions.jsonl'}:FullVideoNative",
            "--budget-ratio",
            "0.25",
            "--n-boot",
            "200",
            "--seed",
            "7",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["primary_budget"] == pytest.approx(0.50)
    assert report["comparisons"]["STC_vs_FullVideoNative"]["baseline_budget"] == pytest.approx(0.25)
    assert "perm_p_holm" in report["comparisons"]["STC_vs_FullVideoNative"]
    assert "Holm p" in report["markdown"]
    assert "`FullVideoNative` @ 0.25" in report["markdown"]


def test_holm_bonferroni_adjust_monotonic_and_clamped() -> None:
    adj = holm_bonferroni_adjust([0.04, 0.01, 0.20])
    # Sorted: 0.01 * 3 = 0.03; 0.04 * 2 = 0.08; 0.20 * 1 = 0.20
    assert adj == pytest.approx([0.08, 0.03, 0.20])
    # Step-down monotonicity enforcement: 0.03 * 2 = 0.06 < 0.025 * 3 = 0.075 -> clamped to 0.075
    adj_mono = holm_bonferroni_adjust([0.025, 0.03, 0.9])
    assert adj_mono == pytest.approx([0.075, 0.075, 0.9])


def test_stc_token_cap_exact_distribution_and_parity() -> None:
    for tokens_per_grid in (60, 50):
        budgets = _compute_per_grid_budgets(256, tokens_per_grid, token_cap=1900)
        assert len(budgets) == 256
        assert sum(budgets) == 1900
        assert set(budgets) == {7, 8}

    assert _compute_per_grid_budgets(8, 15, token_cap=None, tokens_per_frame=4) == [4] * 8

    rng = np.random.default_rng(2026)
    for tokens_per_grid in (60, 50):
        feats = rng.normal(size=(256 * tokens_per_grid, 16)).astype(np.float32)
        kept = stc_prune_visual_tokens_np(
            feats,
            num_grids=256,
            token_cap=1900,
            prune_strategy="gaussian",
            channel_keep_ratio=0.5,
        )
        assert kept.shape == (1900,)
        assert np.all(kept[:-1] < kept[1:])
        grid_counts = np.bincount(kept // tokens_per_grid, minlength=256)
        assert int(grid_counts.sum()) == 1900
        assert set(grid_counts.tolist()) == {7, 8}

    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    if torch is not None:
        small = rng.normal(size=(16 * 12, 16)).astype(np.float32)
        for strat in ("gaussian", "dual_anchor"):
            kept_np = stc_prune_visual_tokens_np(
                small,
                num_grids=16,
                token_cap=53,
                prune_strategy=strat,
                channel_keep_ratio=0.5,
            )
            eng = STCEngine(prune_strategy=strat, token_cap=53, channel_keep_ratio=0.5)
            kept_pt = eng.prune_visual_tokens_torch(torch.from_numpy(small), num_grids=16).cpu().numpy()
            assert np.array_equal(kept_np, kept_pt)


def test_stc_cli_dry_run_respects_token_cap(tmp_path: Path) -> None:
    out_dir = tmp_path / "stc_cap10"
    assert (
        eval_stc_main(
            [
                "--mode",
                "dry-run",
                "--method",
                "STC",
                "--budget-ratio",
                "0.125",
                "--token-cap",
                "10",
                "--out-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["token_cap"] == 10
    assert summary["mean_kept_vis_tokens"] == pytest.approx(10.0)
    rows = [json.loads(line) for line in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert all(r["token_cap"] == 10 and r["kept_vis_tokens"] == 10 for r in rows)
