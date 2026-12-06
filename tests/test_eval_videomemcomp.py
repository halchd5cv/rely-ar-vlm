"""Unit and dry-run integration tests for ``research.visual_memory.eval_videomemcomp``."""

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

from research.visual_memory import eval_videomemcomp as evmc  # noqa: E402
from research.visual_memory.compare_runs import compare_prediction_files  # noqa: E402
from research.visual_memory.eval_videomemcomp import (  # noqa: E402
    _apply_mrope_q,
    _build_dry_run_components,
    _infer_kept_visual_tokens,
    allocate_tri_hybrid_budgets_np,
    evaluate_videomemcomp_items,
    main as eval_videomemcomp_main,
)


def test_apply_mrope_q_supports_transformers_4x_4d_and_5x_3d(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        @property
        def ndim(self) -> int:
            return self.arr.ndim

        @property
        def shape(self) -> tuple[int, ...]:
            return self.arr.shape

        def unsqueeze(self, dim: int) -> "_FakeTensor":
            return _FakeTensor(np.expand_dims(self.arr, axis=dim))

        def split(self, sections: list[int], dim: int = -1) -> list["_FakeTensor"]:
            cuts = np.cumsum(sections)[:-1]
            return [_FakeTensor(part) for part in np.split(self.arr, cuts, axis=dim)]

        def __getitem__(self, item: Any) -> "_FakeTensor":
            return _FakeTensor(self.arr[item])

        def __neg__(self) -> "_FakeTensor":
            return _FakeTensor(-self.arr)

        def __mul__(self, other: "_FakeTensor") -> "_FakeTensor":
            return _FakeTensor(self.arr * other.arr)

        def __add__(self, other: "_FakeTensor") -> "_FakeTensor":
            return _FakeTensor(self.arr + other.arr)

    fake_torch = type(
        "FakeTorch",
        (),
        {"cat": staticmethod(lambda tensors, dim=-1: _FakeTensor(np.concatenate([t.arr for t in tensors], axis=dim)))},
    )()
    monkeypatch.setattr(evmc, "torch", fake_torch)

    q = _FakeTensor(np.ones((1, 2, 4, 6), dtype=np.float32))
    # Transformers 5.x: 3D (B, Q, D)
    cos_3d = _FakeTensor(np.ones((1, 4, 6), dtype=np.float32))
    sin_3d = _FakeTensor(np.zeros((1, 4, 6), dtype=np.float32))
    out_3d = _apply_mrope_q(q, cos_3d, sin_3d, mrope_section=[1, 1, 1])
    assert out_3d.shape == (1, 2, 4, 6)
    assert np.allclose(out_3d.arr, 1.0)

    # Transformers 4.x: 4D (3, B, Q, D)
    cos_4d = _FakeTensor(np.ones((3, 1, 4, 6), dtype=np.float32))
    sin_4d = _FakeTensor(np.zeros((3, 1, 4, 6), dtype=np.float32))
    out_4d = _apply_mrope_q(q, cos_4d, sin_4d, mrope_section=[1, 1, 1])
    assert out_4d.shape == (1, 2, 4, 6)
    assert np.allclose(out_4d.arr, 1.0)


def test_allocate_tri_hybrid_budgets_7b_3b_and_interpolation() -> None:
    # 7B (28 layers): exact sum, shallow layers receive strictly higher budget than deep layers.
    lens_28 = [400] * 28
    ent_28 = [float(28 - i) * 0.1 for i in range(28)]
    b_28 = allocate_tri_hybrid_budgets_np(lens_28, ent_28, total_budget=2800, strategy="tri_hybrid")
    assert len(b_28) == 28
    assert sum(b_28) == 2800
    assert all(0 <= b <= cap for b, cap in zip(b_28, lens_28))
    assert b_28[0] > b_28[-1]

    # 3B (36 layers): exact sum and monotonic shallow > deep trend.
    lens_36 = [500] * 36
    ent_36 = [1.0] * 36  # degenerate equal entropy falls back to uniform entropy component
    b_36 = allocate_tri_hybrid_budgets_np(lens_36, ent_36, total_budget=3600, strategy="tri_hybrid")
    assert len(b_36) == 36
    assert sum(b_36) == 3600
    assert b_36[0] > b_36[-1]

    # Arbitrary layer count (4 layers) uses linear interpolation of 7B prior.
    b_4 = allocate_tri_hybrid_budgets_np([100, 100, 100, 100], [0.4, 0.3, 0.2, 0.1], total_budget=160)
    assert len(b_4) == 4
    assert sum(b_4) == 160
    assert b_4[0] > b_4[-1]


def test_allocate_tri_hybrid_budgets_redistribution_and_ablations() -> None:
    # Excess redistribution when shallow layer caps are tight.
    lens = [10, 10, 200, 200]
    ents = [1.0, 1.0, 0.5, 0.5]
    b_red = allocate_tri_hybrid_budgets_np(lens, ents, total_budget=120, strategy="tri_hybrid")
    assert sum(b_red) == 120
    assert b_red[0] <= 10 and b_red[1] <= 10

    # Uniform strategy produces equal budgets when caps allow.
    b_uni = allocate_tri_hybrid_budgets_np([100, 100, 100, 100], [5.0, 0.1, 0.1, 0.1], total_budget=100, strategy="uniform")
    assert b_uni == [25, 25, 25, 25]

    # Static strategy ignores dynamic entropy.
    b_stat_a = allocate_tri_hybrid_budgets_np([100] * 4, [10.0, 0.0, 0.0, 0.0], total_budget=100, strategy="static")
    b_stat_b = allocate_tri_hybrid_budgets_np([100] * 4, [0.0, 0.0, 0.0, 10.0], total_budget=100, strategy="static")
    assert b_stat_a == b_stat_b
    assert sum(b_stat_a) == 100

    # Zero and exceeding budgets.
    assert allocate_tri_hybrid_budgets_np([50, 50], [1.0, 2.0], total_budget=0) == [0, 0]
    assert allocate_tri_hybrid_budgets_np([50, 30], [1.0, 2.0], total_budget=500) == [50, 30]


def test_infer_kept_visual_tokens_uses_stats_and_out_seq_len() -> None:
    full_out = type(
        "Out",
        (),
        {
            "logits": np.zeros((1, 1, 20), dtype=np.float32),
            "out_seq_len": 3850,
            "videomemcomp_stats": None,
        },
    )()
    assert _infer_kept_visual_tokens(full_out, input_seq_len=3850, total_vis_tokens=3800) == 3800

    vmc_out = type(
        "Out",
        (),
        {
            "logits": np.zeros((1, 1, 20), dtype=np.float32),
            "out_seq_len": 1950,
            "videomemcomp_stats": {
                "stage1_kept_vis_tokens": 2400,
                "final_text_tokens": 50,
                "final_kv_tokens_mean": 1950.0,
            },
        },
    )()
    assert _infer_kept_visual_tokens(vmc_out, input_seq_len=3850, total_vis_tokens=3800) == 1900


def test_evaluate_videomemcomp_passes_kwargs_and_counts_tokens() -> None:
    model, processor, items = _build_dry_run_components(num_frames=8)
    seen_calls: list[dict[str, Any]] = []
    orig_forward = model.forward

    def spy_forward(**kwargs: Any) -> Any:
        seen_calls.append(kwargs)
        return orig_forward(**kwargs)

    model.forward = spy_forward  # type: ignore[method-assign]

    records, summary = evaluate_videomemcomp_items(
        items=items[:2],
        model=model,
        processor=processor,
        method="VideoMemComp",
        budget_ratio=0.25,
        drop_threshold=0.55,
        in_frame_threshold=0.80,
        kv_budget_per_layer=14,
        budget_strategy="uniform",
        use_logit_bias=False,
        load_pil_frames=False,
    )

    assert len(records) == 2
    assert len(seen_calls) == 2
    for call_kw in seen_calls:
        assert call_kw["use_videomemcomp"] is True
        assert call_kw["drop_threshold"] == pytest.approx(0.55)
        assert call_kw["in_frame_threshold"] == pytest.approx(0.80)
        assert call_kw["kv_budget_per_layer"] == 14
        assert call_kw["budget_strategy"] == "uniform"
        assert call_kw["use_logit_bias"] is False

    assert records[0]["is_cold"] is True
    assert records[1]["is_cold"] is False
    assert records[0]["total_vis_tokens"] == 32
    assert records[0]["stage1_kept_vis_tokens"] == 16
    assert records[0]["kept_vis_tokens"] == 8  # 14 kv_budget - 6 text tokens
    assert records[0]["kv_compress_calls"] == 1
    assert records[0]["actual_retention_ratio"] == pytest.approx(0.25)
    assert records[0]["kv_mib"] > 0.0
    assert summary["num_questions"] == 2
    assert summary["total_kv_compress_calls"] == 2
    assert summary["mean_kept_vis_tokens"] == pytest.approx(8.0)


def test_evaluate_videomemcomp_handles_non_finite_logits() -> None:
    model, processor, items = _build_dry_run_components(num_frames=4)

    def nan_forward(**kwargs: Any) -> Any:
        seq_len = int(kwargs["input_ids"].shape[1])
        logits = np.zeros((1, 1, 20), dtype=np.float32)
        logits[0, -1, 10] = float("nan")
        return type("Out", (), {"logits": logits, "past_key_values": None, "out_seq_len": seq_len})()

    model.forward = nan_forward  # type: ignore[method-assign]
    records, summary = evaluate_videomemcomp_items(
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
    vmc_dir = tmp_path / "videomemcomp"
    full_dir = tmp_path / "full_native"

    assert eval_videomemcomp_main(
        [
            "--mode",
            "dry-run",
            "--method",
            "VideoMemComp",
            "--budget-ratio",
            "0.25",
            "--kv-budget-per-layer",
            "22",
            "--disable-logit-bias",
            "--out-dir",
            str(vmc_dir),
        ]
    ) == 0
    assert eval_videomemcomp_main(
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

    vmc_pred = vmc_dir / "predictions.jsonl"
    full_pred = full_dir / "predictions.jsonl"
    assert vmc_pred.is_file()
    assert (vmc_dir / "summary.json").is_file()
    assert (vmc_dir / "RESULTS.md").is_file()

    report = compare_prediction_files(
        primary_path=vmc_pred,
        primary_method="VideoMemComp",
        baseline_specs=[(full_pred, "FullVideoNative")],
        budget_ratio=0.25,
        n_boot=200,
        seed=7,
    )
    assert report["num_questions"] == 6
    assert report["num_videos"] == 2
    comp = report["comparisons"]["VideoMemComp_vs_FullVideoNative"]
    assert comp["primary_correct"] == 3
    assert comp["baseline_correct"] == 3
    summary_data = json.loads((vmc_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_data["method"] == "VideoMemComp"
    assert summary_data["use_logit_bias"] is False
