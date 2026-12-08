"""Unit and dry-run integration tests for ``research.visual_memory.eval_fluxmem``."""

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
from research.visual_memory.eval_fluxmem import (  # noqa: E402
    _build_dry_run_components,
    _infer_kept_visual_tokens,
    _load_fluxmem_class,
    evaluate_fluxmem_items,
    main as eval_fluxmem_main,
)


def test_infer_kept_visual_tokens_uses_out_seq_len_before_sliced_logits() -> None:
    out = type(
        "Out",
        (),
        {
            "logits": np.zeros((1, 1, 20), dtype=np.float32),
            "out_seq_len": 3850,
            "fluxmem_kept_indices": None,
        },
    )()
    assert _infer_kept_visual_tokens(out, input_seq_len=3850, total_vis_tokens=3800) == 3800


def test_load_fluxmem_class_skips_broken_transformers_shims(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "models" / "qwen2-5-vl" / "src" / "qwen2_5_vl_fluxmem"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "processing_qwen2_5_vl_fluxmem.py").write_text(
        "from transformers.image_utils import VideoInput  # intentionally broken\n",
        encoding="utf-8",
    )
    (pkg_dir / "utils.py").write_text("HELPER_TAG = 'ok'\n", encoding="utf-8")
    (pkg_dir / "fluxmem.py").write_text(
        "from .utils import HELPER_TAG\n"
        "class FluxMem:\n"
        "    def __init__(self, vision_start_token_id, vision_end_token_id, short_term_frames=8, mid_term_frames=32):\n"
        "        self.tag = HELPER_TAG\n"
        "        self.short_term_frames = short_term_frames\n"
        "        self.mid_term_frames = mid_term_frames\n",
        encoding="utf-8",
    )
    cls = _load_fluxmem_class(tmp_path)
    inst = cls(1, 2, short_term_frames=8, mid_term_frames=32)
    assert inst.tag == "ok"
    assert inst.mid_term_frames == 32


def test_evaluate_fluxmem_passes_video_kwargs_and_counts_tokens() -> None:
    model, processor, items = _build_dry_run_components(num_frames=8)
    seen_calls: list[dict[str, Any]] = []

    orig_forward = model.forward

    def spy_forward(**kwargs: Any) -> Any:
        seen_calls.append(kwargs)
        return orig_forward(**kwargs)

    model.forward = spy_forward  # type: ignore[method-assign]

    records, summary = evaluate_fluxmem_items(
        items=items[:2],
        model=model,
        processor=processor,
        method="FluxMem",
        budget_ratio=0.25,
        short_frames=4,
        medium_frames=16,
        pair_sim_threshold=0.85,
        load_pil_frames=False,
    )

    assert len(records) == 2
    assert len(seen_calls) == 2
    for call_kw in seen_calls:
        assert call_kw["use_fluxmem"] is True
        assert call_kw["short_frames"] == 4
        assert call_kw["medium_frames"] == 16
        assert call_kw["pair_sim_threshold"] == pytest.approx(0.85)
        assert "video_grid_thw" in call_kw

    assert records[0]["is_cold"] is True
    assert records[1]["is_cold"] is False
    assert records[0]["total_vis_tokens"] == 32
    assert records[0]["kept_vis_tokens"] == 8
    assert records[0]["actual_retention_ratio"] == pytest.approx(0.25)
    assert records[0]["kv_mib"] > 0.0
    assert summary["num_questions"] == 2
    assert summary["mean_kept_vis_tokens"] == pytest.approx(8.0)


def test_evaluate_fluxmem_handles_non_finite_logits() -> None:
    model, processor, items = _build_dry_run_components(num_frames=4)

    def nan_forward(**kwargs: Any) -> Any:
        seq_len = int(kwargs["input_ids"].shape[1])
        logits = np.zeros((1, seq_len, 20), dtype=np.float32)
        logits[0, -1, 10] = float("nan")
        return type("Out", (), {"logits": logits, "past_key_values": None})()

    model.forward = nan_forward  # type: ignore[method-assign]
    records, summary = evaluate_fluxmem_items(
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
    flux_dir = tmp_path / "fluxmem"
    full_dir = tmp_path / "full_native"

    assert eval_fluxmem_main(
        ["--mode", "dry-run", "--method", "FluxMem", "--budget-ratio", "0.25", "--out-dir", str(flux_dir)]
    ) == 0
    assert eval_fluxmem_main(
        ["--mode", "dry-run", "--method", "FullVideoNative", "--budget-ratio", "0.25", "--out-dir", str(full_dir)]
    ) == 0

    flux_pred = flux_dir / "predictions.jsonl"
    full_pred = full_dir / "predictions.jsonl"
    assert flux_pred.is_file()
    assert (flux_dir / "summary.json").is_file()
    assert (flux_dir / "RESULTS.md").is_file()

    report = compare_prediction_files(
        primary_path=flux_pred,
        primary_method="FluxMem",
        baseline_specs=[(full_pred, "FullVideoNative")],
        budget_ratio=0.25,
        n_boot=200,
        seed=7,
    )
    assert report["num_questions"] == 6
    assert report["num_videos"] == 2
    comp = report["comparisons"]["FluxMem_vs_FullVideoNative"]
    assert comp["primary_correct"] == 3
    assert comp["baseline_correct"] == 3
    summary_data = json.loads((flux_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_data["method"] == "FluxMem"


def test_fluxmem_seed_reset_fresh_algo_and_diag_hashes(tmp_path: Path) -> None:
    """Verifies #104 diagnostic controls: fresh object per item, post-warmup seed reset, and hashes."""
    from research.visual_memory.eval_fluxmem import (
        _build_dry_run_components,
        evaluate_fluxmem_items,
    )

    model, processor, items = _build_dry_run_components(num_frames=8)
    created_instances: list[int] = []

    class _DummyAlgo:
        def __init__(self, idx: int) -> None:
            self.idx = idx

    def _factory() -> _DummyAlgo:
        inst = _DummyAlgo(len(created_instances))
        created_instances.append(inst.idx)
        return inst

    # In dry-run mode (no native submods), factory isn't used unless native submods exist;
    # test CLI dry-run flags and summary propagation + deterministic seed reset.
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    base_argv = [
        "--mode",
        "dry-run",
        "--max-samples",
        "3",
        "--warmup-items",
        "1",
        "--seed",
        "42",
        "--reset-seed-per-item",
        "--record-diag-hashes",
        "--deterministic",
    ]
    assert eval_fluxmem_main([*base_argv, "--out-dir", str(out1)]) == 0
    assert eval_fluxmem_main([*base_argv, "--out-dir", str(out2)]) == 0
    s1 = json.loads((out1 / "summary.json").read_text(encoding="utf-8"))
    assert s1["seed"] == 42
    assert s1["reset_seed_per_item"] is True
    assert s1["record_diag_hashes"] is True
    assert s1["deterministic"] is True
    r1 = [json.loads(l) for l in (out1 / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    r2 = [json.loads(l) for l in (out2 / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(r1) == 3
    for a, b in zip(r1, r2):
        assert a["input_ids_sha256_16"] == b["input_ids_sha256_16"]
        assert a["option_logits"] == b["option_logits"]

    # Also verify fresh_algo_per_item validation when factory is missing
    with pytest.raises(ValueError, match="fresh_algo_per_item"):
        evaluate_fluxmem_items(
            items=items[:1],
            model=model,
            processor=processor,
            method="FluxMem",
            budget_ratio=0.25,
            fluxmem_algo=_factory(),
            fresh_algo_per_item=True,
            load_pil_frames=False,
        )
