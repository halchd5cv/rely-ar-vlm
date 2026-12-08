"""Tests for KV cache stats helper, opt-in runner profiling, and summarize_profile."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.cloud_vlm import _measure_kv_cache_bytes, _measure_kv_cache_stats  # noqa: E402
from research.visual_memory.eval_fluxmem import main as eval_fluxmem_main  # noqa: E402
from research.visual_memory.eval_native_videos import main as eval_native_videos_main  # noqa: E402
from research.visual_memory.eval_stc import main as eval_stc_main  # noqa: E402
from research.visual_memory.eval_videomemcomp import main as eval_videomemcomp_main  # noqa: E402
from research.visual_memory.summarize_profile import main as summarize_profile_main  # noqa: E402


def test_measure_kv_cache_stats_tuple_and_layer_cache() -> None:
    k0 = np.zeros((1, 4, 12, 8), dtype=np.float16)
    v0 = np.zeros((1, 4, 12, 8), dtype=np.float16)
    k1 = np.zeros((1, 4, 20, 8), dtype=np.float16)
    v1 = np.zeros((1, 4, 20, 8), dtype=np.float16)
    b, layers, max_len = _measure_kv_cache_stats(((k0, v0), (k1, v1)))
    assert layers == 2
    assert max_len == 20
    assert b == (k0.nbytes + v0.nbytes + k1.nbytes + v1.nbytes)
    assert _measure_kv_cache_bytes(((k0, v0), (k1, v1))) == (b, layers)

    layer_cache = type(
        "MockDynamicCache",
        (),
        {
            "layers": [
                type("L0", (), {"keys": k0, "values": v0})(),
                type("L1", (), {"keys": k1, "values": v1})(),
            ]
        },
    )()
    assert _measure_kv_cache_stats(layer_cache) == (b, 2, 20)


def test_all_four_runners_collect_profile_and_warmup_dry_run(tmp_path: Path) -> None:
    runners = [
        ("cand", eval_native_videos_main, ["--method", "StreamingZeroProbe", "--budget-ratio", "0.25", "--merge-mode", "merge_only"]),
        ("stc", eval_stc_main, ["--method", "STC", "--budget-ratio", "0.25"]),
        ("flux", eval_fluxmem_main, ["--method", "FluxMem", "--budget-ratio", "0.25"]),
        ("vmc", eval_videomemcomp_main, ["--method", "VideoMemComp", "--budget-ratio", "0.25", "--kv-budget-per-layer", "32"]),
    ]

    arm_args: list[str] = []
    ref_args: list[str] = []
    for name, entry_fn, extra in runners:
        prof_dir = tmp_path / f"{name}_prof"
        base_dir = tmp_path / f"{name}_base"
        assert entry_fn(["--mode", "dry-run", "--max-samples", "3", "--warmup-items", "1", "--collect-profile", "--out-dir", str(prof_dir), *extra]) == 0
        assert entry_fn(["--mode", "dry-run", "--max-samples", "3", "--out-dir", str(base_dir), *extra]) == 0

        prof_sum = json.loads((prof_dir / "summary.json").read_text(encoding="utf-8"))
        base_sum = json.loads((base_dir / "summary.json").read_text(encoding="utf-8"))
        assert prof_sum["num_questions"] == 3
        assert prof_sum["warmup_items"] == 1
        assert prof_sum["collect_profile"] is True
        assert prof_sum["max_observed_peak_kv_mib"] is not None
        assert base_sum["collect_profile"] is False
        assert base_sum["max_observed_peak_kv_mib"] is None

        prof_rows = [json.loads(l) for l in (prof_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        base_rows = [json.loads(l) for l in (base_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(prof_rows) == 3
        for pr, br in zip(prof_rows, base_rows):
            assert pr["prep_ms"] >= 0.0
            assert pr["observed_peak_kv_mib"] == pytest.approx(pr["kv_mib"])
            assert pr["observed_peak_max_layer_kv_len"] == pr["final_max_layer_kv_len"]
            assert br["observed_peak_kv_mib"] is None
            assert br["observed_peak_max_layer_kv_len"] is None
            assert br["observed_peak_kv_stage"] is None

        arm_args.extend(["--arm", f"{name}={prof_dir / 'predictions.jsonl'}"])
        ref_args.extend(["--ref", f"{name}={base_dir / 'predictions.jsonl'}"])

    out_prof = tmp_path / "profile_out"
    assert summarize_profile_main([*arm_args, *ref_args, "--out-dir", str(out_prof)]) == 0
    report = json.loads((out_prof / "profile_summary.json").read_text(encoding="utf-8"))
    md = (out_prof / "PROFILE_REPORT.md").read_text(encoding="utf-8")
    assert len(report["arms"]) == 4
    for arm in report["arms"]:
        assert arm["parity_checked_questions"] == 3
        assert arm["parity_max_logit_diff"] == pytest.approx(0.0)
        assert arm["parity_pred_flips"] == 0
    assert "## 1. Module Timing Breakdown" in md
    assert "## 2. Final KV vs Boundary-Observed Process KV & GPU Peak" in md
    assert "## 3. Parity Check vs Archived Predictions" in md
