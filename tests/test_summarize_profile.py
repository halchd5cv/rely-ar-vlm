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

from research.visual_memory.cloud_vlm import (  # noqa: E402
    _measure_kv_cache_bytes,
    _measure_kv_cache_stats,
    _measure_live_kv_storage_bytes,
)
from research.visual_memory.eval_fluxmem import main as eval_fluxmem_main  # noqa: E402
from research.visual_memory.eval_native_videos import main as eval_native_videos_main  # noqa: E402
from research.visual_memory.eval_stc import main as eval_stc_main  # noqa: E402
from research.visual_memory.eval_videomemcomp import main as eval_videomemcomp_main  # noqa: E402
from research.visual_memory.summarize_profile import (  # noqa: E402
    main as summarize_profile_main,
    summarize_profile_arms,
)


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
    assert summarize_profile_main([*arm_args, *ref_args, "--require-refs", "--strict-gate", "--out-dir", str(out_prof)]) == 0
    report = json.loads((out_prof / "profile_summary.json").read_text(encoding="utf-8"))
    md = (out_prof / "PROFILE_REPORT.md").read_text(encoding="utf-8")
    assert report["gate_status"] == "PASS"
    assert len(report["arms"]) == 4
    for arm in report["arms"]:
        assert arm["parity_checked_questions"] == 3
        assert arm["parity_max_logit_diff"] == pytest.approx(0.0)
        assert arm["parity_pred_flips"] == 0
        assert arm["gate_status"] == "PASS"
    assert "## 1. Module Timing Breakdown" in md
    assert "## 2. Final KV vs Observed Process KV" in md
    assert "## 3. Parity & Integrity Gate" in md


def test_measure_live_kv_storage_bytes_deduplicates_aliases_and_counts_clones() -> None:
    k0 = np.zeros((1, 2, 10, 4), dtype=np.float16)
    v0 = np.zeros((1, 2, 10, 4), dtype=np.float16)
    k1 = np.zeros((1, 2, 6, 4), dtype=np.float16)
    v1 = np.zeros((1, 2, 6, 4), dtype=np.float16)
    primary = ((k0, v0), (k1, v1))
    base_bytes = k0.nbytes + v0.nbytes + k1.nbytes + v1.nbytes

    # Aliased view of layer 0 + cloned layer 1
    rebuilt = ((k0, v0), (k1.copy(), v1.copy()))
    clone_proxy = ((k0.copy(), v0.copy()), (k1.copy(), v1.copy()))

    assert _measure_live_kv_storage_bytes(primary) == base_bytes
    assert _measure_live_kv_storage_bytes(primary, rebuilt) == base_bytes + (k1.nbytes + v1.nbytes)
    assert _measure_live_kv_storage_bytes(primary, rebuilt, clone_proxy) == (
        2 * base_bytes + (k1.nbytes + v1.nbytes)
    )


def _write_pred_jsonl(path: Path, rows: list[dict], summary: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    if summary is not None:
        (path.parent / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _sample_row(
    vid: str = "v1",
    qid: str = "q1",
    pred: str = "A",
    logits: dict | None = None,
    non_finite_flag: bool = False,
) -> dict:
    return {
        "video_id": vid,
        "question_id": qid,
        "pred": pred,
        "option_logits": {"A": 2.0, "B": 1.0, "C": 0.5, "D": -0.5} if logits is None else logits,
        "non_finite_logits": non_finite_flag,
        "kv_mib": 100.0,
        "final_max_layer_kv_len": 1200,
        "observed_peak_kv_mib": 105.0,
        "observed_peak_live_kv_storage_mib": 215.0,
        "observed_peak_max_layer_kv_len": 1500,
        "observed_peak_kv_stage": "after_chunk_append",
        "observed_peak_live_kv_storage_stage": "at_cache_rebuild_handoff",
        "observed_peak_max_layer_kv_stage": "after_compress",
        "peak_gpu_mib": 5000.0,
        "forward_ms": 1000.0,
        "wall_ms": 1200.0,
    }


def test_summarize_profile_gate_fails_on_missing_ref_missing_logit_non_finite_and_flips(tmp_path: Path) -> None:
    arm_ok = tmp_path / "arm_ok" / "predictions.jsonl"
    ref_ok = tmp_path / "ref_ok" / "predictions.jsonl"
    _write_pred_jsonl(arm_ok, [_sample_row()], {"attn_impl": "sdpa", "dtype": "bfloat16"})
    _write_pred_jsonl(ref_ok, [_sample_row()], {"attn_impl": "sdpa", "dtype": "bfloat16"})

    # 1) Missing required ref -> FAIL and strict-gate returns 1
    rc_missing_ref = summarize_profile_main(
        ["--arm", f"a={arm_ok}", "--require-refs", "--strict-gate"]
    )
    assert rc_missing_ref == 1

    # 2) Missing option D in logits -> FAIL even if pred matches
    arm_missing_d = tmp_path / "arm_missing_d" / "predictions.jsonl"
    _write_pred_jsonl(arm_missing_d, [_sample_row(logits={"A": 2.0, "B": 1.0, "C": 0.5})])
    rep_missing = summarize_profile_arms([("a", arm_missing_d)], [("a", ref_ok)], require_refs=True)
    assert rep_missing["gate_status"] == "FAIL"
    assert rep_missing["arms"][0]["missing_option_logits_count"] == 1

    # 3) Non-finite logit value with spoofed non_finite_logits=False -> FAIL
    arm_nf = tmp_path / "arm_nf" / "predictions.jsonl"
    _write_pred_jsonl(arm_nf, [_sample_row(logits={"A": 2.0, "B": None, "C": 0.5, "D": -0.5}, non_finite_flag=False)])
    rep_nf = summarize_profile_arms([("a", arm_nf)], [("a", ref_ok)], require_refs=True)
    assert rep_nf["gate_status"] == "FAIL"
    assert rep_nf["arms"][0]["missing_option_logits_count"] == 1

    arm_inf = tmp_path / "arm_inf" / "predictions.jsonl"
    _write_pred_jsonl(arm_inf, [_sample_row(logits={"A": float("inf"), "B": 1.0, "C": 0.5, "D": -0.5}, non_finite_flag=False)])
    rep_inf = summarize_profile_arms([("a", arm_inf)], [("a", ref_ok)], require_refs=True)
    assert rep_inf["gate_status"] == "FAIL"
    assert rep_inf["arms"][0]["non_finite_count"] == 1

    # 4) Prediction flip -> FAIL and strict-gate exits 1
    arm_flip = tmp_path / "arm_flip" / "predictions.jsonl"
    _write_pred_jsonl(arm_flip, [_sample_row(pred="B", logits={"A": 1.0, "B": 2.0, "C": 0.5, "D": -0.5})])
    rc_flip = summarize_profile_main(
        ["--arm", f"a={arm_flip}", "--ref", f"a={ref_ok}", "--require-refs", "--strict-gate"]
    )
    assert rc_flip == 1

    # 5) attn_impl mismatch between arms -> FAIL
    arm_fa2 = tmp_path / "arm_fa2" / "predictions.jsonl"
    _write_pred_jsonl(arm_fa2, [_sample_row()], {"attn_impl": "flash_attention_2", "dtype": "bfloat16"})
    rep_mismatch = summarize_profile_arms(
        [("a", arm_ok), ("b", arm_fa2)],
        [("a", ref_ok), ("b", ref_ok)],
        require_refs=True,
    )
    assert rep_mismatch["gate_status"] == "FAIL"
    assert any("inconsistent_attn_impl" in f for f in rep_mismatch["gate_failures"])


def test_summarize_diag_controls_end_to_end(tmp_path: Path) -> None:
    from research.visual_memory.summarize_diag_controls import main as diag_main

    base_p = tmp_path / "base.jsonl"
    cand_p = tmp_path / "cand.jsonl"
    vmc_p = tmp_path / "vmc.jsonl"
    r_base = {
        **_sample_row(),
        "kept_vis_tokens": 1800,
        "input_ids_sha256_16": "aaaa1111bbbb2222",
        "vis_feats_sha256_16": "cccc3333dddd4444",
        "kept_indices_sha256_16": "eeee5555ffff6666",
        "compressed_embeds_sha256_16": "1111222233334444",
    }
    r_cand = {
        **r_base,
        "kept_vis_tokens": 1820,
        "kept_indices_sha256_16": "9999888877776666",
        "pred": "B",
        "option_logits": {"A": 1.0, "B": 2.5, "C": 0.5, "D": -0.5},
    }
    r_vmc = {
        **_sample_row(),
        "observed_kv_events": [
            {"chunk_idx": 0, "stage": "after_chunk_append", "primary_kv_mib": 100.0, "live_kv_storage_mib": 100.0, "max_layer_kv_len": 1200},
            {"chunk_idx": 1, "stage": "at_cache_rebuild_handoff", "primary_kv_mib": 90.0, "live_kv_storage_mib": 215.0, "max_layer_kv_len": 1500},
        ],
    }
    _write_pred_jsonl(base_p, [r_base])
    _write_pred_jsonl(cand_p, [r_cand])
    _write_pred_jsonl(vmc_p, [r_vmc])

    out_dir = tmp_path / "diag_out"
    assert diag_main(["--pair", f"r1_vs_r2={base_p}::{cand_p}", "--vmc-prof", str(vmc_p), "--out-dir", str(out_dir)]) == 0
    summary = json.loads((out_dir / "diag_summary.json").read_text(encoding="utf-8"))
    assert summary["comparisons"][0]["pred_flips"] == 1
    assert summary["comparisons"][0]["max_abs_kept_vis_diff"] == 20
    assert summary["comparisons"][0]["hash_matches"]["vis_feats_sha256_16"] == "1/1"
    assert summary["comparisons"][0]["hash_matches"]["kept_indices_sha256_16"] == "0/1"
    assert summary["vmc_kv_events_summary"]["per_stage"]["at_cache_rebuild_handoff"]["live_kv_storage_mib_max"] == pytest.approx(215.0)
