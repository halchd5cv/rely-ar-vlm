"""Unit tests for research.visual_memory.diagnose_root_cause (CPU-only, no PyTorch required)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.visual_memory import diagnose_root_cause as drc


def test_raw_tensor_sha256_16_bit_sensitive() -> None:
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b = a.copy()
    assert drc.raw_tensor_sha256_16(a) == drc.raw_tensor_sha256_16(b)

    c = a.copy()
    c[1, 1] = np.float32(4.0 + 1e-6)
    assert drc.raw_tensor_sha256_16(a) != drc.raw_tensor_sha256_16(c)

    # Distinct dtype or shape must produce distinct digests even for identical raw values.
    d = a.astype(np.float64)
    assert drc.raw_tensor_sha256_16(a) != drc.raw_tensor_sha256_16(d)

    diff = drc.tensor_diff_stats(a, c)
    assert diff["shape_match"] is True
    assert diff["exact_equal"] is False
    assert diff["max_abs_diff"] is not None and diff["max_abs_diff"] > 0.0


def test_trace_object_methods_and_first_divergence() -> None:
    class _ToyAlgo:
        def __init__(self, jitter_step2: bool = False) -> None:
            self.jitter_step2 = jitter_step2

        def _step1(self, x: np.ndarray) -> np.ndarray:
            return x + 1.0

        def _step2(self, x: np.ndarray) -> np.ndarray:
            if self.jitter_step2:
                return x * 2.0 + 0.5
            return x * 2.0

        def run(self, x: np.ndarray) -> np.ndarray:
            h = self._step1(x)
            return self._step2(h)

    x = np.array([1.0, 2.0], dtype=np.float32)

    a1 = _ToyAlgo(jitter_step2=False)
    a2 = _ToyAlgo(jitter_step2=False)
    t1 = drc.trace_object_methods(a1)
    t2 = drc.trace_object_methods(a2)
    np.testing.assert_allclose(a1.run(x), a2.run(x))
    t1.restore()
    t2.restore()
    same_div = drc.find_first_trace_divergence(t1, t2)
    assert same_div["diverged"] is False

    b1 = _ToyAlgo(jitter_step2=False)
    b2 = _ToyAlgo(jitter_step2=True)
    tb1 = drc.trace_object_methods(b1)
    tb2 = drc.trace_object_methods(b2)
    _ = b1.run(x)
    _ = b2.run(x)
    tb1.restore()
    tb2.restore()
    div = drc.find_first_trace_divergence(tb1, tb2)
    assert div["diverged"] is True
    assert div["method"] == "_step2"
    assert div["args_match"] is True
    assert div["step_idx"] == 1


def test_scan_fluxmem_source_nondeterminism(tmp_path: Path) -> None:
    pkg_dir = tmp_path / "models" / "qwen2-5-vl" / "src" / "qwen2_5_vl_fluxmem"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "fluxmem.py").write_text(
        "\n".join(
            [
                "# comment with torch.rand should be ignored",
                "x = torch.rand(4)",
                "y = np.random.randint(0, 10)",
                "buf.index_add_(0, idx, src)",
            ]
        ),
        encoding="utf-8",
    )
    (pkg_dir / "utils.py").write_text(
        "\n".join(
            [
                "unique_items = list(set(indices))",
                "clean_line = a + b",
            ]
        ),
        encoding="utf-8",
    )

    hits = drc.scan_fluxmem_source_nondeterminism(tmp_path)
    files_and_lines = [(h["file"], h["line"]) for h in hits]
    assert ("fluxmem.py", 2) in files_and_lines
    assert ("fluxmem.py", 3) in files_and_lines
    assert ("fluxmem.py", 4) in files_and_lines
    assert ("utils.py", 1) in files_and_lines
    assert ("fluxmem.py", 1) not in files_and_lines
    assert ("utils.py", 2) not in files_and_lines


def test_classify_vmc_first_divergence() -> None:
    base = {
        "input_sha256_16": "inp_0",
        "stage1": {"stage1_kept_vis_tokens": 100, "video_embeds_sha256_16": "e_0"},
        "stage2_calls": [{"call_idx": 0, "rebuilt_kv_sha256_16": "kv_0"}],
        "final_kv_sha256_16": "fkv_0",
        "logits_sha256_16": "log_0",
        "option_logits": {"A": 2.0, "B": 1.0, "C": 0.0, "D": -1.0},
        "pred": "A",
    }

    c_none = drc.classify_vmc_first_divergence(base, dict(base))
    assert c_none["first_divergence_stage"] == "none"
    assert c_none["max_abs_logit_diff"] == 0.0
    assert c_none["pred_flip"] is False

    s1_diff = {**base, "stage1": {"stage1_kept_vis_tokens": 103, "video_embeds_sha256_16": "e_1"}}
    c_s1 = drc.classify_vmc_first_divergence(base, s1_diff)
    assert c_s1["first_divergence_stage"] == "stage1_chunks"
    assert c_s1["stage1_kept_diff"] == 3

    s2_diff = {**base, "stage2_calls": [{"call_idx": 0, "rebuilt_kv_sha256_16": "kv_1"}]}
    c_s2 = drc.classify_vmc_first_divergence(base, s2_diff)
    assert c_s2["first_divergence_stage"] == "stage2_kv_compress"
    assert c_s2["first_stage2_call_diff"] == 0

    lm_diff = {
        **base,
        "logits_sha256_16": "log_1",
        "option_logits": {"A": 2.0, "B": 2.5, "C": 0.0, "D": -1.0},
        "pred": "B",
    }
    c_lm = drc.classify_vmc_first_divergence(base, lm_diff)
    assert c_lm["first_divergence_stage"] == "lm_prefill_logits"
    assert c_lm["pred_flip"] is True
    assert abs(c_lm["max_abs_logit_diff"] - 1.5) < 1e-6


def test_diagnose_root_cause_dry_run_cli(tmp_path: Path) -> None:
    out_dir = tmp_path / "diag_dryrun"
    rc = drc.main(["--mode", "dry-run", "--out-dir", str(out_dir)])
    assert rc == 0

    summary_path = out_dir / "root_cause_summary.json"
    report_path = out_dir / "ROOT_CAUSE_REPORT.md"
    assert summary_path.is_file()
    assert report_path.is_file()

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["mode"] == "dry-run"
    assert payload["fluxmem"]["gpu_first_trace_divergence"]["method"] == "_stage_b"
    assert payload["videomemcomp"][0]["comparisons"]["noprof_r1_vs_prof_r1"]["first_divergence_stage"] == "stage1_chunks"
