import subprocess
import sys

import numpy as np
import pytest

from research.visual_memory import c12_paired_dev32 as c12p


def test_cli_help_without_gpu():
    res = subprocess.run(
        [sys.executable, "-B", "-m", "research.visual_memory.c12_paired_dev32", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--fluxmem-repo" in res.stdout


def test_fluxmem_slice_and_splice():
    torch = pytest.importorskip("torch")
    comp_e = torch.randn(1, 20, 8)
    comp_p = torch.arange(60).reshape(3, 1, 20)
    vis_e, vis_p = c12p.extract_fluxmem_visual_slice(comp_e, comp_p, prefix_len=3, suffix_len=5)
    assert vis_e.shape == (1, 12, 8)
    assert vis_p.shape == (3, 1, 12)

    pre_e, post_e = torch.randn(1, 3, 8), torch.randn(1, 6, 8)
    pre_p, post_p = torch.zeros(3, 1, 3), torch.ones(3, 1, 6)
    fe, fp = c12p.splice_visual_and_prompt(pre_e, vis_e, post_e, pre_p, vis_p, post_p)
    assert fe.shape == (1, 21, 8) and fp.shape == (3, 1, 21)


def test_summarize_metrics_and_duplicate_guard():
    rows = []
    for mode in ("orig", "T33"):
        for shift in range(4):
            rows.append(
                {
                    "video_id": "v1",
                    "question_id": "v1-1",
                    "mode": mode,
                    "shift": shift,
                    "arm": "stc_1900",
                    "correct": int(shift > 0),
                    "margin": 1.0 if shift > 0 else -1.0,
                    "answer_ms": 200.0 + shift,
                }
            )
    vstats = [
        {
            "video_id": "v1",
            "arm": "stc_1900",
            "write_ms": 1100.0,
            "kept_vis_tokens": 1900,
            "final_kv_mib": 110.0,
            "process_kv_peak_mib": 110.0,
        }
    ]
    out = c12p.summarize(rows, vstats, ["stc_1900"])
    assert out["arms"]["stc_1900__orig"]["all4"]["acc_pct"] == 75.0
    assert out["arms"]["stc_1900__orig"]["held123"]["acc_pct"] == 100.0
    assert out["arms"]["stc_1900"]["write_ms_med"] == 1100.0
    with pytest.raises(ValueError, match="Duplicate"):
        c12p.summarize(rows + rows[:1], vstats, ["stc_1900"])
