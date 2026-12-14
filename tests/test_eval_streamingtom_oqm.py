import json

import numpy as np
import pytest

from research.visual_memory import eval_streamingtom_oqm as oqm


def test_quantize_dequantize_4bit_roundtrip_and_compression():
    rng = np.random.default_rng(42)
    x = rng.normal(loc=0.0, scale=1.0, size=(1, 4, 64, 128)).astype(np.float32)
    packed, scales, mins, seq_len = oqm.quantize_group_4bit_np(x, group_size=16, bits=4)
    assert seq_len == 64
    assert packed.dtype == np.uint8 and packed.shape == (1, 4, 32, 128)

    # Check exact group_size=16 4-bit + bf16 scale/min ratio: (0.5 + 2*2/16) / 2 = 3/8 = 0.375
    raw_bf16_bytes = x.size * 2
    packed_bytes = packed.nbytes + (scales.size + mins.size) * 2
    assert packed_bytes == raw_bf16_bytes * 3 // 8

    recon = oqm.dequantize_group_4bit_np(packed, scales, mins, seq_len, group_size=16, bits=4)
    assert recon.shape == x.shape
    max_err = float(np.max(np.abs(recon - x)))
    assert max_err < 0.35
    cos = float(np.sum(recon * x) / (np.linalg.norm(recon) * np.linalg.norm(x)))
    assert cos > 0.995


def test_score_groups_gqa_and_chronological_topk():
    # 28 query heads, 4 kv heads (GQA=7), L_q=3, D=8, G=10
    rng = np.random.default_rng(7)
    gk = rng.normal(size=(10, 4, 8)).astype(np.float32)
    # Construct q aligned strongly with group 7 across all heads
    q = np.zeros((1, 28, 3, 8), dtype=np.float32)
    for kv_h in range(4):
        q[0, kv_h * 7 : (kv_h + 1) * 7, :, :] = gk[7, kv_h]
    scores = oqm.score_groups_gqa_np(q, gk)
    assert scores.shape == (10,)
    assert int(np.argmax(scores)) == 7

    top3 = oqm.select_topk_groups_np(scores, 3)
    assert len(top3) == 3 and 7 in top3
    assert np.all(np.diff(top3) > 0)


def test_summarize_oqm_contrasts_and_overhead():
    budgets = (1900,)
    arms = oqm.build_oqm_arms(budgets, include_fp16=True)
    keys = [("v1", "q1"), ("v2", "q1")]
    rows = []
    for vid, qid in keys:
        for arm in arms:
            corr = 1 if "causal" in arm else 0
            kv_b = 10_000_000 if "4bit" in arm else 32_000_000
            for s in range(4):
                rows.append(
                    {
                        "video_id": vid,
                        "question_id": qid,
                        "arm": arm,
                        "shift": s,
                        "correct": corr,
                        "original_pred": "A" if corr else "B",
                        "kept_vis": 1888,
                        "write_ms": 1500.0,
                        "read_ms": 95.0,
                        "kv_bytes": kv_b,
                        "group_key_bytes": 2_000_000,
                    }
                )
    report = oqm.summarize_oqm(rows, keys, budgets=budgets, include_fp16=True, seed=55, n_boot=200)
    json.dumps(report)
    c1900 = report["oqm_contrasts"]["1900"]
    assert c1900["oqm_4bit_causal_1900_minus_raw_1900"]["delta"] == pytest.approx(1.0)
    assert c1900["oqm_4bit_raw_1900_minus_fp16_1900"]["delta"] == pytest.approx(0.0)
    assert report["overhead"]["oqm_4bit_raw_1900"]["kept_vis"] == 1888
