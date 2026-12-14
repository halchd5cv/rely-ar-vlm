import json

import numpy as np
import pytest

from research.visual_memory import eval_option_c_v2 as v2


def test_blend_hybrid_features_preserves_backbone_merged_and_raw_off_backbone():
    raw = np.arange(20, dtype=np.float32).reshape(10, 2)
    merged = raw + 1000.0
    backbone_idx = np.array([1, 4, 7], dtype=np.int64)
    selected_idx = np.array([0, 1, 3, 4, 9], dtype=np.int64)

    blended = v2.blend_hybrid_features(raw, merged, selected_idx, backbone_idx)
    assert blended.shape == (5, 2)
    # 1 and 4 are in backbone_idx -> merged; 0, 3, 9 -> raw
    assert np.allclose(blended[0], raw[0])
    assert np.allclose(blended[1], merged[1])
    assert np.allclose(blended[2], raw[3])
    assert np.allclose(blended[3], merged[4])
    assert np.allclose(blended[4], raw[9])


def test_score_segments_from_c2_attentions_modes_and_debiasing():
    rng = np.random.default_rng(7)
    num_layers, num_segs = 28, 16
    raw = np.full((num_layers, num_segs), 0.01, dtype=np.float64)
    null = np.full((num_layers, num_segs), 0.01, dtype=np.float64)

    # Layer 26 raw peak at segment 3
    raw[26, 3] = 0.25
    l26_s = v2.score_segments_from_c2_attentions(raw, null, "l26_raw")
    assert int(np.argmax(l26_s)) == 3

    # Late band (L18..L27): segment 5 is a static hub (high in both raw & null), segment 10 is query-specific
    for l in range(18, 28):
        raw[l, 5] = 0.40 + rng.uniform(0.0, 0.01)
        null[l, 5] = 0.40
        raw[l, 10] = 0.15
        null[l, 10] = 0.01

    late_raw_s = v2.score_segments_from_c2_attentions(raw, null, "late_raw")
    assert int(np.argmax(late_raw_s)) == 5

    late_causal_s = v2.score_segments_from_c2_attentions(raw, null, "late_causal")
    assert int(np.argmax(late_causal_s)) == 10
    assert late_causal_s[10] > late_causal_s[5]


def test_summarize_optc_v2_contrasts_and_overhead():
    budgets = (1900,)
    arms = v2.build_optc_v2_arms(budgets)
    keys = [("v1", "q1"), ("v2", "q1")]
    rows = []
    for vid, qid in keys:
        for arm in arms:
            corr = 1 if "late_causal" in arm else 0
            for s in range(4):
                rows.append(
                    {
                        "video_id": vid,
                        "question_id": qid,
                        "arm": arm,
                        "shift": s,
                        "correct": corr,
                        "original_pred": "A" if corr else "B",
                        "kept_vis": 1900,
                        "write_ms": 120.0,
                        "localize_ms": 45.0 if "optc_v2" in arm else 0.0,
                        "read_ms": 90.0,
                        "archive_bytes_bf16": 100_000_000 if "optc_v2" in arm else 0,
                        "archive_bytes_4bit": 37_500_000 if "optc_v2" in arm else 0,
                    }
                )
    report = v2.summarize_optc_v2(rows, keys, budgets=budgets, seed=55, n_boot=200)
    json.dumps(report)
    c1900 = report["optc_v2_contrasts"]["1900"]
    assert c1900["optc_v2_late_causal_1900_minus_cand_1900"]["delta"] == pytest.approx(1.0)
    assert c1900["optc_v2_late_causal_1900_minus_late_raw_1900"]["delta"] == pytest.approx(1.0)
    assert report["overhead"]["optc_v2_late_causal_1900"]["mean_archive_bytes_4bit"] == pytest.approx(37_500_000.0)
