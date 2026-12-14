import json

import numpy as np
import pytest

from research.visual_memory import a1_oracle_headroom as a1
from research.visual_memory import c2_in_dist_recall as c2


def test_aggregate_segment_attention_mean_and_sum():
    segs = a1.segment_bounds(16, 4)
    # 16 tgrids, 2 tokens per tgrid -> 32 total tokens
    # keep 2 tokens in seg 0, 1 token in seg 1, 2 in seg 2, 0 in seg 3
    kept = np.array([0, 3, 10, 16, 17], dtype=np.int64)
    attn_1d = np.array([0.1, 0.3, 0.5, 0.2, 0.4], dtype=np.float64)

    mean_out = c2.aggregate_segment_attention(attn_1d, kept, tgrid_area=2, segments=segs, mode="mean")
    sum_out = c2.aggregate_segment_attention(attn_1d, kept, tgrid_area=2, segments=segs, mode="sum")
    assert mean_out.shape == (4,)
    assert np.allclose(mean_out, [0.2, 0.5, 0.3, 0.0])
    assert np.allclose(sum_out, [0.4, 0.5, 0.6, 0.0])

    # 2D layer matrix
    attn_2d = np.vstack([attn_1d, attn_1d * 2.0])
    mean_2d = c2.aggregate_segment_attention(attn_2d, kept, tgrid_area=2, segments=segs, mode="mean")
    assert mean_2d.shape == (2, 4)
    assert np.allclose(mean_2d[1], [0.4, 1.0, 0.6, 0.0])


def test_causal_ratio_removes_multiplicative_hub():
    # Segment 0 is a 10x attention sink (null=0.5, raw=0.5); Segment 3 has true 4x lift (null=0.01, raw=0.04)
    null = np.array([0.5, 0.1, 0.1, 0.01])
    raw = np.array([0.5, 0.1, 0.1, 0.04])
    ratio = c2.causal_ratio_scores(raw, null)
    assert int(np.argmax(ratio)) == 3
    assert ratio[0] == pytest.approx(0.0, abs=1e-6)


def test_summarize_c2_recall_identifies_causal_gain():
    # 4 videos, 3 questions, 6 layers (2 early, 2 mid, 2 late), 8 segments
    rng = np.random.default_rng(7)
    per_vid_scores = {}
    per_vid_oracle = {}
    for v_idx in range(4):
        vid = f"v{v_idx}"
        oracle = np.zeros((3, 8), dtype=np.float64)
        null = np.zeros((6, 8), dtype=np.float64)
        raw = np.zeros((3, 6, 8), dtype=np.float64)
        # Put a strong static hub at segments 0 and 1 across all layers
        null[:, 0] = 0.8
        null[:, 1] = 0.7
        for q in range(3):
            target = (v_idx + q) % 6 + 2  # segments 2..7
            oracle[q, target] = 2.0
            oracle[q, (target + 1) % 6 + 2] = 1.0
            # Layer 4 (late) raw has static hub at 0,1 plus weak signal at target; causal lifts target to #1
            raw[q, :, 0] = 0.8
            raw[q, :, 1] = 0.7
            raw[q, 4, target] = 0.3
            raw[q, 4, (target + 1) % 6 + 2] = 0.2
            raw[q, :4, :] += rng.uniform(0.0, 0.05, size=(4, 8))
        per_vid_scores[vid] = {"raw": raw, "null": null}
        per_vid_oracle[vid] = oracle

    report = c2.summarize_c2_recall(per_vid_scores, per_vid_oracle, top_k=2, seed=55, n_boot=200)
    json.dumps(report)
    assert report["best_causal"]["name"] == "causal_diff_L04" or report["best_causal"]["top2_recall"] == pytest.approx(1.0)
    assert report["best_causal"]["top2_recall"] > report["best_raw"]["top2_recall"]
    assert report["contrasts"]["best_causal_minus_best_raw"]["delta"] > 0.0
