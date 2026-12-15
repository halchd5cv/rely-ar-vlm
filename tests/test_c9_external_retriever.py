import numpy as np
import pytest

from research.visual_memory import c9_external_retriever as ext


def test_aggregate_frame_sims_to_segments_mean_and_max():
    # 2 questions, 16 segments x 2 frames = 32 frames
    sims = np.zeros((2, 32), dtype=np.float64)
    sims[0, 6:8] = [0.2, 0.8]   # segment 3 -> mean 0.5, max 0.8
    sims[1, 10:12] = [0.1, 0.9]  # segment 5 -> mean 0.5, max 0.9

    agg = ext.aggregate_frame_sims_to_segments(sims, num_segments=16)
    assert agg["mean_pool"].shape == (2, 16)
    assert agg["max_pool"].shape == (2, 16)
    assert agg["mean_pool"][0, 3] == pytest.approx(0.5)
    assert agg["max_pool"][0, 3] == pytest.approx(0.8)
    assert agg["max_pool"][1, 5] == pytest.approx(0.9)


def test_tie_split_top4_recall_handles_ties():
    gt = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0, 0.0])
    pred = np.array([1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    # gt top-4 weights: [1, 1, 1, 0.5, 0.5, 0, 0, 0]
    # pred top-4 weights: [1, 1, 1, 1, 0, 0, 0, 0]
    # expected overlap = (1 + 1 + 1 + 0.5) / 4 = 3.5 / 4 = 0.875
    assert ext.tie_split_top4_recall(pred, gt, k=4) == pytest.approx(0.875)
