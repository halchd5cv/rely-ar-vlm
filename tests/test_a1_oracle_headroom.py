import json

import numpy as np
import pytest

from research.visual_memory import a1_oracle_headroom as a1


def test_segment_bounds_partition():
    bounds = a1.segment_bounds(256, 16)
    assert len(bounds) == 16
    assert bounds[0][0] == 0 and bounds[-1][1] == 256
    for i in range(len(bounds) - 1):
        assert bounds[i][1] == bounds[i + 1][0]
    assert sum(e - s for s, e in bounds) == 256


def test_counterfactual_utility_and_shift_invariance():
    base_logits = {"A": 1.0, "B": 3.0, "C": 0.5, "D": 0.0}
    u_kl0, u_gt0 = a1.counterfactual_utility(base_logits, base_logits, "B", shift=0)
    assert u_kl0 == pytest.approx(0.0, abs=1e-12)
    assert u_gt0 == pytest.approx(0.0, abs=1e-12)

    masked_logits = {"A": 2.5, "B": 1.5, "C": 0.5, "D": 0.0}
    u_kl_s0, u_gt_s0 = a1.counterfactual_utility(base_logits, masked_logits, "B", shift=0)
    assert u_kl_s0 > 0.0
    assert u_gt_s0 == pytest.approx(2.0 - (-1.0), abs=1e-12)

    # Shifted by 1: canonical B moves to C
    shifted_t = {"A": 0.0, "B": 1.0, "C": 3.0, "D": 0.5}
    shifted_m = {"A": 0.0, "B": 2.5, "C": 1.5, "D": 0.5}
    u_kl_s1, u_gt_s1 = a1.counterfactual_utility(shifted_t, shifted_m, "B", shift=1)
    assert u_kl_s1 == pytest.approx(u_kl_s0, abs=1e-12)
    assert u_gt_s1 == pytest.approx(u_gt_s0, abs=1e-12)


def test_allocate_tokens_and_uniform_exact_cap():
    u_uni = a1.uniform_indices(15360, 1900)
    assert len(u_uni) == 1900 and len(np.unique(u_uni)) == 1900
    assert np.all(np.diff(u_uni) > 0)

    scores = np.zeros(16, dtype=np.float64)
    scores[3] = 5.0
    scores[7] = 2.0
    idx = a1.allocate_tokens_from_scores(scores, tgrid_area=60, num_tgrids=256, cap=1900)
    assert len(idx) == 1900 and len(np.unique(idx)) == 1900
    assert np.all(np.diff(idx) > 0)
    # Segment 3 (tgrids 48..63, tokens 2880..3840) must be fully included
    seg3_tokens = np.arange(48 * 60, 64 * 60)
    assert np.isin(seg3_tokens, idx).all()


def test_shared_vs_per_question_aggregation():
    # Q0 cares about seg 0 (huge scale 100), Q1 cares about seg 5 (scale 1), Q2 cares about seg 10 (scale 1)
    q_scores = np.zeros((3, 16), dtype=np.float64)
    q_scores[0, 0] = 100.0
    q_scores[1, 5] = 1.0
    q_scores[2, 10] = 1.0
    normed = a1.aggregate_shared_scores(q_scores, normalize=True)
    assert normed[0] == pytest.approx(normed[5]) and normed[5] == pytest.approx(normed[10])
    unnormed = a1.aggregate_shared_scores(q_scores, normalize=False)
    assert unnormed[0] > unnormed[5]


def test_summarize_a1_gate_triggers():
    budgets = (1900,)
    arms = a1.build_arm_names(budgets)
    keys = [("v1", "q1"), ("v1", "q2"), ("v2", "q1"), ("v2", "q2")]
    rows = []
    for vid, qid in keys:
        for arm in arms:
            # Make c_oracle_kl perfect (1.0), a_oracle_kl 0.6, cand/uniform 0.5 -> headroom=0.10, c_gap=0.40
            if arm == "c_oracle_kl_1900":
                corr = 1
            elif arm == "a_oracle_kl_1900":
                corr = 1 if qid == "q1" else 0
            elif arm in ("cand_1900", "uniform_1900"):
                corr = 1 if vid == "v1" else 0
            else:
                corr = 0
            for s in range(4):
                rows.append(
                    {
                        "video_id": vid,
                        "question_id": qid,
                        "arm": arm,
                        "shift": s,
                        "correct": corr,
                        "original_pred": "A" if corr else "B",
                    }
                )
    report = a1.summarize_a1(rows, keys, budgets=budgets, seed=55, n_boot=200)
    json.dumps(report)
    g = report["a1_gates"]["1900"]
    assert g["kl_headroom_vs_best_blind"] == pytest.approx(0.0)
    assert g["kl_c_minus_a_gap"] == pytest.approx(0.5)
    assert g["c_gap_triggered_kl"] is True
    assert g["gate_pass_kl"] is False
