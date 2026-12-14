import json

import numpy as np
import pytest

from research.visual_memory import eval_option_c_oqm as optc


def test_select_hybrid_groups_backbone_and_topk():
    # 10 groups; highest scores are at indices 3 and 8, while anchors at ratio=0.5 for k=4 are [0, 3, 6, 9]
    scores = np.array([0.1, 0.2, 9.5, 0.3, 8.0, 0.4, 0.5, 0.6, 7.0, 0.7], dtype=np.float64)

    hyb = optc.select_hybrid_groups_np(scores, k_groups=4, backbone_ratio=0.5)
    assert hyb.shape == (4,)
    assert np.all(np.diff(hyb) > 0)
    # k_back = 2 -> linspace(0, 9, 2) = [0, 9]; remaining 2 slots must pick indices 2 (9.5) and 4 (8.0)
    assert hyb.tolist() == [0, 2, 4, 9]

    pure = optc.select_hybrid_groups_np(scores, k_groups=4, backbone_ratio=0.0)
    assert pure.tolist() == [2, 4, 8, 9]

    all_back = optc.select_hybrid_groups_np(scores, k_groups=4, backbone_ratio=1.0)
    assert all_back.tolist() == [0, 3, 6, 9]

    capped = optc.select_hybrid_groups_np(scores, k_groups=20, backbone_ratio=0.5)
    assert capped.tolist() == list(range(10))


def test_aggregate_band_scores_ignores_outside_layers_and_debias_hub():
    num_layers, num_groups = 28, 12
    raw = [np.zeros(num_groups, dtype=np.float64) for _ in range(num_layers)]
    null = [np.zeros(num_groups, dtype=np.float64) for _ in range(num_layers)]

    # Inject severe corruption in shallow L00..L08 and final L27 pointing to group 1
    for l in list(range(0, 9)) + [27]:
        raw[l][1] = 10_000.0
        null[l][1] = -5_000.0

    # Inside L09..L26: group 4 is a static hub (high in both raw and null), group 7 is true query target
    for l in range(9, 27):
        scale = 1.0 + 10.0 * (l - 9)  # wildly varying layer scales to test z-scoring
        raw[l][4] = 8.0 * scale
        null[l][4] = 7.5 * scale
        raw[l][7] = 5.0 * scale
        null[l][7] = 0.0

    cons = optc.aggregate_band_scores_np(raw, null, layer_start=9, layer_end=26, alpha=1.0, zscore=True)
    assert cons.shape == (num_groups,)
    assert int(np.argmax(cons)) == 7
    assert cons[7] > cons[4]
    assert cons[7] > cons[1]


def test_summarize_option_c_contrasts_and_overhead():
    budgets = (1900,)
    arms = optc.build_option_c_arms(budgets)
    keys = [("v1", "q1"), ("v2", "q1")]
    rows = []
    for vid, qid in keys:
        for arm in arms:
            corr = 1 if "consensus" in arm else 0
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
                        "write_ms": 1930.0,
                        "neutral_ms": 0.0,
                        "read_ms": 180.0,
                        "kv_bytes": 327_720_960,
                        "group_key_bytes": 27_238_400,
                    }
                )
    report = optc.summarize_option_c(rows, keys, budgets=budgets, seed=55, n_boot=200)
    json.dumps(report)
    c1900 = report["option_c_contrasts"]["1900"]
    assert c1900["optc_consensus_hyb_causal_1900_minus_hyb_raw_1900"]["delta"] == pytest.approx(1.0)
    assert c1900["optc_hyb_sel_causal_1900_minus_hyb_raw_1900"]["delta"] == pytest.approx(0.0)
    assert report["overhead"]["optc_consensus_hyb_causal_1900"]["kept_vis"] == 1888
