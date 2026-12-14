import json

import numpy as np
import pytest

from research.visual_memory import c1_query_retrieval as c1


def test_causal_debias_scores():
    raw = np.array([0.8, 0.5, 0.9, 0.2])
    null = np.array([0.7, 0.1, 0.85, 0.05])
    debiased = c1.causal_debias_scores(raw, null, alpha=1.0)
    # Segment 1 has highest causal gain (0.4) even though raw rank was #3
    assert int(np.argmax(debiased)) == 1
    assert np.allclose(debiased, [0.1, 0.4, 0.05, 0.15])
    with pytest.raises(ValueError):
        c1.causal_debias_scores(raw, np.zeros(3))


def test_hybrid_allocate_tokens_exact_cap_and_backbone():
    backbone = np.linspace(0, 15359, 1900, dtype=np.int64)
    scores = np.zeros(16, dtype=np.float64)
    scores[10] = 5.0
    scores[11] = 3.0

    # Pure retrieval (backbone_ratio=0.0)
    pure = c1.hybrid_allocate_tokens(scores, backbone, tgrid_area=60, num_tgrids=256, cap=1900, backbone_ratio=0.0)
    assert len(pure) == 1900 and len(np.unique(pure)) == 1900
    assert np.all(np.diff(pure) > 0)
    seg10 = np.arange(160 * 60, 176 * 60)
    assert np.isin(seg10, pure).all()

    # Hybrid (backbone_ratio=0.5): keeps 950 evenly spaced backbone anchors + top segments
    hyb = c1.hybrid_allocate_tokens(scores, backbone, tgrid_area=60, num_tgrids=256, cap=1900, backbone_ratio=0.5)
    assert len(hyb) == 1900 and len(np.unique(hyb)) == 1900
    assert np.all(np.diff(hyb) > 0)
    expected_back = backbone[np.linspace(0, len(backbone) - 1, num=950, dtype=np.int64)]
    assert np.isin(expected_back, hyb).all()
    # Remaining 950 tokens fill segment 10 (960 tokens minus those already in expected_back)
    assert np.isin(seg10, hyb).sum() >= 950


def test_retrieval_recall_and_spearman():
    oracle = np.arange(16, dtype=np.float64)
    pred = np.arange(16, dtype=np.float64)
    recall, rho = c1.retrieval_recall_vs_oracle(pred, oracle, top_k=4)
    assert recall == pytest.approx(1.0)
    assert rho == pytest.approx(1.0)

    # Tie handling & reversed array
    rev = -pred
    recall_r, rho_r = c1.retrieval_recall_vs_oracle(rev, oracle, top_k=4)
    assert recall_r == pytest.approx(0.0)
    assert rho_r == pytest.approx(-1.0)

    const = np.ones(16, dtype=np.float64)
    _, rho_c = c1.retrieval_recall_vs_oracle(const, oracle, top_k=4)
    assert rho_c == pytest.approx(0.0)


def test_summarize_c1_contrasts_and_overhead():
    budgets = (1900,)
    arms = c1.build_c1_arms(budgets)
    keys = [("v1", "q1"), ("v2", "q1")]
    rows = []
    for vid, qid in keys:
        for arm in arms:
            corr = 1 if "causal_hyb" in arm else 0
            ret_ms = 2.5 if "causal" in arm else (1.5 if "raw" in arm else 0.0)
            ibytes = 0 if arm.startswith("cand_") else 114688
            for s in range(4):
                rows.append(
                    {
                        "video_id": vid,
                        "question_id": qid,
                        "arm": arm,
                        "shift": s,
                        "correct": corr,
                        "original_pred": "A" if corr else "B",
                        "prefill_ms": 12.0,
                        "retrieval_ms": ret_ms,
                        "archive_bytes": 1024 if ibytes else 0,
                        "index_bytes": ibytes,
                    }
                )
    report = c1.summarize_c1(rows, keys, budgets=budgets, seed=55, n_boot=200)
    json.dumps(report)
    c1900 = report["c1_contrasts"]["1900"]
    assert c1900["c_lm_causal_hyb_1900_minus_cand_1900"]["delta"] == pytest.approx(1.0)
    assert c1900["c_lm_causal_hyb_1900_minus_raw_hyb_1900"]["delta"] == pytest.approx(1.0)
    assert report["overhead"]["c_lm_causal_hyb_1900"]["mean_retrieval_ms"] == pytest.approx(2.5)
    assert report["overhead"]["cand_1900"]["mean_index_bytes"] == pytest.approx(0.0)
