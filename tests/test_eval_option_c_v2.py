import json

import numpy as np
import pytest

from research.visual_memory import eval_option_c_v2 as v2


@pytest.mark.parametrize("precision", ["bf16", "int4"])
def test_packed_archive_and_compact_backbone(precision):
    torch = pytest.importorskip("torch")
    x = torch.arange(16).repeat(10, 2).bfloat16()
    x[:, 16:] = -7
    x[:, 0] = torch.arange(10)
    x[:, 1] = 0
    original = x.clone()
    bank = v2.FeatureArchive(x, precision)
    assert bank.nbytes == (640 if precision == "bf16" else 240)
    if precision == "int4":
        assert bank.data.dtype == torch.uint8
        x.zero_()  # the archive cannot read the source again
    sel = np.array([0, 1, 3, 4, 9])
    merged = torch.full((3, 32), 1000, dtype=torch.bfloat16)
    result = v2.blend_hybrid_features(bank, merged, sel, np.array([1, 4, 7]))
    assert torch.equal(result[[0, 2, 4]], original[[0, 3, 9]])
    assert torch.equal(result[[1, 3]], merged[:2])


def test_late_ratio_matches_c2_pool_before_log():
    raw = np.ones((28, 16))
    raw[-1, 0] = 100
    expected = v2.c2.causal_ratio_scores(raw[18:].mean(0), np.ones(16))
    np.testing.assert_allclose(v2.score_segments_from_c2_attentions(raw, np.ones_like(raw), "late_causal"), expected)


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
                        "archive_bytes": 37_500_000 if "optc_v2" in arm else 0,
                        "storage_bytes": 37_501_000 if "optc_v2" in arm else 1000,
                        "backbone_bytes": 1000,
                        "archive_write_ms": 1, "neutral_ms": 0, "assemble_ms": 5, "qa_ms": 40,
                    }
                )
    report = v2.summarize_optc_v2(rows, keys, budgets=budgets, seed=55, n_boot=200)
    json.dumps(report)
    assert report["arms"]["cand_1900"]["stable_questions"] == 2
    assert report["arms"]["cand_1900"]["all_correct_questions"] == 0
    c1900 = report["optc_v2_contrasts"]["1900"]
    assert c1900["optc_v2_late_causal_1900_minus_cand_1900"]["delta"] == pytest.approx(1.0)
    assert c1900["optc_v2_late_causal_1900_minus_late_raw_1900"]["delta"] == pytest.approx(1.0)
    assert report["overhead"]["optc_v2_late_causal_1900"]["mean_archive_bytes"] == pytest.approx(37_500_000.0)


def test_video_precision_pair_uses_same_routes(monkeypatch, tmp_path):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    feats = torch.randn(32, 16).bfloat16()
    grid = torch.tensor([[8, 4, 4]])
    items = [dict(video_id="v", question_id=str(i), question=str(i),
                  answer="A", options=list("abcd")) for i in range(3)]
    model = SimpleNamespace(config=SimpleNamespace(video_token_id=9), device="cpu")
    monkeypatch.setattr(v2, "encode_video", lambda *a: (feats, grid, None))
    monkeypatch.setattr(v2.base, "_run_candidate_selection_and_merge",
                        lambda **kw: (np.arange(0, 32, 32 // kw["cap"]), feats.clone()))
    monkeypatch.setattr(v2.base, "_build_prompt_ids_from_video_meta",
                        lambda **kw: torch.tensor([[1] + [9] * 32 + [2, 3]]))
    monkeypatch.setattr(v2.base, "_compute_video_rope_position_ids",
                        lambda *a, **kw: torch.arange(35).expand(3, 1, -1))

    def attention(sub, processor, bank, grid, seconds, idx, prompt, *a, total_vis):
        assert len(bank) == len(idx) == 8 and total_vis == 32
        x = np.ones((28, 8))
        if prompt.isdigit():
            x[:, int(prompt) * 2] = 10
        return x

    def qa(**kw):
        n = len(kw["vis_embeds"])
        assert n in (8, 16) and kw["input_ids"].shape[1] == n + 3
        assert kw["position_ids"].shape[-1] == len(kw["keep_mask"]) == n + 3
        return dict(A=1.0, B=0.0, C=0.0, D=0.0), 1.0

    monkeypatch.setattr(v2.c2, "_extract_prompt_attention", attention)
    monkeypatch.setattr(v2.base, "_run_lm_prefill_with_vis_embeds", qa)
    for precision in ("int4", "bf16"):
        rows = v2.evaluate_video(items, model, SimpleNamespace(tokenizer=None), {"get_rope_index": None},
                                 {}, tmp_path / (precision + ".npz"), budgets=(8, 16),
                                 backbone_cap=8, num_segments=4, precision=precision)
        assert len(rows) == 3 * 4 * len(v2.build_optc_v2_arms((8, 16)))
        assert max(r["archive_bytes"] for r in rows) == (384 if precision == "int4" else 1024)
    with np.load(tmp_path / "int4.npz") as a, np.load(tmp_path / "bf16.npz") as b:
        for k in a.files:
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(a["idx_0_swap1_16"], a["idx_1_l26_raw_16"])
        assert not np.array_equal(a["idx_0_swap1_16"], a["idx_0_l26_raw_16"])
