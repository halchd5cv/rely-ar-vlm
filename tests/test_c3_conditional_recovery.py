import numpy as np
import pytest

from research.visual_memory import c3_conditional_recovery as c


def test_matched_candidates_uniform_and_rng():
    b = c.a1.uniform_indices(15360, 1900)
    x = c.plans(15360, b, "v")
    assert x.shape == (20, 3800)
    assert (np.diff(x) > 0).all()
    common = np.intersect1d(x[0], x[1])
    assert len(common) == 3300 and np.isin(b, common).all()
    for i, row in enumerate(x):
        assert np.isin(common, row).all()
        if i < 16:
            assert (np.setdiff1d(row, common) // 960 == i).all()
    np.testing.assert_array_equal(x, c.plans(15360, b, "v"))
    assert not np.array_equal(x[16], c.plans(15360, b, "other")[16])
    expected = c.v2.c1.hybrid_allocate_tokens(np.ones(1), b, 60, 256, 3800, .5, [(0, 256)])
    np.testing.assert_array_equal(x[-1], expected)
    with pytest.raises(ValueError):
        c.plans(15360, np.arange(1900), "v")


def test_original_selects_only_and_ties_are_averaged():
    z = np.zeros((3, 4, len(c.ARMS), 4))
    scores = np.eye(3, 16)
    for q in range(3):
        z[q, 0, q, q] = 2
        for shift in [1, 2, 3]:
            z[q, shift, :, (q+shift+1) % 4] = 1
            z[q, shift, q, (q+shift) % 4] = 2
    x = c.metrics(z, "ABC", scores, np.ones_like(scores))
    np.testing.assert_array_equal(x["conditional_gt"], np.ones(3))
    np.testing.assert_array_equal(x["swap_mean"], np.zeros(3))
    np.testing.assert_allclose(x["shared_gt"], 1/3)
    np.testing.assert_allclose(x["a1_gt"], 1/16)
    np.testing.assert_allclose(x["cand"], 0)
    z[:, 1:, :, :] = z[:, 1:, ::-1, :]
    # A held-out winner cannot alter the original-order choice.
    np.testing.assert_allclose(c.metrics(z, "ABC", scores)["conditional_gt"], 0)
    z[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        c.metrics(z, "ABC", scores)


def test_video_bootstrap_and_minimum_gate():
    z = np.zeros((3, 4, len(c.ARMS), 4))
    x = c.metrics(z, "AAA", np.ones((3, 16)))
    x["conditional_gt"] = np.ones(3)
    assert not c.summarize([x])["position_pass"]
    report = c.summarize([x]*32)
    assert report["position_pass"]
    assert report["paired"]["conditional_gt_minus_cand"]["ci95_pp"] == [100, 100]
    assert not report["a1_included"]


def test_mock_video_roundtrip(monkeypatch, tmp_path):
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    feats = torch.randn(15360, 16).bfloat16()
    grid = torch.tensor([[256, 12, 20]])
    items = [dict(video_id="v", question_id=str(i), question=str(i),
                  answer="ABC"[i], options=list("abcd")) for i in range(3)]
    model = SimpleNamespace(config=SimpleNamespace(video_token_id=9), device="cpu")
    monkeypatch.setattr(c, "encode_video", lambda *a: (feats, grid, None))
    monkeypatch.setattr(c.base, "_run_candidate_selection_and_merge",
                        lambda **kw: (c.a1.uniform_indices(len(feats), kw["cap"]), feats.clone()))
    monkeypatch.setattr(c.base, "_build_prompt_ids_from_video_meta",
                        lambda **kw: torch.tensor([[1] + [9] * len(feats) + [2, 3]]))
    monkeypatch.setattr(c.base, "_compute_video_rope_position_ids",
                        lambda *a, **kw: torch.arange(len(feats)+3).expand(3, 1, -1))
    monkeypatch.setattr(c.v2.c2, "_extract_prompt_attention", lambda *a, **kw: np.ones((28, 1900)))

    def qa(**kw):
        assert kw["vis_embeds"].shape == (3800, 16)
        assert kw["position_ids"].shape == (3, 1, 3803)
        assert kw["position_ids"][0, 0, -1] == len(feats)+2+33
        return dict(A=1., B=0., C=0., D=0.), 1.

    monkeypatch.setattr(c.base, "_run_lm_prefill_with_vis_embeds", qa)
    data = c.evaluate(items, model, SimpleNamespace(tokenizer=None), {"get_rope_index": None}, {}, "T33")
    path = tmp_path / "video_01.npz"
    np.savez_compressed(path, **data)
    with np.load(path) as z:
        x = c.video_metrics(z, "video_01")
        assert z["archive_bytes"] == len(feats)*12
        np.testing.assert_allclose(x["conditional_gt"], [0, 1/3, 1/3])
