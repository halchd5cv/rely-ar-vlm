from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c13_evidence_recovery as c


@pytest.mark.parametrize("n", [12800, 15360])
def test_matched_interventions(n):
    seg = c.segments(n, 256)
    kept = np.linspace(0, n-1, 1900, dtype=int)
    mask = np.isin(np.arange(n), kept)
    p = c.make_plans(seg, kept, 2, 6)
    assert len(p["evict"]) == 1644
    assert not np.isin(seg[np.setdiff1d(kept, p["evict"])], [2, 6]).any()
    for group, window in (("target", 2), ("control", 6)):
        extra = np.setdiff1d(p["add_"+group], kept)
        assert len(extra) == 256 and (seg[extra] == window).all()
        np.testing.assert_array_equal(p["swap_"+group], np.union1d(p["evict"], extra))
    idx = p["swap_target"]
    pos = np.stack([np.arange(n)//100, np.arange(n)%10, np.arange(n)%5])[:, None]
    source, t = c.arrange("swap_reverse_t", idx, mask, pos)
    np.testing.assert_array_equal(idx, source)
    np.testing.assert_array_equal(t[1:], pos[1:,:,idx])
    assert not np.array_equal(t[0], pos[0,:,idx])
    source, moved = c.arrange("swap_reverse_order", idx, mask, pos)
    assert not np.array_equal(source, idx)
    np.testing.assert_array_equal(np.sort(source), idx)
    np.testing.assert_array_equal(source[mask[idx]], idx[mask[idx]])
    np.testing.assert_array_equal(moved, pos[:,:,source])


def test_tie_and_incomplete_screen():
    assert c.choose([0, 1, 1, 0, 0, 0, 0, 0]) == (1, 5)
    with pytest.raises(ValueError):
        c.choose([np.nan]*8)


def test_mock_video_and_held_summary(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    n = 12800
    feats = torch.arange(n).view(-1, 1).float()
    items = [dict(video_id="v", question_id=q, answer="A", question="?",
                  options=["A. a", "B. b", "C. c", "D. d"]) for q in ["q", "b", "c"]]
    monkeypatch.setattr(c, "encode_video", lambda *a: (feats, torch.tensor([[256,10,20]]), None))
    monkeypatch.setattr(c.base, "_run_candidate_selection_and_merge",
                        lambda **kw: (np.linspace(0,n-1,1900,dtype=int), feats+1))
    ids = torch.tensor([[1]+[9]*n+[10,11]])
    monkeypatch.setattr(c.base, "_build_prompt_ids_from_video_meta", lambda **kw: ids)
    pos = torch.arange(n+3).repeat(3,1,1)
    pos[0,0,1:-2] //= 100
    monkeypatch.setattr(c.base, "_compute_video_rope_position_ids", lambda *a, **kw: pos)

    def fake(**kw):
        length = len(kw["vis_embeds"])
        assert length == kw["input_ids"].shape[-1]-3 == kw["position_ids"].shape[-1]-3
        assert kw["position_ids"][0,0,-1] == n+2+33
        return dict(zip("ABCD", [1., 0., 0., 0.])), 0

    monkeypatch.setattr(c.base, "_run_lm_prefill_with_vis_embeds", fake)
    expected = [dict(question_id=q, shift=s, arm=a, answer="A", logits=[1., 0., 0., 0.])
                for q in ("q","b","c") for s in range(4) for a in ("full",c.BASE)]
    monkeypatch.setitem(c.ANCHORS, "q", c.fingerprint(expected))
    result = c.evaluate("q", items, SimpleNamespace(config=SimpleNamespace(video_token_id=9)),
                        SimpleNamespace(tokenizer=None), {"get_rope_index": None}, {})
    c.validate(result, "q", items)
    assert len(result["rows"]) == 101
    summary = c.summarize([result], tmp_path)
    assert summary["target"]["n"] == 3 and summary["sibling"]["n"] == 6
    assert summary["target"]["arms"][c.BASE]["correct"] == 0
    assert len((tmp_path/"held.csv").read_text().splitlines()) == 10
    result["rows"][0]["logits"][0] = 2.
    with pytest.raises(ValueError, match="checkpoint"):
        c.validate(result, "q", items)
