import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c14_window_recovery as ref
from research.visual_memory import c15_budget_allocation as c


def test_budget_and_spans():
    seg = c.segments(15360, 256)
    kept = np.linspace(0, len(seg)-1, 1900, dtype=int)
    for target, control, _ in c.FROZEN.values():
        plans = c.make_plans(seg, kept, target, control)
        for name, idx in plans.items():
            assert len(idx) == 3500 and np.all(np.diff(idx) > 0)
            assert np.isin(kept, idx).all()
            counts = np.bincount(seg[np.setdiff1d(idx, kept)], minlength=8)
            if name == "uniform":
                assert (counts == 200).all()
            elif name == "mixed":
                assert counts[target] == 800
                assert sorted(np.delete(counts,target)) == [114]*5 + [115]*2
            else:
                assert counts[target if name == "local" else control] == 1600
    with pytest.raises(ValueError, match="Insufficient"):
        c.make_plans(seg, np.arange(1900), 0, 4)


def test_pool_from_original():
    torch = pytest.importorskip("torch")
    f = torch.tensor([[1.,0.],[3.,0.],[0.,2.],[0.,4.]])
    out = c.pool(f, np.array([0,2]), 2)
    assert torch.equal(out, torch.tensor([[2.,0.],[0.,3.]]))


def test_complete_case(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    n = 15360
    feats = torch.arange(n).reshape(n,1).float()
    kept = np.linspace(0,n-1,1900,dtype=int)
    items = [dict(video_id="v", question_id=q, answer="A", question="?",
                  options=["A. a","B. b","C. c","D. d"]) for q in ("660-2","660-1","660-3")]
    monkeypatch.setattr(c, "encode_video", lambda *a: (feats, torch.tensor([[256,12,20]]), None))
    monkeypatch.setattr(c.base, "_run_candidate_selection_and_merge", lambda **kw: (np.linspace(0,n-1,kw['cap'],dtype=int),feats+n))
    def pool(raw, idx, grids):
        assert raw is feats and grids == 256 and len(idx) == 3500
        return raw[idx]
    monkeypatch.setattr(c, "pool", pool)
    ids = torch.tensor([[1]+[9]*n+[10,11]])
    monkeypatch.setattr(c.base, "_build_prompt_ids_from_video_meta", lambda **kw: ids)
    pos = torch.arange(n+3).repeat(3,1,1)
    monkeypatch.setattr(c.base, "_compute_video_rope_position_ids", lambda *a, **kw: pos)
    def fake(**kw):
        x = kw["vis_embeds"].flatten()
        p = kw["position_ids"][0,0]
        assert p[-1] == n+2+33 and p[-2] == n+1
        np.testing.assert_array_equal((x%n).numpy()+1, p[1:-2].numpy())
        return dict(zip("ABCD", [1.,0.,0.,0.])), 0

    monkeypatch.setattr(c.base, "_run_lm_prefill_with_vis_embeds", fake)
    checker = c.check_anchors
    with monkeypatch.context() as patch:
        patch.setattr(c, "check_anchors", lambda case: None)
        result = c.evaluate("660-2", items, SimpleNamespace(config=SimpleNamespace(video_token_id=9)),
                            SimpleNamespace(tokenizer=None), {"get_rope_index":None}, {})
    monkeypatch.setitem(ref.ANCHORS, "660-2", ref.fingerprint(result["rows"]))
    monkeypatch.setitem(c.FROZEN, "660-2", (4,0,ref.signature(result)))
    case = json.loads(json.dumps(result))
    c.validate(case, "660-2", items)
    summary = c.summarize([case],tmp_path)
    assert summary["shared_held"]["n"] == 2
    assert summary["target"]["n"] == 3 and summary["sibling"]["n"] == 6
    assert summary["full_only"]["n"] == 0
    assert len((tmp_path/"held.csv").read_text().splitlines()) == 10
    assert len(case["rows"]) == 69
    assert all(r["tokens"]==3500 for r in case["rows"] if r["arm"] in c.MATCHED)
    case["indices"]["mixed"][0] = -1
    with pytest.raises(ValueError, match="Allocation"):
        c.validate(case, "660-2", items)
    case["indices"] = result["indices"]
    case["selected"] = 1
    with pytest.raises(ValueError, match="C13"):
        checker(case)
    case["selected"] = 4
    case["rows"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        c.validate(case, "660-2", items)


def test_ties_and_paired(tmp_path):
    rows = [dict(question_id="660-2",shift=1,arm=a,correct=1,pred="A",tokens=3500,
                 margin=float(a in ("full","mixed"))) for a in c.ARMS]
    s = c.summarize([dict(rows=rows,target="660-2",video_id="v",selected=4,control=0)],tmp_path)
    assert s["shared_held"]["mixed_vs"]["local"]["strict_wins"] == 1
    assert s["full_only"]["arms"]["uniform"]["ties"] == 1
