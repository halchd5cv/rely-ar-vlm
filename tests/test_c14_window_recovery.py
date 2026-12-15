import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c14_window_recovery as c


@pytest.mark.parametrize("n", [12800, 15360])
def test_complementary_sources(n):
    torch = pytest.importorskip("torch")
    seg = c.segments(n, 256)
    kept = np.linspace(0,n-1,1900,dtype=int)
    feats = torch.arange(n)[:,None]
    merged = feats + n
    assert set(c.FROZEN) == set(c.ANCHORS)
    for target, control, _ in c.FROZEN.values():
        plans = c.make_plans(seg, kept, target, control)
        for name, window in (("target",target),("control",control)):
            inside = seg == window
            for action, raw in (("restore",inside),("compress",~inside)):
                plan = plans[action+"_"+name]
                got = c.features_for(plan, feats, merged).flatten().numpy()
                expected = [i if raw[i] else i+n for i in np.union1d(kept,np.flatnonzero(raw))]
                np.testing.assert_array_equal(got, expected)
                assert np.all(np.diff(got % n) > 0)
            assert len(plans["restore_"+name][0])+len(plans["compress_"+name][0]) == n+1900
    assert torch.equal(merged, feats+n)
    with pytest.raises(ValueError):
        c.make_plans(seg, kept[::-1], 2, 6)


def test_complete_case(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    n = 15360
    feats = torch.arange(n).reshape(n,1).float()
    kept = np.linspace(0,n-1,1900,dtype=int)
    items = [dict(video_id="v", question_id=q, answer="A", question="?",
                  options=["A. a","B. b","C. c","D. d"]) for q in ("660-2","660-1","660-3")]
    monkeypatch.setattr(c, "encode_video", lambda *a: (feats, torch.tensor([[256,12,20]]), None))
    monkeypatch.setattr(c.base, "_run_candidate_selection_and_merge", lambda **kw: (kept,feats+n))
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
    monkeypatch.setitem(c.ANCHORS, "660-2", c.fingerprint(result["rows"]))
    monkeypatch.setitem(c.FROZEN, "660-2", (4,0,c.signature(result)))
    case = json.loads(json.dumps(result))
    c.validate(case, "660-2", items)
    summary = c.summarize([case],tmp_path)
    assert summary["shared_held"]["n"] == 2
    assert summary["target"]["n"] == 3 and summary["sibling"]["n"] == 6
    assert summary["full_only"]["n"] == 0
    assert len((tmp_path/"held.csv").read_text().splitlines()) == 10
    case["selected"] = 1
    with pytest.raises(ValueError, match="C13"):
        checker(case)
    case["selected"] = 4
    case["rows"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        c.validate(case, "660-2", items)


def test_recovery_patterns_exclude_ties(tmp_path):
    rows = []
    for shift in (1,2,3):
        for a in c.ARMS:
            positive = a == "full" or (a == "restore_target" and shift == 1) or (
                a == "compress_target" and shift == 2)
            rows.append(dict(question_id="660-2", shift=shift, arm=a, correct=1, pred="A",
                             tokens=1900, margin=float(positive)))
    summary = c.summarize([dict(rows=rows, target="660-2", video_id="v", selected=4, control=0)], tmp_path)
    s = summary["full_only"]
    assert s["full_only_patterns"]["target"] == dict(inside_only=1, outside_only=1, neither=1, either=0)
    assert s["arms"]["restore_target"]["strict_fixed"] == 1
    assert s["arms"]["restore_target"]["ties"] == 2
