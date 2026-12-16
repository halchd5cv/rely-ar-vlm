import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c20_localization as c


@pytest.mark.parametrize("n",[12800,15360])
def test_matched_bidirectional_groups(n):
    seg = c.segments(n,256)
    anchor = np.linspace(0,n-1,1900,dtype=int)
    plans = c.make_plans(seg,anchor)
    specs = c.interventions(seg,plans)
    assert len(specs)==34 and tuple(specs)[:2]==c.ENDPOINTS
    layout = plans["equal_2"]
    for j,name in enumerate(c.ENDPOINTS):
        original = specs[name][0]
        donor = specs[c.ENDPOINTS[1-j]][0]
        for family in c.FAMILIES:
            used = np.zeros(len(layout),int)
            for i in range(8):
                src,coords = specs[f"{j}_{family}_{i}"]
                np.testing.assert_array_equal(coords,layout)
                swapped = src!=original
                used += swapped
                assert swapped.sum()==200 and len(np.unique(src))==3500
                np.testing.assert_array_equal(src[swapped],donor[swapped])
                expected = np.eye(8,dtype=int)[i]*200 if family=="local" else [25]*8
                np.testing.assert_array_equal(np.bincount(seg[coords[swapped]],minlength=8),expected)
            np.testing.assert_array_equal(used,~np.isin(layout,anchor))


def test_screen_does_not_look_at_held_shifts():
    rows=[]
    for shift in range(4):
        for j,a in enumerate(c.ENDPOINTS):
            def add(arm,margin):
                rows.append(dict(arm=arm,question_id="q",shift=shift,margin=margin,
                                 pred="A",logits=[margin,0.,0.,0.]))
            add(a,1.)
            for family in c.FAMILIES:
                for i in range(8):
                    amount = int(i in (0,1)) if not shift else i
                    add(f"{j}_{family}_{i}",1.+amount*(2 if family=="local" else 1))
    groups=c.analyze_video(dict(video_id="v",rows=rows))
    assert [g["group"] for g in groups if g["selected"]]==[0,1,0,1]
    metrics=c.video_metrics(groups)
    assert metrics["top_gap_held_abs_margin"]==0.5
    assert metrics["local_lift_held_abs_margin"]==-6


def test_mock_run(monkeypatch,tmp_path):
    t = pytest.importorskip("torch")
    n = 15360
    for name in ("synchronize","reset_peak_memory_stats","max_memory_allocated"):
        monkeypatch.setattr(t.cuda,name,lambda: 123)
    items = [dict(video_id="v",question_id=str(i),question="private",answer="B",
                  frame_paths=["frame"],options=["A. a","B. b","C. c","D. d"]) for i in range(3)]
    def encode(items,*args,vision_prompt):
        assert items==[{"frame_paths":["frame"]}] and "private" not in vision_prompt
        return t.arange(n).reshape(-1,1),t.tensor([[256,12,20]]),None
    monkeypatch.setattr(c,"encode_video",encode)
    monkeypatch.setattr(c.base,"select_streaming_zero_probe",
                        lambda f,**kw: np.linspace(0,n-1,kw["budget"],dtype=int))
    ids=t.tensor([[1]+[9]*n+[10,11]])
    monkeypatch.setattr(c.base,"_build_prompt_ids_from_video_meta",lambda **kw: ids)
    monkeypatch.setattr(c.base,"_compute_video_rope_position_ids",lambda *a,**kw:t.arange(n+3).repeat(3,1,1))
    seg=c.segments(n,256)
    specs=c.interventions(seg,c.make_plans(seg,np.linspace(0,n-1,1900,dtype=int)))
    calls=iter(pair for pair in specs.values() for _ in range(12))
    def score(**kw):
        assert kw["position_ids"][0,0,-1]==n+35
        src,coords=next(calls)
        np.testing.assert_array_equal(kw["vis_embeds"].flatten().numpy(),src)
        np.testing.assert_array_equal(kw["position_ids"][0,0,1:-2].numpy(),coords+1)
        return dict(zip("ABCD",[1.,float(kw["vis_embeds"].min()>=n)*2,0.,0.])),0
    monkeypatch.setattr(c.base,"_run_lm_prefill_with_vis_embeds",score)
    monkeypatch.setitem(c.DIGESTS,"v","ok")
    with monkeypatch.context() as patch:
        patch.setattr(c,"signature",lambda case:"ok")
        case=c.evaluate("v",items,SimpleNamespace(config=SimpleNamespace(video_token_id=9)),
                    SimpleNamespace(tokenizer=None),{"get_rope_index":None},{})
    monkeypatch.setitem(c.REFERENCES,"v",(True,""))
    monkeypatch.setitem(c.DIGESTS,"v",c.signature(case))
    c.validate(json.loads(json.dumps(case)), "v",items)
    assert c.summarize([case],tmp_path)["replay8"]["top_gap_held_abs_margin"]==0
    assert len(case["rows"])==408
    last=case["rows"][-1]
    h=last["position_hash"]
    last["position_hash"]="changed"
    with pytest.raises(ValueError,match="position"):
        c.validate(case,"v",items)
    last["position_hash"]=h
    case["indices"]["derived_2"][1]=0
    with pytest.raises(ValueError):
        c.validate(case,"v",items)
