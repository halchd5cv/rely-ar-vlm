import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c19_content_position as c


@pytest.mark.parametrize("n",[12800,15360])
def test_factorial(n):
    seg = c.segments(n,256)
    anchor = np.linspace(0,n-1,1900,dtype=int)
    plans = c.make_plans(seg,anchor)
    specs = c.interventions(seg, plans)
    assert len(specs)==22 and tuple(specs)[:6]==c.NATURAL
    for quota in c.QUOTAS:
        layout = plans[quota+"_2"]
        fixed = np.isin(layout,anchor)
        for i in c.PHASES:
            for j in c.PHASES:
                content,pos = specs[c.cell(quota,i,j)]
                for source,p in [(content,i),(pos,j)]:
                    np.testing.assert_array_equal(np.sort(source),plans[f"{quota}_{p}"])
                    np.testing.assert_array_equal(source[fixed],anchor)
                    np.testing.assert_array_equal(seg[source],seg[layout])
                assert np.array_equal(content,pos)==(i==j)
    plans["equal_1"][1]=plans["equal_1"][0]
    with pytest.raises(ValueError):
        c.interventions(seg,plans)


def test_flip_direction():
    rows = []
    for a in c.NATURAL:
        rows.append(dict(question_id="q",shift=1,arm=a,pred=a[-1],margin=1.))
    for quota in c.QUOTAS:
        for i in c.PHASES:
            for j in c.PHASES:
                if i==j==2:
                    continue
                rows.append(dict(question_id="q",shift=1,arm=c.cell(quota,i,j),pred=str(i),margin=1.))
    result = c.contrasts(dict(rows=rows))
    assert result["flip_gap_pp"]==100 and result["order_flip_pct"]==0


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
    assert c.summarize([case],tmp_path)["replay8"]["both"]["flip_gap_pp"]==0
    assert len(case["rows"])==264
    last=case["rows"][-1]
    h=last["position_hash"]
    last["position_hash"]="changed"
    with pytest.raises(ValueError,match="positions"):
        c.validate(case,"v",items)
    last["position_hash"]=h
    case["indices"]["derived_2"][1]=0
    with pytest.raises(ValueError):
        c.validate(case,"v",items)
