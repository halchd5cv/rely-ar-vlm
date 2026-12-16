import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c17_quota_offset as c


@pytest.mark.parametrize("n", [12800,15360])
def test_sampling(n):
    seg = c.segments(n,256)
    anchor = np.linspace(0,n-1,1900,dtype=int)
    plans = c.make_plans(seg,anchor)
    assert set(c.REFERENCES)==set(c.DIGESTS)
    for p,(left,right) in c.PAIRS.items():
        for a,old in ((left,"segmented"),(right,"global")):
            assert len(plans[a])==3500 and np.all(np.diff(plans[a])>0)
            assert np.isin(anchor,plans[a]).all()
            extra = np.setdiff1d(plans[a],anchor)
            expected = np.setdiff1d(plans[old],anchor)
            for i in range(8):
                pool = np.setdiff1d(np.flatnonzero(seg==i),anchor)
                k = int((seg[expected]==i).sum())
                want = pool[np.floor((np.arange(k)+p/4)*len(pool)/k).astype(int)]
                np.testing.assert_array_equal(extra[seg[extra]==i],want)
    with pytest.raises(ValueError):
        c.sample(seg,anchor,[200]*8,0)


def test_clustered_summary():
    case = dict(rows=[dict(question_id=str(i),shift=s,arm=a,margin=int(a.startswith("equal")))
                      for i in range(3) for s in range(4) for a in c.NEW])
    report = c.compare([case]*24,c.PAIRS.values(),True)
    assert report["ci95"]==[100,100] and report["fixed"]==864 and report["videos_up"]==24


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
    monkeypatch.setattr(c.prev,"pool",lambda feats,idx,g: feats[idx])
    monkeypatch.setattr(c,"pool",lambda feats,idx,g: feats[idx])
    ids=t.tensor([[1]+[9]*n+[10,11]])
    monkeypatch.setattr(c.base,"_build_prompt_ids_from_video_meta",lambda **kw: ids)
    monkeypatch.setattr(c.base,"_compute_video_rope_position_ids",lambda *a,**kw:t.arange(n+3).repeat(3,1,1))
    def score(**kw):
        assert kw["position_ids"][0,0,-1]==n+35
        assert t.equal(kw["vis_embeds"].flatten()+1,kw["position_ids"][0,0,1:-2])
        return dict(zip("ABCD",[1.,2.,0.,0.])),0
    monkeypatch.setattr(c.base,"_run_lm_prefill_with_vis_embeds",score)
    monkeypatch.setitem(c.DIGESTS,"v","ok")
    with monkeypatch.context() as patch:
        patch.setattr(c,"signature",lambda case:"ok")
        case=c.evaluate("v",items,SimpleNamespace(config=SimpleNamespace(video_token_id=9)),
                    SimpleNamespace(tokenizer=None),{"get_rope_index":None},{})
    monkeypatch.setitem(c.REFERENCES,"v",(True,""))
    monkeypatch.setitem(c.DIGESTS,"v",c.signature(case))
    c.validate(json.loads(json.dumps(case)), "v",items)
    assert c.summarize([case],tmp_path)["replay8"]["equal_minus_derived"]["trials"]==36
    case["indices"]["derived_2"][1]=0
    with pytest.raises(ValueError):
        c.validate(case,"v",items)
