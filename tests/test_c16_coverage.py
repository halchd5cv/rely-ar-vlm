from types import SimpleNamespace
import json

import numpy as np
import pytest

from research.visual_memory import c16_coverage as c


@pytest.mark.parametrize("n", [12800,15360])
def test_coverage(n):
    seg = c.segments(n,256)
    kept = np.linspace(0,n-1,1900,dtype=int)
    for arm in ("global","segmented"):
        idx = c.extend(seg,kept,arm)
        m = c.coverage(idx,seg,kept)
        assert len(idx)==3500 and m["anchor_overlap"]==1900 and not m["duplicate_slots"]
        if arm == "segmented":
            assert m["extra_counts"]==[200]*8
        else:
            pool = np.setdiff1d(np.arange(n),kept)
            np.testing.assert_array_equal(np.setdiff1d(idx,kept),pool[np.linspace(0,len(pool)-1,1600,dtype=int)])


def test_paired():
    assert len(c.REFERENCES)==32 and sum(v[0] for v in c.REFERENCES.values())==8
    cases = [dict(rows=[dict(question_id="q",shift=0,arm=a,margin=int(a=="segmented"))
                       for a in c.MATCHED]) for _ in range(24)]
    result = c.paired(cases)
    assert result[0]["fixed"]==24 and result[0]["ci95"]==[100.,100.]
    assert result[2]["holm"]==1.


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
    monkeypatch.setattr(c,"pool",lambda feats,idx,g: feats[idx])
    ids=t.tensor([[1]+[9]*n+[10,11]])
    monkeypatch.setattr(c.base,"_build_prompt_ids_from_video_meta",lambda **kw: ids)
    monkeypatch.setattr(c.base,"_compute_video_rope_position_ids",lambda *a,**kw:t.arange(n+3).repeat(3,1,1))
    def score(**kw):
        assert kw["position_ids"][0,0,-1]==n+35
        assert t.equal(kw["vis_embeds"].flatten()+1,kw["position_ids"][0,0,1:-2])
        return dict(zip("ABCD",[1.,2.,0.,0.])),0
    monkeypatch.setattr(c.base,"_run_lm_prefill_with_vis_embeds",score)
    case=c.evaluate("v",items,SimpleNamespace(config=SimpleNamespace(video_token_id=9)),
                    SimpleNamespace(tokenizer=None),{"get_rope_index":None},{},1)
    monkeypatch.setitem(c.REFERENCES,"v",(True,c.fingerprint(case["rows"],True)))
    c.validate(json.loads(json.dumps(case)), "v",items)
    assert c.summarize([case],tmp_path)["replay8"]["arms"]["global"]["n"]==12
    case["indices"]["global"][1]=0
    with pytest.raises(ValueError):
        c.validate(case,"v",items)
