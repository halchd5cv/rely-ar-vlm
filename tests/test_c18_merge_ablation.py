import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c18_merge_ablation as c


def test_flip_measure():
    case = {"rows":[dict(question_id="q", shift=0, arm=a,
                         pred="A" if a.endswith("1") else "B", margin=int(a.endswith("1")))
                    for a in c.MERGED]}
    rate, sd = c.sensitivity(case, "")
    assert rate == pytest.approx(2/3)
    assert sd == pytest.approx(np.std([1,0,0]))


def test_pair_direction():
    case = {"rows":[dict(question_id=str(q), shift=s, arm=a, margin=int(a in c.MERGED))
                    for a in c.ARMS for q in range(3) for s in range(4)]}
    result = c.compare([case]*24,c.PAIRS,True)
    assert result["strict_gap_pp"] == 100 and result["fixed"] == 1728
    assert result["broken"] == 0 and result["videos_up"] == 24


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
    monkeypatch.setattr(c,"pool",lambda feats,idx,g: feats[idx]+n)
    ids=t.tensor([[1]+[9]*n+[10,11]])
    monkeypatch.setattr(c.base,"_build_prompt_ids_from_video_meta",lambda **kw: ids)
    monkeypatch.setattr(c.base,"_compute_video_rope_position_ids",lambda *a,**kw:t.arange(n+3).repeat(3,1,1))
    def score(**kw):
        assert kw["position_ids"][0,0,-1]==n+35
        assert t.equal(kw["vis_embeds"].flatten()%n+1,kw["position_ids"][0,0,1:-2])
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
    assert c.summarize([case],tmp_path)["replay8"]["merged_minus_raw"]["trials"]==72
    assert all(r["logits"][1]==(2 if r["arm"] in c.MERGED else 0) for r in case["rows"])
    last=case["rows"][-1]
    h=last["position_hash"]
    last["position_hash"]="changed"
    with pytest.raises(ValueError,match="positions"):
        c.validate(case,"v",items)
    last["position_hash"]=h
    case["indices"]["derived_2"][1]=0
    with pytest.raises(ValueError):
        c.validate(case,"v",items)
