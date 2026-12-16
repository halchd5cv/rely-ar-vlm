import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from research.visual_memory import c31_benchmark as b, c31_data as data, c31_report as report
from research.visual_memory.c17_quota_offset import sample


def test_split_and_exclusion(tmp_path):
    allowed = data.reserve_ids(tmp_path)
    assert len(allowed)==204 and not set(allowed).intersection(b.REFERENCES)
    (tmp_path/"run44_unseen_256f.jsonl").write_text(json.dumps(dict(video_id=allowed[0])))
    assert data.reserve_ids(tmp_path)==allowed[1:]
    assert len(b.plan("dev24"))==19 and len(b.plan("reserve"))==7


def test_coverage_and_cap():
    n = 15360
    seg = np.repeat(np.arange(8),n//8)
    for cap,k in b.ANCHORS.items():
        anchor = np.linspace(0,n-1,k,dtype=int)
        idx = b.cover(n,anchor,cap)
        b.check_indices(idx,n,cap)
        assert np.isin(anchor,idx).all()
        extra = np.setdiff1d(idx,anchor)
        assert (np.bincount(seg[extra])==(cap-k)//8).all()
        if cap==3500:
            np.testing.assert_array_equal(idx,sample(seg,anchor,[200]*8,2))


class Array(np.ndarray):
    device = "cpu"

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def float(self):
        return self.astype(np.float32)

    def index_select(self,axis,indices):
        return self.take(indices,axis=axis)


@pytest.mark.parametrize("split",["dev24","reserve"])
def test_packed_and_resume(monkeypatch,tmp_path,split):
    n = 12800
    cuda = SimpleNamespace(synchronize=lambda:None,reset_peak_memory_stats=lambda:None,
                           max_memory_allocated=lambda:1000)
    monkeypatch.setitem(sys.modules,"torch",SimpleNamespace(cuda=cuda,ones_like=np.ones_like,
                        bool=bool,as_tensor=lambda x,device:np.asarray(x)))
    feats = np.arange(n).reshape(n,1).view(Array)
    grid = np.array([[256,10,20]]).view(Array)
    ids = np.array([[1]+[9]*n+[10,11]]).view(Array)
    monkeypatch.setattr(b,"encode_video",lambda *a,**kw:(feats,grid,None))
    monkeypatch.setattr(b.base,"_build_prompt_ids_from_video_meta",lambda **kw:ids)
    monkeypatch.setattr(b.base,"_compute_video_rope_position_ids",
                        lambda *a,**kw:np.tile(np.arange(n+3),(3,1,1)).view(Array))
    monkeypatch.setattr(b.base,"_build_timestamps_from_grid",lambda *a:None)
    monkeypatch.setattr(b.base,"_infer_post_merge_hw",lambda *a:(5,10))
    monkeypatch.setattr(b.base,"select_streaming_zero_probe",
                        lambda feats,**kw:np.linspace(0,n-1,kw["budget"],dtype=int))
    monkeypatch.setattr(b,"pool",lambda feats,idx,t:feats[idx])
    def score(**kw):
        pos = kw["position_ids"][0,0]
        assert pos[-1]==n+35
        np.testing.assert_array_equal(pos[1:-2]-1,kw["vis_embeds"].ravel())
        return dict(zip("ABCD",[2.,1.,0.,0.])),1.
    monkeypatch.setattr(b.base,"_run_lm_prefill_with_vis_embeds",score)
    items = [dict(question_id=str(i),question="q",answer="A",frame_paths=[],
                  options=["A. a","B. b","C. c","D. d"]) for i in range(3)]
    case = b.evaluate("vid",split,items,SimpleNamespace(config=SimpleNamespace(video_token_id=9)),
                      SimpleNamespace(tokenizer=None),{"get_rope_index":None},{},True)
    b.save(tmp_path/"case.json",case)
    case = json.loads((tmp_path/"case.json").read_bytes())
    b.validate(case,"vid",split,items)
    assert len(case["rows"])==12*len(b.plan(split))
    summary = report.summarize([case],tmp_path,"mock")
    assert summary[split]["means"]["full"]["accuracy"]==25
    assert summary[split]["paired"]["coverage_merge_3500 minus stream_merge_3500"]["accuracy"]==0
    case["rows"].pop()
    with pytest.raises(ValueError):
        b.validate(case,"vid",split,items)


def test_reserve_freeze_and_duplicates(tmp_path,monkeypatch):
    manifest = tmp_path/"input"
    manifest.write_bytes(b"dev")
    monkeypatch.setattr(data,"DEV32_MANIFEST_SHA256",data.digest(b"dev"))
    monkeypatch.setattr(data,"load_dev32",lambda p:{v:[{"frame_paths":["dev"]}] for v in b.REFERENCES})
    ids = data.reserve_ids(tmp_path)[:2]
    metadata = tmp_path/"meta.jsonl"
    monkeypatch.setenv("PARQUET_PATH",str(metadata))
    metadata.write_text("".join(json.dumps(dict(videoID=v,duration="long",question_id=str(i),
        options=["A","B","C","D"],question="q",answer="A"))+"\n" for v in ids for i in range(3)))
    monkeypatch.setattr(data,"candidates",lambda *args:{v:tmp_path/v for v in ids})
    def extract(cmd,**kw):
        folder = data.Path(cmd[-1])/"f512_s280"
        folder.mkdir(parents=True)
        for i in range(512):
            (folder/f"frame_{i:03d}.jpg").touch()
    monkeypatch.setattr(data.subprocess,"run",extract)
    monkeypatch.setattr(data,"fingerprint",lambda paths:np.arange(32)+(0 if paths==["dev"] else 90))
    groups,report = data.prepare(tmp_path,manifest,False)
    assert len(groups)==33 and report["reserve"]==ids[:1] and report["status"]=="partial"
    assert report["excluded"][ids[1]]=="duplicate-or-static"
