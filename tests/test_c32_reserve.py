import hashlib
import json
from pathlib import Path

import pytest

from research.visual_memory import c32_reserve as c


def test_resume_and_corrupt_download(tmp_path,monkeypatch):
    dst = tmp_path/"sample.mp4"
    part = tmp_path/"sample.mp4.part"
    part.write_bytes(b"abc")
    seen = []
    class Response:
        status_code = 206
        headers = {"Content-Range":"bytes 3-5/6"}

        def __enter__(self):
            return self

        def __exit__(self,*args):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self,chunk):
            yield b"def"

    def get(url,headers,**kw):
        seen.append(headers)
        return Response()
    monkeypatch.setattr(c.requests,"get",get)
    sha = hashlib.sha256(b"abcdef").hexdigest()
    assert c.fetch("demo",dst,6,sha).read_bytes()==b"abcdef"
    assert seen==[{"Range":"bytes=3-"}]
    assert c.fetch("demo",dst,6,sha)==dst and len(seen)==1
    with pytest.raises(RuntimeError):
        c.fetch("demo",dst,6,"0"*64)
    assert dst.read_bytes()==b"abcdef"


def test_frozen_reserve_and_replacement(tmp_path,monkeypatch):
    ids = c.data31.reserve_ids(tmp_path)
    monkeypatch.setattr(c.data31,"DEV32_MANIFEST_SHA256",hashlib.sha256(b"dev").hexdigest())
    manifest = tmp_path/"manifest"
    manifest.write_bytes(b"dev")
    monkeypatch.setattr(c.data31,"load_dev32",lambda p:None)
    monkeypatch.setattr(c.data31,"candidates",lambda *args:{})
    monkeypatch.setattr(c,"fetch",lambda url,path,*a:path)
    monkeypatch.setenv("VIDEO_DIR","")
    monkeypatch.setenv("PARQUET_PATH","")
    def prepare(data,manifest,smoke,reserve_files):
        valid = [v for v in reserve_files if v!=ids[0]]
        status = "complete" if len(valid)==32 else "partial"
        return dict.fromkeys(valid),dict(status=status,reserve=valid,excluded={ids[0]:"duplicate"})
    monkeypatch.setattr(c.data31,"prepare",prepare)
    groups,report = c.prepare(tmp_path,manifest,tmp_path)
    assert list(groups)==ids[1:33] and len(report["video_sha256"])==32
    config = tmp_path/"run.json"
    config.write_text(json.dumps(dict(targets=list(groups))))
    assert c.prepare(tmp_path,manifest,tmp_path)==(groups,report)
    (tmp_path/"run44_unseen_256f.jsonl").write_text(json.dumps(dict(video_id=ids[1])))
    with pytest.raises(ValueError,match="eligible"):
        c.prepare(tmp_path,manifest,tmp_path)
