"""C32: recover and freeze 32 reserve videos before any benchmark inference."""
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from research.visual_memory import c31_data as data31

REVISION = "8b4730173bff80c9dedac8c1782a8707d785d59d"
META = "videomme/test-00000-of-00001.parquet"
META_SHA = "7fffab8ed38ecc2f9f0eca4c44d8a11636f0ee96116ede83580c8b9ae0faf986"


def matches(path, size, sha):
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest() == sha


def fetch(resource, target, size, sha):
    """Resume only at an acknowledged byte offset. Publish after full SHA verification."""
    if matches(target,size,sha):
        return target
    partial = target.with_suffix(target.suffix+".part")
    hosts = list(dict.fromkeys([os.getenv("HF_ENDPOINT") or "https://hf-mirror.com",
                                "https://huggingface.co","https://hf-mirror.com"]))
    for host in hosts*2:
        if matches(partial,size,sha):
            partial.replace(target)
            return target
        offset = partial.stat().st_size if partial.exists() else 0
        if offset >= size:
            offset = 0
        headers = {"Range":f"bytes={offset}-"} if offset else {}
        try:
            url = host.rstrip("/")+"/datasets/"+resource
            with requests.get(url,headers=headers,stream=True,timeout=(12,90)) as response:
                response.raise_for_status()
                if response.status_code==206:
                    if not response.headers.get("Content-Range","").startswith(f"bytes {offset}-"):
                        continue
                elif response.status_code==200:
                    offset = 0
                else:
                    continue
                with partial.open("ab" if offset else "wb") as f:
                    for chunk in response.iter_content(1024*1024):
                        if f.tell()+len(chunk)>size:
                            break
                        f.write(chunk)
            if matches(partial,size,sha):
                partial.replace(target)
                return target
        except requests.RequestException as exc:
            print(target.name,type(exc).__name__,flush=True)
    raise RuntimeError(f"Could not verify {target.name}. Check HF_ENDPOINT and rerun to resume.")


def prepare(data,manifest,out):
    cache = data/"c32_sources"
    cache.mkdir(parents=True,exist_ok=True)
    with Path(__file__).with_name("c32_sources.csv").open() as f:
        sources = {r["video_id"]:(int(r["bytes"]),r["sha256"]) for r in csv.DictReader(f)}
    allowed = data31.reserve_ids(data)
    if len(allowed)<32 or not set(allowed).issubset(sources):
        raise ValueError("Insufficient eligible reserve IDs or invalid source list")
    config = out/"run.json"
    frozen = json.loads(config.read_bytes())["targets"] if config.exists() else None
    if frozen is not None:
        if len(set(frozen))!=32 or not set(frozen).issubset(allowed):
            raise ValueError("Frozen reserve no longer eligible")
        allowed = frozen
    if data31.digest(manifest.read_bytes())!=data31.DEV32_MANIFEST_SHA256:
        raise ValueError("Expected C31 dev manifest for duplicate checks")
    data31.load_dev32(manifest)
    candidates = data31.candidates(data,allowed)
    print(f"C32 eligible={len(allowed)} local matches={len(candidates)}",flush=True)
    paths = [data/"Video-MME"/META,data/META,Path("/root/video-storage/Video-MME")/META]
    if os.getenv("PARQUET_PATH"):
        paths.insert(0,Path(os.environ["PARQUET_PATH"]))
    meta = next((p for p in paths if matches(p,405167,META_SHA)),None)
    if meta is None:
        meta = fetch("lmms-lab/Video-MME/resolve/main/"+META,cache/"metadata.parquet",405167,META_SHA)
    os.environ["PARQUET_PATH"] = str(meta)
    os.environ["VIDEO_DIR"] = str(cache)

    def recover(v):
        size,sha = sources[v]
        if v in candidates and matches(candidates[v],size,sha):
            return candidates[v]
        return fetch(f"yanlaiy/VideoMME/resolve/{REVISION}/{v}.mp4",cache/(v+".mp4"),size,sha)

    files = {}
    rejected = {}
    remaining = list(allowed)
    with ThreadPoolExecutor(max_workers=4) as executor:
        while remaining:
            batch = remaining[:32-len(files)]
            remaining = remaining[len(batch):]
            print("Checking",len(batch),"sources, GiB",round(sum(sources[v][0] for v in batch)/2**30,2),flush=True)
            for v,path in zip(batch,executor.map(recover,batch)):
                files[v] = path
                print("Verified",v,flush=True)
            groups,report = data31.prepare(data,manifest,False,reserve_files=files)
            if report["status"]=="complete":
                ids = report["reserve"]
                if frozen is not None and ids!=frozen:
                    raise ValueError("Refusing a changed reserve on resume")
                return {v:groups[v] for v in ids},dict(status="complete",reserve=ids,
                    metadata_sha256=META_SHA,source_revision=REVISION,
                    video_sha256={v:sources[v][1] for v in ids})
            if not report["excluded"]:
                raise RuntimeError("C32 data preparation failed: "+report["status"])
            rejected.update(report["excluded"])
            for v in report["excluded"]:
                files.pop(v,None)
            (out/"excluded.json").write_text(json.dumps(rejected,indent=2))
            if not files:
                raise RuntimeError("All decodes failed. Check video decoder and excluded.json.")
    raise RuntimeError("Fewer than 32 eligible videos passed validation")
