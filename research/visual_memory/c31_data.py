"""Freeze C31 inputs before scoring. No Run 39 predictions are loaded."""
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from research.visual_memory import prepare_videomme as prep
from research.visual_memory.c20_localization import DEV32_MANIFEST_SHA256, REFERENCES, load_dev32

REGISTRY = Path(__file__).resolve().parents[2]/"docs/research/cycle2-stage1/long_registry.csv"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reserve_ids(data):
    if digest(REGISTRY.read_bytes().replace(b"\r\n",b"\n")) != "5bb390aed00c0d592e4266f037d1adf58d107adabaf04304cad91230fe539a60":
        raise ValueError("Registry changed")
    with REGISTRY.open() as f:
        allowed = {r["video_id"] for r in csv.DictReader(f) if r["status"]=="reserve"}
    assert len(allowed)==204 and not allowed.intersection(REFERENCES)
    # Remove other previously prepared evaluation sets, including Run 44.
    for path in sorted(data.glob("*.jsonl")):
        if "videomme" in path.name.lower() or "unseen" in path.name.lower():
            with path.open(encoding="utf-8-sig") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        if item.get("frame_paths") or "unseen" in path.name.lower():
                            allowed.discard(prep._extract_video_id(item))
    return sorted(allowed,key=lambda v:digest(("C31/"+v).encode()))


def fingerprint(paths):
    # Detect same content at different resolutions/encodings via aligned thumbnails.
    samples = []
    for name in paths[8::16]:
        with Image.open(name) as image:
            samples.append(np.array(image.convert("L").resize((16,16)),dtype=np.float32))
    return np.stack(samples)


def candidates(data,allowed):
    roots = [data/"Video-MME/videos",data/"videomme/data",Path("/root/video-storage/Video-MME/videos")]
    if os.getenv("VIDEO_DIR"):
        roots.insert(0,Path(os.environ["VIDEO_DIR"]))
    files = {}
    for root in roots+[data]:
        if root.is_dir() and (root!=data or len(files)<32):
            for p in sorted(p for p in root.rglob("*") if p.suffix.lower() in {".mp4",".webm",".mkv",".avi",".mov"}):
                if p.stem in allowed and p.is_file():
                    files.setdefault(p.stem,p)
    return files


def frame_digest(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(hashlib.sha256(Path(p).read_bytes()).digest())
    return h.hexdigest()


def prepare(data,manifest,smoke,*,reserve_files=None):
    if digest(manifest.read_bytes())!=DEV32_MANIFEST_SHA256:
        raise ValueError("C31 requires the original dev32 manifest")
    dev = load_dev32(manifest)
    if set(dev)!=set(REFERENCES):
        raise ValueError("Unexpected dev IDs")
    if smoke:
        v = next(v for v in sorted(dev) if not REFERENCES[v][0])
        return {v:dev[v]},dict(status="smoke",reserve=[])
    allowed = reserve_ids(data)
    files = candidates(data,allowed) if reserve_files is None else reserve_files
    report = dict(eligible=len(allowed),available=len(files),reserve=[],excluded={},status="no-reserve-videos")
    if not files:
        return dev,report
    sources = [data/"Video-MME/videomme/test-00000-of-00001.parquet",
               data/"videomme/test-00000-of-00001.parquet",Path("/root/video-storage/Video-MME/videomme/test-00000-of-00001.parquet")]
    if os.getenv("PARQUET_PATH"):
        sources.insert(0,Path(os.environ["PARQUET_PATH"]))
    path = next((p for p in sources if p.is_file()),None)
    if path is None:
        path = next((p for p in sorted(data.rglob("test-00000-of-00001.parquet")) if "videomme" in str(p).lower().replace("-","")),None)
    if path is None:
        report["status"]="no-reserve-metadata"
        return dev,report
    report["metadata_sha256"]=digest(path.read_bytes())
    metadata = defaultdict(list)
    try:
        for row in prep._load_metadata_rows(path,""):
            vid = prep._extract_video_id(row)
            if vid in files and str(row.get("duration")).lower()=="long":
                metadata[vid].append(row)
    except (ImportError,ValueError,OSError) as e:
        report["status"]="metadata-error:"+type(e).__name__
        print("Reserve metadata unavailable:",e,flush=True)
        return dev,report
    known = [fingerprint(items[0]["frame_paths"]) for items in dev.values()]
    cache = data/("c31_frames" if reserve_files is None else "c32_frames")
    for v in allowed:
        if len(report["reserve"])==32:
            break
        if v not in files:
            continue
        if len(metadata[v])!=3:
            report["excluded"][v]="metadata"
            continue
        print("Preparing reserve",v,flush=True)
        try:
            # Isolate native decoder crashes. Use a dedicated 512-frame cache.
            folder = cache/v
            subprocess.run([sys.executable,"-c",
                "import sys; from pathlib import Path; from research.visual_memory.prepare_videomme import extract_uniform_frames; extract_uniform_frames(Path(sys.argv[1]),Path(sys.argv[2]),512,280)",
                str(files[v]),str(folder)],check=True,timeout=1200)
            frames = [str(folder/"f512_s280"/f"frame_{i:03d}.jpg") for i in range(512)]
            items = prep.validate_manifest_items([prep.normalize_videomme_row(r,frames) for r in metadata[v]],require_frames=True)
            thumb = fingerprint(frames)
            if len(np.unique(thumb,axis=0))<16 or any(np.abs(thumb-x).mean()<3 for x in known):
                report["excluded"][v]="duplicate-or-static"
                continue
        except (ValueError,OSError,subprocess.SubprocessError) as e:
            report["excluded"][v]=type(e).__name__
            continue
        known.append(thumb)
        report["reserve"].append(v)
        dev[v]=items
    n = len(report["reserve"])
    report["status"]="complete" if n==32 else ("partial" if n else "no-valid-reserve")
    return dev,report
