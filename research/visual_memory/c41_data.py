"""Stream the LoVR archive in release order. No source videos are written to disk."""
import io
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import time

from PIL import ImageOps
import requests

from research.visual_memory.c39_pilot import b, source

QA = "Fishiing/LongVidSearch/resolve/96cdf541ad916fe3e401ad7d1e387f660dd3336f/full-QA(3000).json"
SHA = "370711f1299202cd40d559440859476bf3a2d2ca74540dad5226786558ee123b"
LOVR = "debugger123/LoVR-benchmark/resolve/5a46a68fd666b3390af92902d9199e70bc51ebe2/video_data/part_aa"
SIZE = 32212254720
COUNTS = json.loads(Path(__file__).with_name("c41_counts.json").read_bytes())
TARGET = 128


def candidates(raw):
    if b.digest(raw) != SHA:
        raise ValueError("Wrong QA revision")
    groups = {}
    for i,row in enumerate(json.loads(raw)):
        if row["hop_level"] != "2-Hop":
            continue
        vid = row["vid"]
        n = COUNTS[vid]
        a,z = sorted(row["evidence_slices"])
        if not 1 <= a < z <= n:
            raise ValueError("Invalid scene ID")
        # Each complete scene gets floor(256/n) or ceil(256/n) temporal grids.
        # Boundaries are determined without access to any question.
        windows = [[(t-1)*256//n,t*256//n-1] for t in (a,z)]
        if windows[1][0]-windows[0][0] < 12:
            continue
        groups.setdefault(vid,[]).append(dict(id=f"lvs{i:04}",question=row["question"],
            reference=row["answer"],category=row["category"],windows=windows,scenes=[a,z]))
    return groups


class Stream:
    """Continue only at verified HTTP byte boundaries, even after a dropped connection."""
    def __init__(self):
        self.offset = 0
        self.response = None
        self.hosts = list(dict.fromkeys([os.getenv("HF_ENDPOINT") or "https://hf-mirror.com",
                                         "https://huggingface.co","https://hf-mirror.com"]))

    def close(self):
        if self.response is not None:
            self.response.close()
            self.response = None

    def read(self,n):
        if self.offset == SIZE:
            return b""
        for retry in range(6):
            try:
                if self.response is None:
                    start = self.offset
                    end = min(SIZE,start+128*1024**2)-1
                    url = self.hosts[retry%len(self.hosts)].rstrip("/")+"/datasets/"+LOVR
                    self.response = requests.get(url,stream=True,timeout=(15,100),
                        headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"})
                    if (self.response.status_code != 206 or
                            self.response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}"):
                        raise IOError("Invalid LoVR range")
                    self.stop = end+1
                data = self.response.raw.read(min(n,self.stop-self.offset))
                if not data:
                    raise IOError("Short LoVR read")
                self.offset += len(data)
                if self.offset == self.stop:
                    self.close()
                return data
            except Exception as exc:
                self.close()
                print("LoVR retry",self.offset,type(exc).__name__,flush=True)
                time.sleep(2)
        raise IOError(f"Cannot read LoVR at {self.offset}")


def decode(data, directory, scene, count):
    import av
    start,stop = (scene-1)*256//count,scene*256//count
    total = 0
    for attempt in range(2):
        with av.open(io.BytesIO(data)) as video:
            if not attempt:
                total = video.streams.video[0].frames
            length = 2*(stop-start)
            j = decoded = 0
            for i,frame in enumerate(video.decode(video=0)):
                decoded += 1
                while j < length and i == (2*j+1)*total//(2*length):
                    image = ImageOps.pad(frame.to_image().convert("RGB"),(280,168),color=(0,0,0))
                    image.save(directory/f"frame_{2*start+j:03d}.jpg",quality=90)
                    j += 1
            if total == decoded and decoded and j == length:
                return
            total = decoded
    raise ValueError(f"Bad scene {directory.name}/{scene}")


def paths(cache,vid):
    return [str(cache/vid/f"frame_{j:03d}.jpg") for j in range(512)]


def prepare(cache):
    cache.mkdir(parents=True,exist_ok=True)
    raw = source.reserve.fetch(QA,cache/"qa.json",5162640,SHA).read_bytes()
    groups = candidates(raw)
    manifest = cache/"cohort.json"
    if manifest.exists():
        cohort = json.loads(manifest.read_bytes())
        for entry in cohort:
            vid = entry["video"]
            if source.data.frame_digest(paths(cache,vid)) != entry["frames"]:
                raise ValueError("Cached frames changed "+vid)
        return cohort
    stream = Stream()
    cohort, seen, total = [], {}, 0
    try:
        with tarfile.open(fileobj=stream,mode="r|gz",bufsize=1024**2) as archive:
            for member in archive:
                if not member.isfile():
                    continue
                m = re.fullmatch(r"long_video_clip/([A-Za-z0-9_-]+)/\1-Scene-(\d{3})\.mp4",member.name)
                if not m or m[1] not in groups:
                    continue
                vid,scene = m[1],int(m[2])
                directory = cache/vid
                if vid not in seen:
                    if shutil.disk_usage(cache).free < 1024**3:
                        raise OSError("Less than 1 GiB free")
                    directory.mkdir(exist_ok=True)
                    seen[vid] = set()
                count = COUNTS[vid]
                if not 1 <= scene <= count or scene in seen[vid]:
                    raise ValueError("Invalid archive scene")
                if not (directory/"frames.sha256").exists():
                    decode(archive.extractfile(member).read(),directory,scene,count)
                seen[vid].add(scene)
                if len(seen[vid]) != count:
                    continue
                digest = source.data.frame_digest(paths(cache,vid))
                stamp = directory/"frames.sha256"
                if stamp.exists() and json.loads(stamp.read_bytes()) != digest:
                    raise ValueError("Invalid cache "+vid)
                b.save(stamp,digest)
                rows = groups[vid][:TARGET-total]
                cohort.append(dict(video=vid,frames=digest,items=rows))
                total += len(rows)
                print("LoVR",vid,total,"/",TARGET,"network MiB",stream.offset//2**20,flush=True)
                if total == TARGET:
                    b.save(manifest,cohort)
                    return cohort
    finally:
        stream.close()
    raise ValueError("Archive ended before target")
