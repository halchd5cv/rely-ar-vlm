"""Pinned MLVU subset. Decode sequentially at bounded memory and cache by source hash."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import numpy as np
from PIL import ImageOps
from research.visual_memory import c37_distill as prior, c38_design as design

data = prior.data
reserve = prior.reserve


def frames(path, directory, source_hash):
    import av
    directory.mkdir(parents=True,exist_ok=True)
    paths = [str(directory/f"frame_{i:03d}.jpg") for i in range(512)]
    stamp = directory/"frames.json"
    if stamp.exists() and all(Path(p).is_file() for p in paths):
        known = json.loads(stamp.read_bytes())
        if known["source"]==source_hash and data.frame_digest(paths)==known["frames"]:
            return paths
    # A metadata frame count can be wrong. On mismatch replay with the decoded length.
    with av.open(str(path)) as video:
        total = video.streams.video[0].frames
    for attempt in range(2):
        j = decoded = 0
        with av.open(str(path)) as video:
            for i,frame in enumerate(video.decode(video=0)):
                decoded += 1
                if total>=512 and j<512 and i==j*(total-1)//511:
                    image = ImageOps.pad(frame.to_image().convert("RGB"),(280,168),color=(0,0,0))
                    image.save(paths[j],quality=90)
                    j += 1
        if decoded==total and j==512:
            prior.b.save(stamp,dict(source=source_hash,decoded=decoded,frames=data.frame_digest(paths)))
            return paths
        total = decoded
    raise ValueError(f"Cannot decode 512 aligned frames from {path}")


def questions(video,spec,rows,files):
    items = []
    for i in spec["rows"]:
        row = rows[i]
        options = row["candidates"]
        if (row["video"]!=Path(spec["path"]).name or len(options)!=4 or len(set(options))!=4
                or row["answer"] not in options or not 300<=row["duration"]<=1200):
            raise ValueError(f"Bad MLVU row {video}/{i}")
        items.append(dict(video_id=video,question_id=f"{video}_{i}",question=row["question"],
                          options=[f"{a}. {opt}" for a,opt in zip("ABCD",options)],
                          answer="ABCD"[options.index(row["answer"])],frame_paths=files))
    return items


def prepare(root,targets):
    src = {v:t for v,t in targets.items() if v in design.previous.TEST}
    groups = prior.prepare(root,src)
    cache = root/"c38_mlvu"
    cache.mkdir(exist_ok=True)
    manifest = design.MLVU

    def fetch(spec):
        path = spec["path"]
        target = cache/Path(path).name if path.endswith(".json") else cache/(spec["sha"]+".mp4")
        return reserve.fetch(f"sy1998/MLVU/resolve/{manifest['revision']}/{path}",
                             target,spec["size"],spec["sha"])

    tasks = sorted({s["task"] for v,s in targets.items() if v not in src})
    tables = {task:json.loads(fetch(manifest["jsons"][task]).read_bytes()) for task in tasks}
    external = [v for v in targets if v not in src]
    print("MLVU videos",len(external),"source GiB",round(sum(targets[v]["size"] for v in external)/2**30,2))
    with ThreadPoolExecutor(3) as pool:
        pending = {v:pool.submit(fetch,targets[v]) for v in external}
        for i,v in enumerate(external,1):
            spec = targets[v]
            print("MLVU",i,v,flush=True)
            files = frames(pending[v].result(),cache/spec["sha"],spec["sha"])
            groups[v] = questions(v,spec,tables[spec["task"]],files)
    hashes,thumbs = {},{}
    for v,items in groups.items():
        paths = items[0]["frame_paths"]
        hashes[v] = data.frame_digest(paths)
        image = data.fingerprint(paths)
        for other,ref in thumbs.items():
            if np.abs(image-ref).mean()<3:
                raise ValueError(f"Potential duplicated videos {other} and {v}")
        thumbs[v] = image
    return groups,hashes
