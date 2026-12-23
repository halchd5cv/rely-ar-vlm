"""C60 oracle inputs. Never select an option or use answer_index to build evidence."""
import json
import random

import numpy as np
from PIL import ImageOps

from research.visual_memory import c58_data as data
from research.visual_memory.c42 import checkpoint

OFFSETS = (-600, -200, 200, 600)  # milliseconds around each annotated event


def millis(value):
    minute, second, ms = map(int, value.split(":"))
    return (60*minute+second)*1000+ms


def evidence(row):
    # All options contribute equally. Repeated references to the same event
    # collapse; distinct actions at one timestamp remain a simultaneous group.
    events = {}
    meta = row["metadata"]
    for choice, times in zip(row["choices"], meta["options_timestamps"], strict=True):
        for part, t in zip(choice[3:].split(" -> "), times, strict=True):
            events.setdefault(millis(t), set()).add(part.split(". ", 1)[1])
    if set(events) != set(map(millis, meta["required_timestamps"])):
        raise ValueError("Evidence timestamp mismatch")
    ordered = [" / ".join(sorted(events[t])) for t in sorted(events)]
    shuffled = ordered.copy()
    random.Random("C60/"+row["question_id"]).shuffle(shuffled)
    # Keep the same wording for both text arms, altering only the sequence.
    targets = sorted(max(0, t+dt) for t in events for dt in OFFSETS)
    return dict(ordered=ordered, shuffled=shuffled, targets=targets)


def annotations(raw):
    return {r["question_id"]:evidence(r) for r in json.loads(raw)
            if r["task_type"] == "Action Sequence Integrity Identification"}


def nearest(times, targets):
    times = np.asarray(times)
    j = np.searchsorted(times, targets).clip(1, len(times)-1)
    use_left = np.abs(times[j-1]-targets) <= np.abs(times[j]-targets)
    return (j-use_left.astype(int)).tolist()


def extract(path, folder, targets):
    """Decode once. Resolve nearest native frames and the actual C58 midpoint PTS."""
    import av
    wanted = sorted(set(targets))
    times, selected = [], set()
    previous = None
    pos = 0
    with av.open(str(path)) as video:
        for i, frame in enumerate(video.decode(video=0)):
            if frame.time is None:
                raise ValueError("Missing video timestamps")
            if not i:
                start = frame.time
            now = round((frame.time-start)*1000)
            if times and now < times[-1]:
                raise ValueError("Non-monotonic timestamps")
            while pos < len(wanted) and wanted[pos] <= now:
                idx = i-1 if times and wanted[pos]-times[-1] <= now-wanted[pos] else i
                if idx not in selected:
                    save_frame(previous if idx<i else frame, folder, idx)
                    selected.add(idx)
                pos += 1
            times.append(now)
            previous = frame
        if len(times)<512 or wanted[-1]>times[-1]+2000:
            raise ValueError("Video timebase mismatch")
        if pos<len(wanted):
            save_frame(previous, folder, len(times)-1)
    native = nearest(times, wanted)
    # C41 decode, used by C58, takes integer midpoint frame indices.
    cache_times = [times[(2*j+1)*len(times)//1024] for j in range(512)]
    cached = nearest(cache_times, wanted)
    files = [folder/f"{i}.jpg" for i in sorted(set(native))]
    return dict(times=wanted, native=native, cached=cached,
                native_ms=[times[i] for i in native], cached_ms=[cache_times[i] for i in cached],
                digest=data.reserve.data31.frame_digest(files))


def save_frame(frame, folder, idx):
    image = ImageOps.pad(frame.to_image().convert("RGB"), (280,168), color=(0,0,0))
    image.save(folder/f"{idx}.jpg", quality=90)


def prepare(cache, groups, ann):
    root = cache/"c60_oracle_v1"
    root.mkdir(exist_ok=True)
    pending = {items[0]["path"]:vid for vid,items in groups.items() if not (root/vid/"index.sha256").exists()}
    for vid, path in data.source_videos(cache, pending):
        folder = root/vid
        folder.mkdir(exist_ok=True)
        targets = [t for item in groups[vid] for t in ann[item["question_id"]]["targets"]]
        checkpoint(folder, "index", lambda:extract(path,folder,targets))
    if pending:
        raise ValueError("Missing source videos")
    indices = {}
    for vid in groups:
        folder = root/vid
        index = checkpoint(folder, "index")
        files = [folder/f"{i}.jpg" for i in sorted(set(index["native"]))]
        if data.reserve.data31.frame_digest(files) != index["digest"]:
            raise ValueError("Oracle frame drift "+vid)
        indices[vid] = index
    return root, indices


def sampling(index, targets):
    lookup = {t:i for i,t in enumerate(index["times"])}
    n = len(targets)
    result = {k:[index[k][lookup[t]] for t in targets] for k in ("native","cached","native_ms","cached_ms")}
    result["uniform"] = [(2*j+1)*512//(2*n) for j in range(n)]
    return result
