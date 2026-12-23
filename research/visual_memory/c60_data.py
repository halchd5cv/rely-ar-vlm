"""C60 oracle inputs. Never select an option or use answer_index to build evidence."""
import json
import random

import numpy as np

from research.visual_memory import c58_data as data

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


def prepare_cache(cache):
    """Read local annotations and verified frames only. Missing inputs stop here."""
    raw = (cache/data.QA).read_bytes()
    groups = data.cohort(raw)
    hashes = {}
    for vid in groups:
        stamp = cache/vid/"frames.sha256"
        digest = data.reserve.data31.frame_digest(data.frames.paths(cache, vid))
        if digest != json.loads(stamp.read_bytes()):
            raise ValueError("Cached frame drift "+vid)
        hashes[vid] = digest
    return groups, hashes


def prepare(cache, groups, ann):
    # The original PTS are unavailable. Use annotation duration and C58's
    # uniform midpoint sampling convention, explicitly recording the estimate.
    raw = json.loads((cache/data.QA).read_bytes())
    durations = {r["video_id"]:r["metadata"]["duration"]*1000 for r in raw
                 if r["task_type"] == "Action Sequence Integrity Identification"}
    indices = {}
    for vid, items in groups.items():
        targets = sorted(set(t for item in items for t in ann[item["question_id"]]["targets"]))
        times = [(2*j+1)*durations[vid]/1024 for j in range(512)]
        cached = nearest(times, targets)
        indices[vid] = dict(times=targets, cached=cached, cached_ms=[times[i] for i in cached],
                           digest=data.reserve.data31.frame_digest(data.frames.paths(cache,vid)))
    return indices


def sampling(index, targets):
    lookup = {t:i for i,t in enumerate(index["times"])}
    result = {k:[index[k][lookup[t]] for t in targets] for k in ("cached","cached_ms")}
    result["uniform"] = [(2*j+1)*512//(2*len(targets)) for j in range(len(targets))]
    return result
