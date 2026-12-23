"""Frozen HERBench Lite HD-EPIC action sequence cohort."""
import hashlib
import json
import shutil
import tarfile
import tempfile
from contextlib import closing
from pathlib import Path

from research.visual_memory import c32_reserve as reserve, c41_data as frames, c42

REV = "30b42e97180f2c7c0fdc3f2aed412ae04f0366ca"
ROOT = f"DanBenAmi/HERBench/resolve/{REV}/"
QA = "herbench_annotations_lite.json"
QA_SHA = "dce4898dcfd87be7a02a8f5f3baf0add4a4a8ba3413d09a2a7634c94613597e6"
PARTS = (
    "507ee4a2746ecdfb700aee1d1dfe6eb5f641146e2d6fb4c7a4a841f8e01f2e9f",
    "62fd05df79866e4cf56f240550cee506b878c81fa22e04f7bafae88b82b8feb0",
    "ea5d8d6a33a7883080ec2851b7029a46716db6706208659b2af2373d63c5e6f7",
    "b6d80f479c2931d1311b76b09a83076611db71faed23d6521aab1d67070ef73d",
)
LETTERS = "ABCDE"


def retrieval(question, options):
    # The common stem carries no action identities. Remove labels and order.
    actions = {part.split(". ", 1)[1].strip() for opt in options for part in opt.split(" -> ")}
    return question + "\nActions to locate: " + "; ".join(sorted(actions))


def cohort(raw):
    if hashlib.sha256(raw).hexdigest() != QA_SHA:
        raise ValueError("HERBench annotation drift")
    groups = {}
    ids = set()
    for row in json.loads(raw):
        if row["task_type"] != "Action Sequence Integrity Identification":
            continue
        meta = row["metadata"]
        vid, qid = row["video_id"], row["question_id"]
        sequences = [[tuple(map(int, t.split(":"))) for t in seq] for seq in meta["options_timestamps"]]
        correct = [i for i, seq in enumerate(sequences) if seq == sorted(seq)]
        options = [s[3:] for s in row["choices"]]
        if (meta["source_dataset"] != "HD_EPIC" or vid in c42.SPLIT or qid in ids
                or correct != [row["answer_index"]] or LETTERS[correct[0]] != row["answer"]
                or len(options) != 5 or options[correct[0]] != row["answer_text"]):
            raise ValueError("Invalid action sequence "+qid)
        ids.add(qid)
        groups.setdefault(vid, []).append(dict(question_id=qid, question=row["question"],
            options=options, answer=row["answer"], retrieval=retrieval(row["question"], options),
            path=row["video_path"].removeprefix("videos/")))
    if len(groups) != 31 or len(ids) != 154 or len({v.split("-")[0] for v in groups}) != 9:
        raise ValueError("Unexpected cohort")
    return groups


class Parts:
    """Read verified split tar sequentially, including members spanning parts."""
    def __init__(self, cache):
        self.cache = cache
        self.parts = iter(enumerate(PARTS))
        self.file = None

    def close(self):
        if self.file:
            self.file.close()
            self.file = None

    def read(self, n):
        while True:
            if self.file is None:
                i, sha = next(self.parts, (None, None))
                if i is None:
                    return b""
                name = f"videos.tar.part.{i:02d}"
                print("Checking / downloading", name, flush=True)
                size = 10*1024**3 if i < 3 else 4649482240
                self.file = reserve.fetch(ROOT+"videos/"+name, self.cache/name, size, sha).open("rb")
            block = self.file.read(n)
            if block:
                return block
            self.close()


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    raw = reserve.fetch(ROOT+"data/"+QA, cache/QA, 2719239, QA_SHA).read_bytes()
    groups = cohort(raw)
    pending, hashes = {}, {}
    for vid, items in groups.items():
        stamp = cache/vid/"frames.sha256"
        if stamp.exists():
            hashes[vid] = reserve.data31.frame_digest(frames.paths(cache, vid))
            if hashes[vid] != json.loads(stamp.read_bytes()):
                raise ValueError("Damaged frames "+vid)
        else:
            pending[items[0]["path"]] = vid
    for vid, path in source_videos(cache, pending):
        folder = cache/vid
        frames.decode(path, folder, 1, 1)
        hashes[vid] = reserve.data31.frame_digest(frames.paths(cache, vid))
        c42.b.save(folder/"frames.sha256", hashes[vid])
    if pending or len(set(hashes.values())) != len(groups) or set(hashes.values()) & {v["frames"] for v in c42.SPLIT.values()}:
        raise ValueError("Missing or overlapping videos")
    print("C58 READY", len(groups), "videos, 154 questions", flush=True)
    return groups, hashes


def source_videos(cache, pending):
    """Yield one temporary MP4 at a time from the verified source parts."""
    if pending:
        with closing(Parts(cache)) as stream, tarfile.open(fileobj=stream, mode="r|", bufsize=2**20) as tar:
            for member in tar:
                name = member.name.removeprefix("./").removeprefix("videos/")
                if name not in pending or not member.isfile():
                    continue
                vid = pending.pop(name)
                folder = cache/vid
                folder.mkdir(exist_ok=True)
                print("Sampling", vid, "remaining", len(pending), flush=True)
                with tempfile.NamedTemporaryFile(dir=cache, suffix=".mp4") as video:
                    shutil.copyfileobj(tar.extractfile(member), video, 2**20)
                    video.flush()
                    yield vid, Path(video.name)
                if not pending:
                    break
