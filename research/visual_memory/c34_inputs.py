"""C34 frozen inputs and pre-encoder interventions."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from research.visual_memory import c31_data as data, c32_reserve as reserve, c33_binding as c

TARGETS = json.loads(Path(__file__).with_name("c34_targets.json").read_bytes())
FACTS = {
    c.DIVE: "Chinese pair, round scores in order: 55.20, 55.80, 84.60, 86.40, 91.20.",
    c.RUGBY: "Before Fiji's first try Fiji had 0 points. At half time Fiji had 7 points and New Zealand led."
}


def prepare(root, smoke):
    manifest = Path(os.getenv("MANIFEST_512F", root / "videomme_unseen_long32_512f.jsonl"))
    if data.digest(manifest.read_bytes()) != data.DEV32_MANIFEST_SHA256:
        raise ValueError("Expected C31 manifest")
    dev = data.load_dev32(manifest)
    cache = root / "c32_sources"
    cache.mkdir(exist_ok=True)
    paths = [cache / "metadata.parquet", root / "Video-MME" / reserve.META,
             root / reserve.META, Path("/root/video-storage/Video-MME") / reserve.META]
    if os.getenv("PARQUET_PATH"):
        paths.insert(0, Path(os.environ["PARQUET_PATH"]))
    meta = next((p for p in paths if reserve.matches(p, 405167, reserve.META_SHA)), None)
    if meta is None:
        meta = reserve.fetch("lmms-lab/Video-MME/resolve/main/" + reserve.META,
                             paths[0], 405167, reserve.META_SHA)
    rows = {r["question_id"]: r for r in data.prep._load_metadata_rows(meta, "")}
    with Path(reserve.__file__).with_name("c32_sources.csv").open() as f:
        sources = {r["video_id"]: r for r in csv.DictReader(f)}
    files = data.candidates(root, TARGETS)
    groups = {}
    for v, spec in TARGETS.items():
        if smoke and v not in c.VIDEOS.values():
            continue
        if spec["split"] == "dev24":
            items = dev[v]
        else:
            folder = root / "c32_frames" / v
            frames = [str(folder / "f512_s280" / f"frame_{i:03d}.jpg") for i in range(512)]
            missing = not all(Path(p).is_file() for p in frames)
            if missing or v == c.VIDEOS[c.DIVE]:
                src = sources[v]
                size, sha = int(src["bytes"]), src["sha256"]
                if v not in files or not reserve.matches(files[v], size, sha):
                    files[v] = reserve.fetch(f"yanlaiy/VideoMME/resolve/{reserve.REVISION}/{v}.mp4",
                                             cache / (v + ".mp4"), size, sha)
            if missing:
                extract(files[v], folder, 280)
            items = [data.prep.normalize_videomme_row(rows[q], frames) for q in spec["questions"]]
        if (sorted(i["question_id"] for i in items) != spec["questions"]
                or any(i["video_id"] != v for i in items)
                or data.frame_digest(items[0]["frame_paths"]) != spec["frames"]):
            raise ValueError(f"Frozen C31/C32 input changed: {v}")
        groups[v] = items
    return groups, files


def extract(source, folder, edge):
    subprocess.run([sys.executable, "-c",
                    "import sys; from pathlib import Path; "
                    "from research.visual_memory.prepare_videomme import extract_uniform_frames; "
                    "extract_uniform_frames(Path(sys.argv[1]),Path(sys.argv[2]),512,int(sys.argv[3]))",
                    str(source), str(folder), str(edge)], check=True, timeout=1500)


def edits(item, folder, source):
    q = item["question_id"]
    times = c.regions(q)[0]
    original = item["frame_paths"]
    variants = {k: original.copy() for k in ("mask", "control", "zoom")}
    if source:
        extract(source, folder, 840)
        variants["detail"] = original.copy()
    for t in times:
        for i in (2*t, 2*t+1):
            im = Image.open(original[i]).convert("RGB")
            w, h = im.size
            box = (0, int(.63*h), w, h) if q == c.DIVE else (0, 0, round(.24*w), round(.24*h))
            bw, bh = box[2], box[3]-box[1]
            control = (0, 0, bw, bh) if q == c.DIVE else (w-bw, 0, w, bh)
            for name, paths in variants.items():
                image = im.copy()
                if name in ("mask", "control"):
                    image.paste((127,127,127), box if name == "mask" else control)
                else:
                    if name == "detail":
                        image = Image.open(folder / "f512_s840" / f"frame_{i:03d}.jpg").convert("RGB")
                        diff = np.abs(np.asarray(image.resize(im.size), float)-np.asarray(im, float)).mean()
                        if diff > 15:
                            raise ValueError(f"Source alignment failed: {q} frame {i}, MAE {diff}")
                    region = tuple(round(z * image.size[j%2] / im.size[j%2]) for j,z in enumerate(box))
                    image = image.crop(region).resize(im.size)
                path = folder / f"{name}_{i}.png"
                image.save(path)
                paths[i] = str(path)
    return variants
