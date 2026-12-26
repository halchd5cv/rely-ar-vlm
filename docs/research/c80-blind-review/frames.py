"""Build local 512-frame contact sheets at the same decoded indices as C76."""
import hashlib
import io
import json
from pathlib import Path

import av
from PIL import Image, ImageOps


def prepare(path: Path, dest: Path, expected: str):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Video differs from C78: {path}")
    dest.mkdir(exist_ok=True, parents=True)
    cache = dest / f"{path.stem}.json"
    sheets = [dest / f"{path.stem}-{i}.jpg" for i in range(8)]
    if cache.exists() and all(s.exists() for s in sheets):
        saved = json.loads(cache.read_bytes())
        if saved["source"] == expected:
            return saved
    with av.open(str(path)) as video:
        count = sum(p.size > 0 for p in video.demux(video=0))
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 4
        stream.thread_type = "AUTO"
        times, digest = [], hashlib.sha256()
        for i, frame in enumerate(video.decode(video=0)):
            j = len(times)
            if j >= 512 or i != j * (count - 1) // 511:
                continue
            times.append(round(float(frame.time), 6))
            rgb = frame.to_image().convert("RGB")
            jpg = io.BytesIO()
            ImageOps.pad(rgb, (280, 168), color=(0, 0, 0)).save(jpg, "JPEG", quality=90)
            digest.update(hashlib.sha256(jpg.getvalue()).digest())
            if j % 64 == 0:
                sheet = Image.new("RGB", (8 * 240, 8 * 135))
            tile = ImageOps.pad(rgb, (240, 135), color=(0, 0, 0))
            sheet.paste(tile, (j % 8 * 240, j // 8 % 8 * 135))
            if j % 64 == 63:
                sheet.save(sheets[j // 64], quality=86)
    if i + 1 != count or len(times) != 512 or times != sorted(set(times)):
        raise ValueError(f"Check frame indices: {path}")
    result = dict(source=expected, times=times, count=count, frame_digest=digest.hexdigest())
    cache.write_text(json.dumps(result), encoding="utf-8")
    return result
