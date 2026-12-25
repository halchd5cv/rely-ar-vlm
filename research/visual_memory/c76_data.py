"""C76 CPU-only LongVideoBench data adapter, blind stratified sampling, and 512-frame cache.

Completely separated from GPU evaluation so video downloading/decoding never wastes GPU billing.
Source audit:
  - Official `longvideobench/LongVideoBench` is gated (`gated=auto`) and bundles 150.47 GiB of
    val+test split tarballs.
  - Ungated pinned mirrors host exact `lvb_val.json` and unpacked individual `.mp4` files so we
    download only the selected 180 independent long videos (~11.5 GiB).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
from PIL import ImageOps

from research.visual_memory import c31_data as data31, c76_design as design

LVB_VAL_OFFICIAL_SHA256 = "d32bf2e0cbbdb4fa2e99666a5a49b5a19bca2ceec69222c9a7d3aad567d1fa23"
LVB_VAL_OFFICIAL_SIZE = 1_306_284
VIDEOMME_IDS_CSV = Path(__file__).resolve().parents[2] / "docs/research/cycle2-stage1/videomme_ids.csv"
VIDEOMME_IDS_CSV_SHA256 = "f9824d08cc8bff89637bff3d87b9f8b4a1053f94bfd980ad278d90c3a5edec40"

# Pinned ungated HuggingFace mirrors verified 2026-12-26 (246/246 eligible videos matched).
META_REPO = "lccshunli/LongVideoBench"
META_REV = "a8be12cb0a7caa0ce998c996783ec2fdbe38be4d"
VIDEO_MIRRORS: tuple[tuple[str, str, str], ...] = (
    ("Jialuo21/LongVideoBench", "0c30edb990835a4ffd48059cd84d0680c62887a3", "videos"),
    ("lccshunli/LongVideoBench", "a8be12cb0a7caa0ce998c996783ec2fdbe38be4d", "videos/videos"),
)

SUBTITLE_KEYWORD_RE = re.compile(r"\b(subtitle|subtitles|caption|captions|transcript)\b", re.IGNORECASE)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _hosts() -> list[str]:
    return list(
        dict.fromkeys(
            [
                (os.getenv("HF_ENDPOINT") or "https://hf-mirror.com").rstrip("/"),
                "https://hf-mirror.com",
                "https://huggingface.co",
            ]
        )
    )


def load_videomme_excluded_ids(csv_path: Path = VIDEOMME_IDS_CSV) -> set[str]:
    """Load all 900 Video-MME video IDs and verify registry integrity."""
    raw = csv_path.read_bytes().replace(b"\r\n", b"\n")
    got = hashlib.sha256(raw).hexdigest()
    if got != VIDEOMME_IDS_CSV_SHA256:
        raise ValueError(f"videomme_ids.csv SHA-256 mismatch: {got} != {VIDEOMME_IDS_CSV_SHA256}")
    ids: set[str] = set()
    for row in csv.DictReader(raw.decode("utf-8").splitlines()):
        vid = (row.get("video_id") or "").strip()
        if vid:
            ids.add(vid)
    if len(ids) != 900:
        raise ValueError(f"Expected 900 Video-MME IDs, found {len(ids)}")
    return ids


def filter_longvideobench_val(
    raw_items: list[dict[str, Any]],
    excluded_video_ids: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Apply pre-registered model-blind pure-visual long-video inclusion/exclusion rules."""
    counts = Counter()
    seen_qids: set[str] = set()
    eligible_by_video: dict[str, list[dict[str, Any]]] = {}

    for row in raw_items:
        counts["raw_items"] += 1
        vid = str(row.get("video_id") or "").strip()
        qid = str(row.get("id") or row.get("question_id") or "").strip()
        vpath = str(row.get("video_path") or "").strip()
        question = str(row.get("question") or "").strip()
        dg = row.get("duration_group")
        qcat = str(row.get("question_category") or "").strip()
        tcat = str(row.get("topic_category") or "").strip()
        level = str(row.get("level") or "").strip()
        duration = float(row.get("duration") or 0.0)
        cands = row.get("candidates")
        cc = row.get("correct_choice")

        if dg not in design.LONG_DURATION_GROUPS:
            counts["excluded_short_duration"] += 1
            continue
        if vid in excluded_video_ids:
            counts["excluded_videomme_overlap"] += 1
            continue
        if qcat.startswith("T"):
            counts["excluded_subtitle_t_category"] += 1
            continue
        if SUBTITLE_KEYWORD_RE.search(question):
            counts["excluded_subtitle_keyword"] += 1
            continue
        if (
            not vid
            or not qid
            or not vpath
            or not question
            or qid in seen_qids
            or not isinstance(cands, list)
            or not (2 <= len(cands) <= len(design.ALL_LETTERS))
            or any(not isinstance(c, str) or not c.strip() for c in cands)
            or isinstance(cc, bool)
            or not isinstance(cc, int)
            or not (0 <= cc < len(cands))
        ):
            counts["excluded_malformed"] += 1
            continue

        seen_qids.add(qid)
        num_opts = len(cands)
        letters = design.ALL_LETTERS[:num_opts]
        eligible_by_video.setdefault(vid, []).append(
            dict(
                video_id=vid,
                question_id=qid,
                video_path=vpath,
                question=question,
                options=[c.strip() for c in cands],
                answer_idx=int(cc),
                answer=letters[int(cc)],
                num_options=num_opts,
                duration_group=int(dg),
                duration=duration,
                question_category=qcat,
                topic_category=tcat,
                level=level,
            )
        )
        counts["eligible_items"] += 1

    # Deterministic question ordering inside each video cluster
    for vid in eligible_by_video:
        eligible_by_video[vid].sort(key=lambda r: r["question_id"])

    by_dg_vids = Counter(items[0]["duration_group"] for items in eligible_by_video.values())
    by_dg_qs = Counter(r["duration_group"] for items in eligible_by_video.values() for r in items)
    by_num_opts = Counter(r["num_options"] for items in eligible_by_video.values() for r in items)
    by_qcat = Counter(r["question_category"] for items in eligible_by_video.values() for r in items)
    filter_audit = dict(
        counts=dict(counts),
        eligible_videos=len(eligible_by_video),
        eligible_videos_by_dg={str(k): int(v) for k, v in sorted(by_dg_vids.items())},
        eligible_questions_by_dg={str(k): int(v) for k, v in sorted(by_dg_qs.items())},
        eligible_questions_by_num_options={str(k): int(v) for k, v in sorted(by_num_opts.items())},
        eligible_questions_by_category={k: int(v) for k, v in sorted(by_qcat.items())},
        rules=dict(
            include_duration_groups=list(design.LONG_DURATION_GROUPS),
            exclude_videomme_ids_csv_sha256=VIDEOMME_IDS_CSV_SHA256,
            exclude_question_category_prefix="T",
            exclude_subtitle_regex=SUBTITLE_KEYWORD_RE.pattern,
            use_subtitles=False,
        ),
    )
    return eligible_by_video, filter_audit


def select_stratified_cohort(
    eligible_by_video: dict[str, list[dict[str, Any]]],
    target_videos: int = design.TARGET_VIDEOS,
    seed: int = design.SEED,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, int]]:
    """Deterministically select a duration_group-stratified primary cohort and backup queues."""
    total_avail = len(eligible_by_video)
    if target_videos <= 0 or target_videos > total_avail:
        raise ValueError(f"target_videos={target_videos} out of range [1, {total_avail}]")

    strata: dict[int, list[str]] = {}
    for vid in sorted(eligible_by_video.keys()):
        dg = int(eligible_by_video[vid][0]["duration_group"])
        strata.setdefault(dg, []).append(vid)

    # Proportional largest-remainder allocation across duration_group strata.
    raw_alloc = {dg: (len(vids) * target_videos) / float(total_avail) for dg, vids in strata.items()}
    quotas = {dg: int(math.floor(val)) for dg, val in raw_alloc.items()}
    rem = target_videos - sum(quotas.values())
    for dg in sorted(strata.keys(), key=lambda k: (-(raw_alloc[k] - quotas[k]), k)):
        if rem <= 0:
            break
        if quotas[dg] < len(strata[dg]):
            quotas[dg] += 1
            rem -= 1

    primary: dict[str, list[str]] = {}
    backups: dict[str, list[str]] = {}
    for dg in sorted(strata.keys()):
        shuffled = list(strata[dg])
        rng = random.Random(f"{seed}:dg={dg}")
        rng.shuffle(shuffled)
        q = quotas[dg]
        primary[str(dg)] = shuffled[:q]
        backups[str(dg)] = shuffled[q:]
    return primary, backups, {str(k): int(v) for k, v in sorted(quotas.items())}


def fetch_lvb_val_json(cache_dir: Path, local_lvb_dir: Path | None = None) -> tuple[list[dict[str, Any]], dict]:
    """Load and verify lvb_val.json from local directory or pinned ungated HuggingFace mirror."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_candidates = []
    if local_lvb_dir is not None:
        local_candidates.append(local_lvb_dir / "lvb_val.json")
    local_candidates.append(cache_dir / "lvb_val.json")

    for cand in local_candidates:
        if cand.is_file():
            sha = _sha256_file(cand)
            data = json.loads(cand.read_bytes())
            if not isinstance(data, list) or len(data) != 1337:
                raise ValueError(f"Unexpected lvb_val.json length at {cand}: {type(data)}")
            meta = dict(
                source=str(cand),
                sha256=sha,
                size=cand.stat().st_size,
                matches_official_sha256=(sha == LVB_VAL_OFFICIAL_SHA256),
            )
            return data, meta

    target = cache_dir / "lvb_val.json"
    tmp = target.with_suffix(".json.part")
    last_err = None
    for host in _hosts():
        url = f"{host}/datasets/{META_REPO}/resolve/{META_REV}/lvb_val.json"
        try:
            r = requests.get(url, timeout=(15, 60))
            r.raise_for_status()
            raw = r.content
            sha = hashlib.sha256(raw).hexdigest()
            if len(raw) != LVB_VAL_OFFICIAL_SIZE or sha != LVB_VAL_OFFICIAL_SHA256:
                raise ValueError(
                    f"lvb_val.json checksum mismatch from {url}: size={len(raw)}, sha={sha}"
                )
            tmp.write_bytes(raw)
            tmp.replace(target)
            return json.loads(raw), dict(
                source=url,
                sha256=sha,
                size=len(raw),
                matches_official_sha256=True,
            )
        except Exception as exc:
            last_err = exc
            print(f"[lvb_val] retry after {type(exc).__name__} from {host}", flush=True)
    raise RuntimeError(f"Failed to download verified lvb_val.json: {last_err}")


def fetch_remote_video_info(video_paths: list[str]) -> dict[str, dict[str, Any]]:
    """Query HF paths-info in batches to obtain exact byte sizes and LFS SHA-256 OIDs."""
    info: dict[str, dict[str, Any]] = {}
    repo, rev, subpath = VIDEO_MIRRORS[0]
    remaining = sorted(set(video_paths))
    for i in range(0, len(remaining), 100):
        batch = [f"{subpath}/{vp}" for vp in remaining[i : i + 100]]
        last_err = None
        for host in _hosts():
            try:
                r = requests.post(
                    f"{host}/api/datasets/{repo}/paths-info/{rev}",
                    json={"paths": batch},
                    timeout=(15, 60),
                )
                r.raise_for_status()
                for entry in r.json():
                    vp = entry["path"].removeprefix(f"{subpath}/")
                    lfs = entry.get("lfs") or {}
                    info[vp] = dict(
                        size=int(entry.get("size") or lfs.get("size") or 0),
                        sha256=str(lfs.get("oid") or ""),
                    )
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise RuntimeError(f"Failed to fetch video paths-info: {last_err}")
    return info


def download_video_verified(
    video_path: str,
    target_path: Path,
    expected_size: int,
    expected_sha256: str,
    local_lvb_dir: Path | None = None,
) -> Path:
    """Resolve locally or download with HTTP Range resume; verify exact size & SHA-256."""
    if local_lvb_dir is not None:
        for cand in (local_lvb_dir / "videos" / video_path, local_lvb_dir / video_path):
            if cand.is_file():
                if expected_size and cand.stat().st_size != expected_size:
                    raise ValueError(f"Local video size mismatch: {cand}")
                if expected_sha256 and _sha256_file(cand) != expected_sha256:
                    raise ValueError(f"Local video SHA-256 mismatch: {cand}")
                return cand

    if target_path.is_file():
        ok_size = (not expected_size) or target_path.stat().st_size == expected_size
        ok_sha = (not expected_sha256) or _sha256_file(target_path) == expected_sha256
        if ok_size and ok_sha:
            return target_path
        target_path.unlink()

    target_path.parent.mkdir(parents=True, exist_ok=True)
    partial = target_path.with_suffix(target_path.suffix + ".part")
    hosts = _hosts()
    last_err = None

    for attempt in range(2):
        for repo, rev, subpath in VIDEO_MIRRORS:
            for host in hosts:
                url = f"{host}/datasets/{repo}/resolve/{rev}/{subpath}/{video_path}"
                offset = partial.stat().st_size if partial.exists() else 0
                if expected_size and offset > expected_size:
                    partial.unlink()
                    offset = 0
                if expected_size and offset == expected_size:
                    if not expected_sha256 or _sha256_file(partial) == expected_sha256:
                        partial.replace(target_path)
                        return target_path
                    partial.unlink()
                    offset = 0
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                try:
                    with requests.get(url, headers=headers, stream=True, timeout=(15, 120)) as resp:
                        if resp.status_code == 206:
                            cr = resp.headers.get("Content-Range", "")
                            if not cr.startswith(f"bytes {offset}-"):
                                continue
                            mode = "ab"
                        elif resp.status_code == 200:
                            offset = 0
                            mode = "wb"
                        else:
                            last_err = IOError(f"HTTP {resp.status_code} for {url}")
                            continue
                        with partial.open(mode) as f:
                            for chunk in resp.iter_content(1024 * 1024):
                                if not chunk:
                                    continue
                                if expected_size and f.tell() + len(chunk) > expected_size:
                                    raise IOError(f"Download exceeded expected size for {video_path}")
                                f.write(chunk)
                    if expected_size and partial.stat().st_size != expected_size:
                        last_err = IOError(
                            f"Short download for {video_path}: {partial.stat().st_size} != {expected_size}"
                        )
                        continue
                    if expected_sha256 and _sha256_file(partial) != expected_sha256:
                        partial.unlink()
                        last_err = IOError(f"SHA-256 mismatch for {video_path}")
                        continue
                    partial.replace(target_path)
                    return target_path
                except Exception as exc:
                    last_err = exc
        time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Failed to download verified {video_path}: {last_err}")


def decode_512_frames_padded(
    video_path: Path,
    out_dir: Path,
    source_sha256: str,
    *,
    num_frames: int = 512,
    frame_size: tuple[int, int] = design.FRAME_SIZE,
) -> list[str]:
    """Stream-decode 512 uniform frames padded to exact (W, H) so Qwen grid is always [256,12,20]."""
    import av

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [str(out_dir / f"frame_{i:03d}.jpg") for i in range(num_frames)]
    stamp = out_dir / "frames.json"
    if stamp.is_file() and all(Path(p).is_file() for p in paths):
        known = json.loads(stamp.read_bytes())
        if (
            known.get("source_sha256") == source_sha256
            and tuple(known.get("frame_size", ())) == frame_size
            and int(known.get("num_frames", -1)) == num_frames
            and data31.frame_digest(paths) == known.get("frames_sha256")
        ):
            return paths

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        total = int(stream.frames or 0)
        if total <= 0 and stream.duration and stream.average_rate and stream.time_base:
            total = int(round(float(stream.duration * stream.time_base) * float(stream.average_rate)))

    for attempt in range(2):
        j = 0
        decoded = 0
        if attempt == 1 and total < num_frames:
            raise ValueError(f"Video has only {total} frames (< {num_frames}): {video_path}")
        with av.open(str(video_path)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                decoded += 1
                if total >= num_frames:
                    while j < num_frames and i == j * (total - 1) // (num_frames - 1):
                        img = ImageOps.pad(frame.to_image().convert("RGB"), frame_size, color=(0, 0, 0))
                        img.save(paths[j], quality=90)
                        j += 1
        if decoded == total and j == num_frames:
            fsha = data31.frame_digest(paths)
            _atomic_write_json(
                stamp,
                dict(
                    source_sha256=source_sha256,
                    num_frames=num_frames,
                    frame_size=list(frame_size),
                    decoded_frames=decoded,
                    frames_sha256=fsha,
                ),
            )
            return paths
        total = decoded

    raise ValueError(f"Failed to decode {num_frames} aligned frames from {video_path} (decoded={decoded})")


def _decode_in_subprocess(video_path: Path, out_dir: Path, source_sha256: str) -> list[str]:
    """Run PyAV decode in a subprocess so a corrupt codec stream cannot crash the batch."""
    cmd = [
        sys.executable,
        "-c",
        (
            "import json, sys; from pathlib import Path; "
            "from research.visual_memory.c76_data import decode_512_frames_padded; "
            "decode_512_frames_padded(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])"
        ),
        str(video_path),
        str(out_dir),
        source_sha256,
    ]
    subprocess.run(cmd, check=True, timeout=900)
    return [str(out_dir / f"frame_{i:03d}.jpg") for i in range(512)]


def validate_manifest_rows(rows: list[dict[str, Any]], *, require_frames: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Validate frozen C76 JSONL manifest rows and return grouped {video_id: [items...]}."""
    if not rows:
        raise ValueError("Manifest contains 0 rows")
    seen_qids: set[str] = set()
    by_video: dict[str, list[dict[str, Any]]] = {}
    checked_frames: set[str] = set()

    for idx, r in enumerate(rows):
        vid = str(r.get("video_id") or "").strip()
        qid = str(r.get("question_id") or "").strip()
        q = str(r.get("question") or "").strip()
        opts = r.get("options")
        ans_idx = r.get("answer_idx")
        ans = str(r.get("answer") or "").strip().upper()
        dg = int(r.get("duration_group") or 0)
        fps = r.get("frame_paths")
        if (
            not vid
            or not qid
            or qid in seen_qids
            or not q
            or dg not in design.LONG_DURATION_GROUPS
            or not isinstance(opts, list)
            or not (2 <= len(opts) <= len(design.ALL_LETTERS))
            or any(not isinstance(o, str) or not o.strip() for o in opts)
            or isinstance(ans_idx, bool)
            or not isinstance(ans_idx, int)
            or not (0 <= ans_idx < len(opts))
            or ans != design.ALL_LETTERS[ans_idx]
            or int(r.get("num_options") or -1) != len(opts)
        ):
            raise ValueError(f"Invalid manifest row at index {idx}: vid={vid!r}, qid={qid!r}")
        if require_frames:
            if not isinstance(fps, list) or len(fps) != 512:
                raise ValueError(f"Expected 512 frame_paths for {vid}/{qid}")
            for p in fps:
                if p not in checked_frames:
                    if not Path(p).is_file():
                        raise ValueError(f"Missing frame file for {vid}/{qid}: {p}")
                    checked_frames.add(p)
        seen_qids.add(qid)
        by_video.setdefault(vid, []).append(r)

    for vid in by_video:
        by_video[vid].sort(key=lambda x: x["question_id"])
    return by_video


def load_frozen_manifest(
    manifest_path: Path,
    *,
    expected_sha256: str | None = None,
    require_frames: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], str]:
    """Load frozen C76 manifest JSONL and verify SHA-256 sidecar (if present) and schema."""
    raw = manifest_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    sidecar = manifest_path.with_suffix(".sha256")
    if sidecar.is_file():
        want = sidecar.read_text(encoding="utf-8").strip().split()[0]
        if sha != want:
            raise ValueError(f"Manifest SHA-256 mismatch vs {sidecar}: {sha} != {want}")
    if expected_sha256 and sha != expected_sha256:
        raise ValueError(f"Manifest SHA-256 mismatch vs expected: {sha} != {expected_sha256}")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    return validate_manifest_rows(rows, require_frames=require_frames), sha


def prepare_dataset(
    out_dir: Path,
    *,
    target_videos: int = design.TARGET_VIDEOS,
    seed: int = design.SEED,
    local_lvb_dir: Path | None = None,
    cleanup_videos: bool = False,
    plan_only: bool = False,
    workers: int = 3,
) -> dict[str, Any]:
    """Run CPU-only LongVideoBench cohort selection, verified download, and 512-frame caching."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_items, meta_info = fetch_lvb_val_json(out_dir, local_lvb_dir=local_lvb_dir)
    excluded_ids = load_videomme_excluded_ids()
    eligible_by_video, filter_audit = filter_longvideobench_val(raw_items, excluded_ids)
    primary, backups, quotas = select_stratified_cohort(
        eligible_by_video, target_videos=target_videos, seed=seed
    )

    plan_doc = dict(
        meta_info=meta_info,
        seed=seed,
        target_videos=target_videos,
        quotas=quotas,
        primary=primary,
        backups=backups,
        filter_audit=filter_audit,
    )
    _atomic_write_json(out_dir / "cohort_plan.json", plan_doc)
    if plan_only:
        print(
            f"C76 PLAN ONLY: eligible={filter_audit['eligible_videos']} videos, "
            f"target={target_videos}, quotas={quotas}",
            flush=True,
        )
        return plan_doc

    manifest_path = out_dir / "manifest.jsonl"
    meta_path = out_dir / "manifest_meta.json"
    if manifest_path.is_file() and meta_path.is_file():
        groups, sha = load_frozen_manifest(manifest_path, require_frames=True)
        print(f"C76 DATA ALREADY FROZEN: {len(groups)} videos, sha256={sha}", flush=True)
        return json.loads(meta_path.read_bytes())

    all_candidate_vps = [
        eligible_by_video[vid][0]["video_path"]
        for d_key in sorted(primary.keys())
        for vid in (primary[d_key] + backups[d_key])
    ]
    remote_info = fetch_remote_video_info(all_candidate_vps) if local_lvb_dir is None else {}

    videos_dir = out_dir / "videos"
    frames_dir = out_dir / "frames_512_280x168"
    failed_path = out_dir / "failed_videos.json"
    failed: dict[str, dict[str, str]] = json.loads(failed_path.read_bytes()) if failed_path.is_file() else {}
    selected: dict[str, list[str]] = {k: [] for k in sorted(primary.keys())}
    manifest_rows: list[dict[str, Any]] = []
    video_sha256: dict[str, str] = {}
    frames_sha256: dict[str, str] = {}

    def _process_one(vid: str) -> tuple[str, list[str], str, str]:
        items = eligible_by_video[vid]
        vpath = items[0]["video_path"]
        vdir = frames_dir / vid
        stamp = vdir / "frames.json"
        if stamp.is_file() and all((vdir / f"frame_{i:03d}.jpg").is_file() for i in range(512)):
            known = json.loads(stamp.read_bytes())
            fps = [str(vdir / f"frame_{i:03d}.jpg") for i in range(512)]
            if data31.frame_digest(fps) == known.get("frames_sha256"):
                return vid, fps, str(known["source_sha256"]), str(known["frames_sha256"])

        rinfo = remote_info.get(vpath, {})
        exp_size = int(rinfo.get("size") or 0)
        exp_sha = str(rinfo.get("sha256") or "")
        mp4 = download_video_verified(
            vpath, videos_dir / vpath, exp_size, exp_sha, local_lvb_dir=local_lvb_dir
        )
        src_sha = exp_sha or _sha256_file(mp4)
        fps = _decode_in_subprocess(mp4, vdir, src_sha)
        fsha = data31.frame_digest(fps)
        if cleanup_videos and local_lvb_dir is None and mp4.parent == videos_dir and mp4.is_file():
            mp4.unlink()
        return vid, fps, src_sha, fsha

    for d_key in sorted(primary.keys()):
        want = len(primary[d_key])
        queue = [v for v in (primary[d_key] + backups[d_key]) if v not in failed]
        cursor = 0
        while len(selected[d_key]) < want and cursor < len(queue):
            need = want - len(selected[d_key])
            batch = queue[cursor : cursor + need]
            cursor += len(batch)
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [(vid, pool.submit(_process_one, vid)) for vid in batch]
                for vid, fut in futs:
                    try:
                        _, fps, src_sha, fsha = fut.result()
                        selected[d_key].append(vid)
                        video_sha256[vid] = src_sha
                        frames_sha256[vid] = fsha
                        for item in eligible_by_video[vid]:
                            rec = dict(item)
                            rec["frame_paths"] = fps
                            rec["frames_sha256"] = fsha
                            manifest_rows.append(rec)
                        done_total = sum(len(vs) for vs in selected.values())
                        print(
                            f"[{done_total}/{target_videos}] ready {vid} (dg={d_key}, q={len(eligible_by_video[vid])})",
                            flush=True,
                        )
                    except Exception as exc:
                        failed[vid] = dict(duration_group=d_key, error=f"{type(exc).__name__}: {exc}")
                        _atomic_write_json(failed_path, failed)
                        print(f"[SKIP] {vid} (dg={d_key}): {type(exc).__name__}: {exc}", flush=True)

        if len(selected[d_key]) < want:
            raise RuntimeError(
                f"Stratum dg={d_key} exhausted after failures: got {len(selected[d_key])}/{want}"
            )

    manifest_rows.sort(key=lambda r: (r["video_id"], r["question_id"]))
    validate_manifest_rows(manifest_rows, require_frames=True)

    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest_rows) + "\n"
    tmp_m = manifest_path.with_suffix(".jsonl.tmp")
    tmp_m.write_text(payload, encoding="utf-8")
    tmp_m.replace(manifest_path)
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (out_dir / "manifest.sha256").write_text(f"{manifest_sha}  manifest.jsonl\n", encoding="utf-8")

    # Verify zero overlap with Video-MME again as final hard gate.
    selected_vids = sorted({r["video_id"] for r in manifest_rows})
    overlap = set(selected_vids) & excluded_ids
    if overlap:
        raise RuntimeError(f"Video-MME overlap detected in frozen manifest: {sorted(overlap)}")

    num_opts_dist = Counter(r["num_options"] for r in manifest_rows)
    qcat_dist = Counter(r["question_category"] for r in manifest_rows)
    tcat_dist = Counter(r["topic_category"] for r in manifest_rows)
    meta = dict(
        dataset="LongVideoBench_val_pure_visual_no_sub",
        seed=seed,
        target_videos=target_videos,
        n_videos=len(selected_vids),
        n_questions=len(manifest_rows),
        n_question_shifts=sum(r["num_options"] for r in manifest_rows),
        manifest_sha256=manifest_sha,
        meta_info=meta_info,
        frame_count=512,
        frame_size_wh=list(design.FRAME_SIZE),
        quotas=quotas,
        selected_videos_by_dg={k: sorted(vs) for k, vs in sorted(selected.items())},
        n_failed_replaced=len(failed),
        failed_videos=failed,
        questions_by_num_options={str(k): int(v) for k, v in sorted(num_opts_dist.items())},
        questions_by_category={k: int(v) for k, v in sorted(qcat_dist.items())},
        questions_by_topic={k: int(v) for k, v in sorted(tcat_dist.items())},
        videomme_overlap_count=0,
        filter_audit=filter_audit,
        video_sha256=video_sha256,
        frames_sha256=frames_sha256,
    )
    _atomic_write_json(meta_path, meta)
    print(f"C76 DATA READY: {len(selected_vids)} videos, {len(manifest_rows)} questions, sha256={manifest_sha}", flush=True)
    return meta


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="C76 CPU-only LongVideoBench preparation & 512-frame cache")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-videos", type=int, default=design.TARGET_VIDEOS)
    parser.add_argument("--seed", type=int, default=design.SEED)
    parser.add_argument("--local-lvb-dir", type=Path, default=None)
    parser.add_argument("--cleanup-videos", action="store_true", help="Delete downloaded MP4 after verified JPEG decode")
    parser.add_argument("--plan-only", action="store_true", help="Only fetch metadata and freeze sampling plan")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    prepare_dataset(
        args.out_dir,
        target_videos=args.target_videos,
        seed=args.seed,
        local_lvb_dir=args.local_lvb_dir,
        cleanup_videos=args.cleanup_videos,
        plan_only=args.plan_only,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
