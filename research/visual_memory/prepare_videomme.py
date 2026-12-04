"""Prepare frame-extracted JSONL manifests for Video-MME cloud evaluation.

Supports reading a local Video-MME parquet/JSONL metadata file or fetching
metadata from Hugging Face (`lmms-lab/Video-MME`), extracting uniformly sampled
RGB frames with `decord` / `av` / `cv2` / `ffmpeg`, and writing a clean JSONL
manifest where each QA item retains `video_id` for zero-leakage grouping.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image


def _extract_video_id(row: dict[str, Any]) -> str:
    """Extracts canonical video ID consistently across raw and normalized rows."""
    return str(row.get("videoID") or row.get("video_id") or "").strip()


def _coerce_option_text(opt: Any) -> str:
    """Return empty text for malformed options so QA validation rejects them."""
    return opt.strip() if isinstance(opt, str) else ""


def _is_valid_qa_record(rec: dict[str, Any]) -> bool:
    """Validates required Video-MME fields: non-empty IDs/question, 4 non-empty options, A-D answer."""
    if not rec.get("video_id") or not rec.get("question_id"):
        return False
    q_val = rec.get("question")
    if not isinstance(q_val, str) or not q_val.strip():
        return False
    opts = rec.get("options")
    if not isinstance(opts, list) or len(opts) != 4:
        return False
    if any(not isinstance(opt, str) or not opt.strip() for opt in opts):
        return False
    return rec.get("answer") in {"A", "B", "C", "D"}


def validate_manifest_items(
    items: Sequence[dict[str, Any]],
    *,
    require_frames: bool = False,
) -> list[dict[str, Any]]:
    """Returns normalized, validated Video-MME manifest rows for uniqueness and schema integrity."""
    if not items:
        raise ValueError("Manifest contains 0 items")
    seen_keys: set[tuple[str, str]] = set()
    normalized = []
    checked_frames: set[str] = set()
    for idx, raw in enumerate(items):
        rec = dict(raw)
        rec.update(
            video_id=_extract_video_id(raw),
            question_id=str(raw.get("question_id") or raw.get("id") or "").strip(),
            answer=str(raw.get("answer", "")).strip().upper(),
            duration=str(raw.get("duration", "")).strip().lower(),
        )
        if not _is_valid_qa_record(rec):
            raise ValueError(
                f"Invalid QA item at index {idx} "
                f"(video_id={rec['video_id']!r}, question_id={rec['question_id']!r})"
            )
        key = (rec["video_id"], rec["question_id"])
        if key in seen_keys:
            raise ValueError(
                f"Duplicate QA key (video_id={key[0]!r}, question_id={key[1]!r}) at index {idx}"
            )
        seen_keys.add(key)
        if rec["duration"] not in {"short", "medium", "long"}:
            raise ValueError(f"Invalid duration for {key}: {rec['duration']!r}")
        if require_frames:
            fps = raw.get("frame_paths")
            if not isinstance(fps, list) or not fps or any(not isinstance(p, str) or not p.strip() for p in fps):
                raise ValueError(
                    f"Missing or invalid frame_paths for (video_id={key[0]!r}, question_id={key[1]!r})"
                )

            for frame in fps:
                if frame not in checked_frames:
                    if not Path(frame).is_file():
                        raise ValueError(f"Missing frame file for {key}: {frame}")
                    checked_frames.add(frame)
        normalized.append(rec)
    return normalized


def _resize_long_edge(img: Image.Image, max_size: int) -> Image.Image:
    """Resizes PIL image keeping aspect ratio so long edge <= max_size."""
    if max_size <= 0:
        return img
    w, h = img.size
    long_edge = max(w, h)
    if long_edge <= max_size:
        return img
    scale = float(max_size) / float(long_edge)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.BICUBIC)


def resolve_video_file(video_dir: Path, video_id: str) -> Path | None:
    """Finds a matching video file for `video_id` under `video_dir`."""
    exts = (".mp4", ".mkv", ".webm", ".avi", ".mov")
    for ext in exts:
        direct = video_dir / f"{video_id}{ext}"
        if direct.is_file():
            return direct
    for ext in exts:
        matches = list(video_dir.rglob(f"{video_id}{ext}"))
        if matches:
            return matches[0]
    return None


def extract_uniform_frames(
    video_path: Path,
    out_dir: Path,
    num_frames: int = 64,
    frame_size: int = 280,
) -> list[str]:
    """Extracts `num_frames` uniformly spaced RGB JPEGs from `video_path`.

    Caches under a ``(num_frames, frame_size)``-keyed directory so changing frame
    count or resolution never reuses mismatched cached JPEGs.
    Tries `decord`, streaming `av`, `cv2`, and isolated `ffmpeg` CLI in order.
    """
    cache_tag = f"f{num_frames}_s{frame_size}"
    target_dir = out_dir if out_dir.name.endswith(f"_{cache_tag}") else out_dir / cache_tag
    target_dir.mkdir(parents=True, exist_ok=True)
    expected = [target_dir / f"frame_{i:03d}.jpg" for i in range(num_frames)]
    if all(p.is_file() for p in expected):
        return [str(p) for p in expected]

    pil_frames: list[Image.Image] = []

    # 1. Try decord
    try:
        import decord  # type: ignore

        vr = decord.VideoReader(str(video_path))
        total = len(vr)
        if total > 0:
            indices = [int(i * (total - 1) / max(num_frames - 1, 1)) for i in range(num_frames)]
            batch = vr.get_batch(indices).asnumpy()
            pil_frames = [_resize_long_edge(Image.fromarray(frame), frame_size) for frame in batch]
    except Exception:
        pil_frames = []

    # 2. Try PyAV (streaming: only retain sampled target frames to bound RAM)
    if not pil_frames:
        try:
            import av  # type: ignore

            with av.open(str(video_path)) as container:
                stream = container.streams.video[0]
                total = int(getattr(stream, "frames", 0) or 0)
                if total > 0:
                    indices = [int(i * (total - 1) / max(num_frames - 1, 1)) for i in range(num_frames)]
                    needed = set(indices)
                    max_needed = max(needed)
                    decoded_map: dict[int, Image.Image] = {}
                    for f_idx, frame in enumerate(container.decode(video=0)):
                        if f_idx in needed:
                            decoded_map[f_idx] = _resize_long_edge(frame.to_image(), frame_size)
                        if f_idx >= max_needed and len(decoded_map) >= len(needed):
                            break
                    if decoded_map:
                        avail = sorted(decoded_map)
                        pil_frames = [
                            decoded_map[idx]
                            if idx in decoded_map
                            else decoded_map[min(avail, key=lambda a: abs(a - idx))].copy()
                            for idx in indices
                        ]
        except Exception:
            pil_frames = []

    # 3. Try OpenCV
    if not pil_frames:
        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(str(video_path))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total > 0:
                indices = [int(i * (total - 1) / max(num_frames - 1, 1)) for i in range(num_frames)]
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, bgr = cap.read()
                    if not ok:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    pil_frames.append(_resize_long_edge(Image.fromarray(rgb), frame_size))
            cap.release()
        except Exception:
            pil_frames = []

    # 4. Fallback to isolated ffmpeg CLI with returncode check
    if not pil_frames and shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory(dir=target_dir) as tmp_dir:
            tmp_pattern = str(Path(tmp_dir) / "ffmpeg_raw_%04d.jpg")
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vf",
                f"fps=1,scale='if(gt(iw,ih),{frame_size},-2)':'if(gt(iw,ih),-2,{frame_size})'",
                tmp_pattern,
            ]
            proc = subprocess.run(cmd, check=False)
            if proc.returncode == 0:
                raw_files = sorted(Path(tmp_dir).glob("ffmpeg_raw_*.jpg"))
                if raw_files:
                    total = len(raw_files)
                    indices = [int(i * (total - 1) / max(num_frames - 1, 1)) for i in range(num_frames)]
                    for idx in indices:
                        with Image.open(raw_files[idx]) as im:
                            pil_frames.append(_resize_long_edge(im.convert("RGB"), frame_size))

    if not pil_frames:
        raise RuntimeError(
            f"Could not decode frames from {video_path}. "
            "Install `decord`, `av`, `opencv-python`, or `ffmpeg`."
        )

    # Pad if a decoder returned fewer than num_frames.
    while len(pil_frames) < num_frames:
        pil_frames.append(pil_frames[-1].copy())

    saved_paths: list[str] = []
    for i, frame in enumerate(pil_frames[:num_frames]):
        dst = expected[i]
        frame.convert("RGB").save(dst, format="JPEG", quality=90)
        saved_paths.append(str(dst))
    return saved_paths


def normalize_videomme_row(row: dict[str, Any], frame_paths: Sequence[str]) -> dict[str, Any]:
    """Converts a raw Video-MME metadata row into standardized manifest schema."""
    video_id = _extract_video_id(row)
    question_id = str(row.get("question_id") or row.get("id") or "").strip()
    options_raw = row.get("options")
    if options_raw is None:
        options: list[str] = []
    elif isinstance(options_raw, str):
        parsed = json.loads(options_raw)
        options = [_coerce_option_text(x) for x in parsed] if isinstance(parsed, list) else []
    else:
        options = [_coerce_option_text(x) for x in list(options_raw)]

    q_raw = row.get("question")
    question_text = q_raw.strip() if isinstance(q_raw, str) else ""

    return {
        "question_id": question_id,
        "video_id": video_id,
        "duration": str(row.get("duration", "unknown")).lower(),
        "domain": str(row.get("domain", "")),
        "sub_category": str(row.get("sub_category", "")),
        "task_type": str(row.get("task_type", "")),
        "question": question_text,
        "options": options,
        "answer": str(row.get("answer", "")).strip().upper(),
        "frame_paths": list(frame_paths),
    }


def _load_metadata_rows(parquet_path: Path | None, repo_id: str) -> Iterable[dict[str, Any]]:
    """Loads Video-MME rows from a local parquet/jsonl or Hugging Face dataset."""
    if parquet_path is None:
        try:
            from huggingface_hub import hf_hub_download  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Pass --parquet <path> or install `huggingface_hub` to fetch lmms-lab/Video-MME."
            ) from exc
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename="videomme/test-00000-of-00001.parquet",
            repo_type="dataset",
        )
        parquet_path = Path(downloaded)

    if parquet_path.suffix.lower() == ".jsonl":
        with parquet_path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    try:
        import pandas as pd  # type: ignore

        df = pd.read_parquet(parquet_path)
        return df.to_dict(orient="records")
    except ImportError:
        import pyarrow.parquet as pq  # type: ignore

        return pq.read_table(parquet_path).to_pylist()


def _load_excluded_video_ids(exclude_manifests: Sequence[Path] | None, *, canonical_only: bool = False) -> set[str]:
    """Collects video_id set from one or more JSONL manifests for zero-overlap filtering."""
    excluded: set[str] = set()
    if not exclude_manifests:
        return excluded
    for mpath in exclude_manifests:
        if not mpath.is_file():
            raise FileNotFoundError(f"Exclude manifest not found: {mpath}")
        with mpath.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if canonical_only:
                    vid = _extract_video_id(row)
                    if not vid:
                        raise ValueError(f"Missing video ID in inclusion manifest {mpath}")
                    excluded.add(vid)
                    continue
                for key in ("videoID", "video_id"):
                    val = str(row.get(key) or "").strip()
                    if val:
                        excluded.add(val)
    return excluded


def _stratified_sample_videos(
    video_ids: list[str],
    video_meta: dict[str, tuple[str, str]],
    max_videos: int,
    seed: int,
) -> list[str]:
    """Samples `max_videos` proportionally across (duration, domain) buckets."""
    if len(video_ids) <= max_videos:
        return video_ids
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[str]] = defaultdict(list)
    for vid in video_ids:
        buckets[video_meta[vid]].append(vid)

    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])

    total = len(video_ids)
    exact = {k: (len(buckets[k]) * max_videos) / total for k in keys}
    alloc = {k: min(len(buckets[k]), int(exact[k])) for k in keys}
    rem = max_videos - sum(alloc.values())
    if rem > 0:
        by_frac = sorted(keys, key=lambda k: (exact[k] - alloc[k], len(buckets[k])), reverse=True)
        for k in by_frac:
            if rem <= 0:
                break
            if alloc[k] < len(buckets[k]):
                alloc[k] += 1
                rem -= 1

    chosen: list[str] = []
    for k in keys:
        chosen.extend(buckets[k][: alloc[k]])
    return chosen


def build_manifest(
    video_dir: Path,
    frames_dir: Path,
    out_manifest: Path,
    parquet_path: Path | None = None,
    repo_id: str = "lmms-lab/Video-MME",
    duration: str = "long",
    max_videos: int | None = None,
    num_frames: int = 64,
    frame_size: int = 280,
    exclude_manifests: Sequence[Path] | None = None,
    include_manifests: Sequence[Path] | None = None,
    stratify: bool = True,
    seed: int = 42,
) -> int:
    """Extracts frames for available videos and writes zero-overlap JSONL manifest."""
    rows = _load_metadata_rows(parquet_path, repo_id)
    excluded_vids = _load_excluded_video_ids(exclude_manifests)
    included_vids = _load_excluded_video_ids(include_manifests, canonical_only=True) if include_manifests else None

    candidate_rows_by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    candidate_video_files: dict[str, Path] = {}
    video_meta: dict[str, tuple[str, str]] = {}
    ordered_vids: list[str] = []
    excluded_seen: set[str] = set()
    missing_video_ids: set[str] = set()
    seen_qids: set[tuple[str, str]] = set()
    skipped_invalid = 0
    skipped_duplicates = 0

    for raw in rows:
        dur = str(raw.get("duration", "")).lower()
        if duration != "all" and dur != duration.lower():
            continue
        vid = _extract_video_id(raw)
        if not vid:
            skipped_invalid += 1
            continue
        if vid in excluded_vids:
            excluded_seen.add(vid)
            continue
        if included_vids is not None and vid not in included_vids:
            continue

        probe_rec = normalize_videomme_row(raw, [])
        if not _is_valid_qa_record(probe_rec):
            skipped_invalid += 1
            continue
        qid_key = (vid, probe_rec["question_id"])
        if qid_key in seen_qids:
            skipped_duplicates += 1
            continue
        seen_qids.add(qid_key)

        if vid not in candidate_video_files:
            if vid in missing_video_ids:
                continue
            video_file = resolve_video_file(video_dir, vid)
            if video_file is None:
                missing_video_ids.add(vid)
                continue
            candidate_video_files[vid] = video_file
            video_meta[vid] = (dur, str(raw.get("domain", "")))
            ordered_vids.append(vid)

        candidate_rows_by_vid[vid].append(raw)

    chosen_vids = ordered_vids
    if max_videos is not None and len(ordered_vids) > max_videos:
        if stratify:
            chosen_vids = _stratified_sample_videos(ordered_vids, video_meta, max_videos, seed)
        else:
            chosen_vids = ordered_vids[:max_videos]

    selected_videos: dict[str, list[str]] = {}
    records: list[dict[str, Any]] = []
    cache_tag = f"f{num_frames}_s{frame_size}"
    for vid in chosen_vids:
        v_cache_dir = frames_dir / f"{vid}_{cache_tag}"
        expected_frames = [v_cache_dir / f"frame_{i:03d}.jpg" for i in range(num_frames)]
        if all(p.is_file() for p in expected_frames):
            selected_videos[vid] = [str(p) for p in expected_frames]
        else:
            selected_videos[vid] = extract_uniform_frames(
                candidate_video_files[vid],
                v_cache_dir,
                num_frames=num_frames,
                frame_size=frame_size,
            )
        for raw in candidate_rows_by_vid[vid]:
            records.append(normalize_videomme_row(raw, selected_videos[vid]))

    assert set(selected_videos.keys()).isdisjoint(excluded_vids), (
        "Overlap detected between selected videos and exclude_manifests"
    )

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[prepare_videomme] Wrote {len(records)} QA items across {len(selected_videos)} videos "
        f"-> {out_manifest} (excluded overlap videos: {len(excluded_seen)}, "
        f"missing videos: {len(missing_video_ids)}, skipped invalid: {skipped_invalid}, "
        f"skipped duplicates: {skipped_duplicates})"
    )
    return len(records)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Video-MME frame manifest")
    parser.add_argument("--video-dir", type=str, required=True, help="Directory holding Video-MME videos")
    parser.add_argument("--parquet", type=str, default=None, help="Optional local Video-MME parquet/jsonl")
    parser.add_argument("--repo-id", type=str, default="lmms-lab/Video-MME")
    parser.add_argument("--duration", choices=["short", "medium", "long", "all"], default="long")
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--num-frames", type=int, default=64)
    parser.add_argument("--frame-size", type=int, default=280)
    parser.add_argument("--frames-dir", type=str, default="/root/autodl-tmp/datasets/videomme_frames")
    parser.add_argument("--out-manifest", type=str, default="/root/autodl-tmp/datasets/videomme_long.jsonl")
    parser.add_argument(
        "--exclude-manifest",
        type=str,
        default=None,
        help="Comma-separated JSONL manifest paths whose video_ids must be excluded",
    )
    parser.add_argument(
        "--include-manifest",
        type=str,
        default=None,
        help="Comma-separated JSONL manifest paths acting as video_id whitelist",
    )
    parser.add_argument("--stratify", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    exclude_paths = (
        [Path(x.strip()) for x in args.exclude_manifest.split(",") if x.strip()]
        if args.exclude_manifest
        else None
    )
    include_paths = (
        [Path(x.strip()) for x in args.include_manifest.split(",") if x.strip()]
        if args.include_manifest
        else None
    )
    build_manifest(
        video_dir=Path(args.video_dir),
        frames_dir=Path(args.frames_dir),
        out_manifest=Path(args.out_manifest),
        parquet_path=Path(args.parquet) if args.parquet else None,
        repo_id=args.repo_id,
        duration=args.duration,
        max_videos=args.max_videos,
        num_frames=args.num_frames,
        frame_size=args.frame_size,
        exclude_manifests=exclude_paths,
        include_manifests=include_paths,
        stratify=bool(args.stratify),
        seed=int(args.seed),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
