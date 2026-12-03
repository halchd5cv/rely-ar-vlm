"""Prepare frame-extracted JSONL manifests for Video-MME cloud evaluation.

Supports reading a local Video-MME parquet/JSONL metadata file or fetching
metadata from Hugging Face (`lmms-lab/Video-MME`), extracting uniformly sampled
RGB frames with `decord` / `av` / `cv2` / `ffmpeg`, and writing a clean JSONL
manifest where each QA item retains `video_id` for zero-leakage grouping.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image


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

    Skips decoding if all expected frame JPEGs already exist for fast resume.
    Tries `decord`, `av`, `cv2`, and `ffmpeg` CLI in order.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    expected = [out_dir / f"frame_{i:03d}.jpg" for i in range(num_frames)]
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

    # 2. Try PyAV
    if not pil_frames:
        try:
            import av  # type: ignore

            with av.open(str(video_path)) as container:
                decoded = [frame.to_image() for frame in container.decode(video=0)]
            total = len(decoded)
            if total > 0:
                indices = [int(i * (total - 1) / max(num_frames - 1, 1)) for i in range(num_frames)]
                pil_frames = [_resize_long_edge(decoded[idx], frame_size) for idx in indices]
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

    # 4. Fallback to ffmpeg CLI
    if not pil_frames and shutil.which("ffmpeg"):
        tmp_pattern = str(out_dir / "ffmpeg_raw_%04d.jpg")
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
        subprocess.run(cmd, check=False)
        raw_files = sorted(out_dir.glob("ffmpeg_raw_*.jpg"))
        if raw_files:
            total = len(raw_files)
            indices = [int(i * (total - 1) / max(num_frames - 1, 1)) for i in range(num_frames)]
            for idx in indices:
                with Image.open(raw_files[idx]) as im:
                    pil_frames.append(_resize_long_edge(im.convert("RGB"), frame_size))
            for rf in raw_files:
                rf.unlink(missing_ok=True)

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
    video_id = str(row.get("videoID") or row.get("video_id") or "").strip()
    question_id = str(row.get("question_id") or row.get("id") or "").strip()
    options_raw = row.get("options") or []
    if isinstance(options_raw, str):
        options = json.loads(options_raw)
    else:
        options = [str(x) for x in list(options_raw)]

    return {
        "question_id": question_id,
        "video_id": video_id,
        "duration": str(row.get("duration", "unknown")).lower(),
        "domain": str(row.get("domain", "")),
        "sub_category": str(row.get("sub_category", "")),
        "question": str(row.get("question", "")).strip(),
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


def _load_excluded_video_ids(exclude_manifests: Sequence[Path] | None) -> set[str]:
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
                vid = str(row.get("video_id") or row.get("videoID") or "").strip()
                if vid:
                    excluded.add(vid)
    return excluded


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
) -> int:
    """Extracts frames for available videos and writes zero-overlap JSONL manifest."""
    rows = _load_metadata_rows(parquet_path, repo_id)
    excluded_vids = _load_excluded_video_ids(exclude_manifests)
    selected_videos: dict[str, list[str]] = {}
    excluded_seen: set[str] = set()
    records: list[dict[str, Any]] = []
    missing_videos = 0

    for raw in rows:
        dur = str(raw.get("duration", "")).lower()
        if duration != "all" and dur != duration.lower():
            continue
        vid = str(raw.get("videoID") or raw.get("video_id") or "").strip()
        if not vid:
            continue
        if vid in excluded_vids:
            excluded_seen.add(vid)
            continue

        if vid not in selected_videos:
            if max_videos is not None and len(selected_videos) >= max_videos:
                continue
            expected_frames = [frames_dir / vid / f"frame_{i:03d}.jpg" for i in range(num_frames)]
            if all(p.is_file() for p in expected_frames):
                selected_videos[vid] = [str(p) for p in expected_frames]
            else:
                video_file = resolve_video_file(video_dir, vid)
                if video_file is None:
                    missing_videos += 1
                    continue
                selected_videos[vid] = extract_uniform_frames(
                    video_file,
                    frames_dir / vid,
                    num_frames=num_frames,
                    frame_size=frame_size,
                )

        records.append(normalize_videomme_row(raw, selected_videos[vid]))

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[prepare_videomme] Wrote {len(records)} QA items across {len(selected_videos)} videos "
        f"-> {out_manifest} (excluded overlap videos: {len(excluded_seen)}, "
        f"skipped missing videos: {missing_videos})"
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    exclude_paths = (
        [Path(x.strip()) for x in args.exclude_manifest.split(",") if x.strip()]
        if args.exclude_manifest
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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
