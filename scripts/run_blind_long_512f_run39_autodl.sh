#!/usr/bin/env bash
# Run 39: One-shot independent long-video blind evaluation (512f) under the frozen protocol
# (docs/research/2026-12-08-frozen-protocol.md), excluding all 116 historical pilot/dev videos.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
STC_REPO="${STC_REPO:-/root/autodl-tmp/baselines_2026/STC}"
FLUXMEM_REPO="${FLUXMEM_REPO:-/root/autodl-tmp/baselines_2026/FluxMem}"
VIDEOMEMCOMP_REPO="${VIDEOMEMCOMP_REPO:-/root/autodl-tmp/baselines_2026/VideoMemComp}"
VIDEO_DIR="${VIDEO_DIR:-/root/autodl-tmp/datasets/videomme/data}"
PARQUET_PATH="${PARQUET_PATH:-/root/autodl-tmp/datasets/videomme/test-00000-of-00001.parquet}"
FRAMES_DIR="${FRAMES_DIR:-/root/autodl-tmp/datasets/videomme_frames}"
MAX_VIDEOS="${MAX_VIDEOS:-60}"
BLIND_MANIFEST="${BLIND_MANIFEST:-/root/autodl-tmp/datasets/videomme_blind_long_512f_run39.jsonl}"
DEV_MANIFEST_512F="${DEV_MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/blind_long_512f_run39}"
DTYPE="${DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
WARMUP_ITEMS="${WARMUP_ITEMS:-1}"

export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

cd "$REPO_DIR"
mkdir -p "$OUT_DIR/summary"

HIST_EXCLUDE="$REPO_DIR/research/data/manifests/excluded_history_videos.jsonl"
EXCLUDE_LIST="$HIST_EXCLUDE"
if [ -f "$DEV_MANIFEST_512F" ]; then
  EXCLUDE_LIST="$HIST_EXCLUDE,$DEV_MANIFEST_512F"
fi

if [ ! -s "$BLIND_MANIFEST" ]; then
  echo "=== [Run 39 Step 1] Building zero-leakage independent long-video manifest (512f, max_videos=$MAX_VIDEOS) ==="
  if [ ! -d "$VIDEO_DIR" ] || ! find "$VIDEO_DIR" -type f \( -name "*.mp4" -o -name "*.mkv" -o -name "*.webm" -o -name "*.avi" -o -name "*.mov" \) -print -quit | grep -q .; then
    echo "[Run 39][error] No video files found under VIDEO_DIR=$VIDEO_DIR."
    echo "Hint: check where Video-MME videos/archives live (e.g. find /root/autodl-tmp -maxdepth 4 -name '*.mp4' -o -name 'videos_chunked*'), then rerun with VIDEO_DIR=/path/to/videos bash scripts/run_blind_long_512f_run39_autodl.sh"
    exit 1
  fi
  PREP_ARGS=(
    --video-dir "$VIDEO_DIR"
    --duration long
    --num-frames 512
    --frame-size 280
    --max-videos "$MAX_VIDEOS"
    --stratify
    --seed 2026
    --exclude-manifest "$EXCLUDE_LIST"
    --frames-dir "$FRAMES_DIR"
    --out-manifest "$BLIND_MANIFEST"
  )
  [ -f "$PARQUET_PATH" ] && PREP_ARGS+=(--parquet "$PARQUET_PATH")
  python -m research.visual_memory.prepare_videomme "${PREP_ARGS[@]}"
else
  echo "=== [Run 39 Step 1] Reusing existing blind manifest: $BLIND_MANIFEST ==="
fi

echo "=== [Run 39 Step 1] Auditing zero-leakage manifest disjointness ==="
BLIND_MANIFEST="$BLIND_MANIFEST" EXCLUDE_LIST="$EXCLUDE_LIST" OUT_DIR="$OUT_DIR" python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

blind_path = Path(os.environ["BLIND_MANIFEST"])
exclude_paths = [Path(p) for p in os.environ["EXCLUDE_LIST"].split(",") if p.strip()]
out_dir = Path(os.environ["OUT_DIR"])

excluded_vids = set()
for ep in exclude_paths:
    for line in ep.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        vid = str(row.get("video_id") or row.get("videoID") or "").strip()
        if vid:
            excluded_vids.add(vid)

blind_bytes = blind_path.read_bytes()
blind_rows = [json.loads(l) for l in blind_bytes.decode("utf-8").splitlines() if l.strip()]
blind_vids = sorted({str(r["video_id"]).strip() for r in blind_rows})
overlap = sorted(set(blind_vids) & excluded_vids)
assert len(blind_vids) > 0, "Blind manifest is empty"
assert not overlap, f"LEAKAGE DETECTED against excluded history videos: {overlap}"

audit = {
    "blind_manifest": str(blind_path),
    "blind_manifest_sha256": hashlib.sha256(blind_bytes).hexdigest(),
    "num_excluded_history_videos": len(excluded_vids),
    "num_blind_videos": len(blind_vids),
    "num_blind_questions": len(blind_rows),
    "overlap_count": 0,
}
(out_dir / "summary" / "blind_manifest_audit.json").write_text(
    json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
print(json.dumps(audit, indent=2, ensure_ascii=False))
PY

echo "=== [Run 39 Step 2 1/4] Frozen Candidate (StreamingZeroProbe_spatial2x2_merge_only) ==="
python -m research.visual_memory.eval_native_videos \
  --mode cloud --method StreamingZeroProbe --manifest "$BLIND_MANIFEST" --model-name "$MODEL_PATH" \
  --out-dir "$OUT_DIR/candidate" --budget-ratio 0.125 --token-cap 1900 \
  --spatial-block-size 2 --merge-mode merge_only --merge-threshold 0.5 \
  --warmup-items "$WARMUP_ITEMS" --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"

echo "=== [Run 39 Step 2 2/4] Frozen Baseline 1: STC (gaussian, cap=1900) ==="
python -m research.visual_memory.eval_stc \
  --mode cloud --method STC --manifest "$BLIND_MANIFEST" --model-name "$MODEL_PATH" --stc-repo "$STC_REPO" \
  --out-dir "$OUT_DIR/stc" --budget-ratio 0.125 --token-cap 1900 \
  --cacher-strategy selective --cache-interval 2 --update-token-ratio 0.25 \
  --selector-metric cosine --prune-strategy gaussian --channel-keep-ratio 0.5 --encode-chunk-size 1 \
  --warmup-items "$WARMUP_ITEMS" --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"

echo "=== [Run 39 Step 2 3/4] Frozen Baseline 2: VideoMemComp (kv1750, deterministic) ==="
python -m research.visual_memory.eval_videomemcomp \
  --mode cloud --method VideoMemComp --manifest "$BLIND_MANIFEST" --model-name "$MODEL_PATH" \
  --videomemcomp-repo "$VIDEOMEMCOMP_REPO" --out-dir "$OUT_DIR/vmc" --budget-ratio 0.125 \
  --drop-threshold 0.5 --in-frame-threshold 0.75 --kv-budget-per-layer 1750 --budget-strategy tri_hybrid \
  --warmup-items "$WARMUP_ITEMS" --deterministic --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"

echo "=== [Run 39 Step 2 4/4] Frozen Baseline 3: FluxMem (2,4,0.32, deterministic) ==="
python -m research.visual_memory.eval_fluxmem \
  --mode cloud --method FluxMem --manifest "$BLIND_MANIFEST" --model-name "$MODEL_PATH" \
  --fluxmem-repo "$FLUXMEM_REPO" --out-dir "$OUT_DIR/flux" --budget-ratio 0.125 \
  --short-frames 2 --medium-frames 4 --pair-sim-threshold 0.32 \
  --seed 42 --reset-seed-per-item --fresh-algo-per-item \
  --warmup-items "$WARMUP_ITEMS" --deterministic --dtype "$DTYPE" --attn-impl "$ATTN_IMPL"

echo "=== [Run 39 Step 3] Pre-registered Primary Family Paired Comparison & Resource Re-grading ==="
python -m research.visual_memory.compare_runs \
  --primary "$OUT_DIR/candidate/predictions.jsonl:StreamingZeroProbe_spatial2x2_merge_only@0.125" \
  --baselines "$OUT_DIR/stc/predictions.jsonl:STC@0.125,$OUT_DIR/vmc/predictions.jsonl:VideoMemComp@0.125,$OUT_DIR/flux/predictions.jsonl:FluxMem@0.125" \
  --budget-ratio 0.125 \
  --out-json "$OUT_DIR/summary/compare_blind_512f.json" \
  | tee "$OUT_DIR/summary/COMPARE_BLIND_512F.md"

OUT_DIR="$OUT_DIR" python - <<'PY'
import json
import os
from pathlib import Path
from research.visual_memory.calibrate_resource_protocol import evaluate_resource_match

out_dir = Path(os.environ["OUT_DIR"])
audit = json.loads((out_dir / "summary" / "blind_manifest_audit.json").read_text(encoding="utf-8"))
comp = json.loads((out_dir / "summary" / "compare_blind_512f.json").read_text(encoding="utf-8"))

def load_arm(name):
    s = json.loads((out_dir / name / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (out_dir / name / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return s, rows

cand_s, cand_rows = load_arm("candidate")
arms = [("Candidate", cand_s, cand_rows)]
for folder, label in [("stc", "STC"), ("vmc", "VideoMemComp"), ("flux", "FluxMem")]:
    s, rows = load_arm(folder)
    arms.append((label, s, rows))

lines = [
    "# Run 39 Independent Long-Video Blind Confirmation Summary (512f)",
    "",
    f"- Independent Blind Set: `{audit['num_blind_videos']} videos / {audit['num_blind_questions']} questions` (overlap with `{audit['num_excluded_history_videos']}` excluded historical videos: `{audit['overlap_count']}`)",
    f"- Manifest SHA-256: `{audit['blind_manifest_sha256']}`",
    "",
    "## 1. Accuracy, Resource Re-grading & Runtime",
    "",
    "| Method | Correct / Q (Acc) | Mean Kept Vis | Mean KV (MiB) | ΔKV vs Cand | Resource Tier | Forward (ms) | Wall (ms) | Peak GPU (MiB) |",
    "|---|---:|---:|---:|---:|---|---:|---:|---:|",
]
for label, s, rows in arms:
    if label == "Candidate":
        tier = "reference"
        dkv = "+0.00%"
    else:
        m = evaluate_resource_match(rows, cand_rows)
        tier = m["match_status"]
        dkv = f"{(m['delta_kv_mib_mean'] / max(m['ref_mean_kv_mib'], 1e-9)) * 100.0:+.2f}%"
    lines.append(
        f"| `{label}` | `{s['correct']} / {s['num_questions']} ({s['acc']:.1%})` | "
        f"`{s['mean_kept_vis_tokens']:.1f}` | `{s['mean_kv_mib']:.2f}` | `{dkv}` | `{tier}` | "
        f"`{s['mean_forward_ms']:.1f}` | `{s['mean_wall_ms']:.1f}` | `{s['max_peak_gpu_mib']:.1f}` |"
    )

lines.extend(["", "## 2. Pre-registered Primary Family (Holm-Bonferroni Adjusted)", "", comp["markdown"], ""])
md = "\n".join(lines)
(out_dir / "summary" / "BLIND_SUMMARY.md").write_text(md, encoding="utf-8")
print(md)
PY

echo "=== [Run 39] Packaging archive ==="
cd "$(dirname "$OUT_DIR")"
tar -czf "$(basename "$OUT_DIR").tar.gz" "$(basename "$OUT_DIR")/"
ls -lh "$(dirname "$OUT_DIR")/$(basename "$OUT_DIR").tar.gz"
