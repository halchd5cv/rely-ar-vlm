#!/usr/bin/env bash
# G2 Baseline Setup & Readiness Check on AutoDL
# Clones and verifies exact locked commits for Track A (STC, FluxMem, VideoMemComp)
# and Track B (StreamingTOM) without touching any sealed confirmation splits.
set -euo pipefail

BASELINES_DIR="${BASELINES_DIR:-/root/autodl-tmp/baselines_2026}"
MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/hf_cache/Qwen2.5-VL-7B-Instruct}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"
OVO_BENCH_DIR="${OVO_BENCH_DIR:-/root/autodl-tmp/datasets/OVO-Bench}"
LVB_DIR="${LVB_DIR:-/root/autodl-tmp/datasets/LongVideoBench}"

mkdir -p "$BASELINES_DIR"

REPOS=(
  "STC|https://github.com/lern-to-write/STC.git|cf53f781d8740df5c07d7924756acc429641ffd0"
  "FluxMem|https://github.com/ShareLab-SII/FluxMem.git|6fdbf65b6f2af1a94ca41d542be5be86a565d338"
  "VideoMemComp|https://github.com/hhnk666/VideoMemComp.git|754fcc407bfe1a641970e687719af4d067f272ed"
  "StreamingTOM|https://github.com/YIGE24/StreamingTOM.git|6c66b05065692bc3fa4c6ec7fa9cad84d3b0cd75"
)

echo "=== G2 Baseline Repository Lock Check ($BASELINES_DIR) ==="
failed=0
for spec in "${REPOS[@]}"; do
  IFS='|' read -r name url sha <<< "$spec"
  dest="$BASELINES_DIR/$name"
  if [[ ! -d "$dest/.git" ]]; then
    echo "[$name] Cloning $url -> $dest"
    git clone "$url" "$dest"
  fi
  current="$(git -C "$dest" rev-parse HEAD)"
  if [[ "$current" != "$sha" ]]; then
    echo "[$name] Checking out locked commit $sha (was $current)"
    git -C "$dest" fetch --all --tags --quiet
    git -C "$dest" checkout "$sha"
  fi
  verified="$(git -C "$dest" rev-parse HEAD)"
  if [[ "$verified" == "$sha" ]]; then
    echo "[$name] OK ($verified)"
  else
    echo "[$name] MISMATCH: expected $sha, got $verified"
    failed=1
  fi
done

echo ""
echo "=== G2 Local Asset & Dataset Readiness ==="
check_path() {
  local label="$1"
  local path="$2"
  local required="$3"
  if [[ -e "$path" ]]; then
    echo "[$label] FOUND: $path"
  else
    echo "[$label] MISSING ($required): $path"
    if [[ "$required" == "required" ]]; then
      failed=1
    fi
  fi
}

check_path "Model (Qwen2.5-VL-7B)" "$MODEL_PATH" "required"
check_path "dev32 512f manifest" "$MANIFEST_512F" "required"
check_path "OVO-Bench dir" "$OVO_BENCH_DIR" "optional_next"
check_path "LongVideoBench dir" "$LVB_DIR" "optional_next"

echo ""
if [[ "$failed" -ne 0 ]]; then
  echo "G2 readiness check FAILED. Resolve missing required assets or repo commits above."
  exit 1
fi
echo "G2 readiness check PASSED. Next steps:"
echo "  1. Run native STC verification in $BASELINES_DIR/STC (target <= 1.0 pp vs paper)."
echo "  2. Run StreamingTOM CTR vs full OQM check in $BASELINES_DIR/StreamingTOM."
echo "  3. Keep Video-MME 204 reserve videos & Run 39 (60 videos) untouched."
