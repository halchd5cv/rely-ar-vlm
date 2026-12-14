#!/usr/bin/env bash
# Non-destructive check of STC baseline repo, eval_stc CLI, and multi-benchmark datasets
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"

BASELINES_DIR="${BASELINES_DIR:-/root/autodl-tmp/baselines_2026}"
STC_DIR="$BASELINES_DIR/STC"
DATASETS_DIR="${DATASETS_DIR:-/root/autodl-tmp/datasets}"

echo "=== Disk Usage ==="
df -h /root/autodl-tmp

echo ""
echo "=== Datasets Directory ($DATASETS_DIR) ==="
ls -lh "$DATASETS_DIR" || true
find "$DATASETS_DIR" -maxdepth 2 \( -iname "*ovo*" -o -iname "*longvideo*" -o -iname "*videomme*" \) | sort || true

echo ""
echo "=== STC Repository ($STC_DIR) ==="
if [ -d "$STC_DIR/.git" ]; then
  git -C "$STC_DIR" rev-parse HEAD
  find "$STC_DIR" -maxdepth 3 \( -name "*.py" -o -name "*.sh" \) | sort | head -n 40
else
  echo "STC repo not found at $STC_DIR (run bash scripts/g2_setup_baselines_autodl.sh if needed)"
fi

echo ""
echo "=== eval_stc.py CLI Help ==="
python -m research.visual_memory.eval_stc --help | head -n 45
