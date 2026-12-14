#!/usr/bin/env bash
# Non-destructive G2 inspection for StreamingTOM & STC locked baseline repositories
set -euo pipefail

BASELINES_DIR="${BASELINES_DIR:-/root/autodl-tmp/baselines_2026}"
STOM_DIR="$BASELINES_DIR/StreamingTOM"
STC_DIR="$BASELINES_DIR/STC"

echo "=== GPU & Environment Check ==="
python - <<'PY'
import torch, transformers
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(),
      "gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("transformers:", transformers.__version__)
PY

echo ""
echo "=== StreamingTOM Native Entrypoints ($STOM_DIR) ==="
git -C "$STOM_DIR" rev-parse HEAD
find "$STOM_DIR" -maxdepth 4 \( -name "ctr.py" -o -name "oqm.py" -o -name "*videomme*" -o -name "*.yaml" \) | sort

echo ""
echo "=== STC Native Entrypoints ($STC_DIR) ==="
git -C "$STC_DIR" rev-parse HEAD
find "$STC_DIR" -maxdepth 3 \( -name "*.py" -o -name "*.sh" \) | sort | head -n 40
