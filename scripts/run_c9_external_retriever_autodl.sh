#!/usr/bin/env bash
# C9 Step 3: External SigLIP/CLIP retriever on dev32 (evaluated against C3 if present)
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
RETRIEVER_MODEL="${RETRIEVER_MODEL:-google/siglip-so400m-patch14-384}"
OUT_DIR="${OUT_DIR:-/root/autodl-tmp/outputs/c9_siglip_fixed}"
MANIFEST_512F="${MANIFEST_512F:-/root/autodl-tmp/datasets/videomme_unseen_long32_512f.jsonl}"

mkdir -p "$(dirname "$OUT_DIR")"
mkdir "$OUT_DIR"
python -u -m research.visual_memory.c9_external_retriever \
  --manifest "$MANIFEST_512F" \
  --model-name "$RETRIEVER_MODEL" \
  --out-dir "$OUT_DIR" \
  --frames-per-seg 8 \
  --batch-size 32

tar -czf "${OUT_DIR}.tar.gz" -C "$(dirname "$OUT_DIR")" "$(basename "$OUT_DIR")"
echo "${OUT_DIR}.tar.gz"
sha256sum "${OUT_DIR}.tar.gz"
