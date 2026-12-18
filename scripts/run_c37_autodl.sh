#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_DIR:-/root/autodl-tmp/rely-ar-vlm}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
mkdir -p "$root"
name="c37_distill_$(git rev-parse --short=12 HEAD)"
exec 9>"$root/$name.lock"
flock -n 9 || { echo "C37 already running"; exit 1; }
git diff --quiet HEAD -- research/visual_memory scripts/run_c37_autodl.sh || { echo "Tracked code changed"; exit 1; }
out="$root/$name"
archive="$out.tar.gz"
if [[ ! -f "$archive" ]]; then
  python -u -m research.visual_memory.c37_distill "${out}_smoke" --smoke
  python -m research.visual_memory.c37_audit "${out}_smoke"
  python -u -m research.visual_memory.c37_distill "$out"
  python -m research.visual_memory.c37_audit "$out"
  git archive --format=tar.gz -o "$out/source.tar.gz" HEAD research/visual_memory scripts/run_c37_autodl.sh docs/research/c37-distill
  (cd "$out" && sha256sum source.tar.gz run.json student.json summary.json case_*.json case_*.sha256 cos_*.npy > SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
  tar -czf "$archive.tmp" --exclude='*.tmp' --exclude='.ipynb_checkpoints' -C "$root" "$name"
  tar -tzf "$archive.tmp" >/dev/null
  mv "$archive.tmp" "$archive"
fi
tar -tzf "$archive" >/dev/null
sha256sum "$archive"
echo "DOWNLOAD=$archive"
