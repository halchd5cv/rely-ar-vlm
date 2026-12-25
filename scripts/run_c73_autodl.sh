#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C73_COMMIT=$(git rev-parse HEAD)
export C73_COMMIT
git diff --quiet HEAD -- research/visual_memory scripts/run_c73_autodl.sh tests/test_c73.py || exit 3
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
tag=${C73_COMMIT:0:12}
name="c73_blind_kv_phase_512_${tag}"
out="$root/$name"
mkdir -p "$root"
exec 9>"$root/$name.lock"
flock -n 9 || exit 1
if [[ ! -f "$out.tar.gz" ]]; then
  df -h "$root"
  python -m unittest discover -s tests -p test_c73.py
  python -u -m research.visual_memory.c73 "$out"
  python -B -m research.visual_memory.c73 "$out" --audit
  git archive --format=tar.gz -o "$out/source.tar.gz" HEAD research/visual_memory scripts/run_c73_autodl.sh tests/test_c73.py docs/research/c73-blind-kv-phase-512
  (cd "$out" && sha256sum source.tar.gz *.json > SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
  tar -czf "$out.tar.gz.tmp" --exclude='*.tmp' -C "$root" "$name"
  tar -tzf "$out.tar.gz.tmp" >/dev/null
  mv "$out.tar.gz.tmp" "$out.tar.gz"
fi
tar -tzf "$out.tar.gz" >/dev/null
sha256sum "$out.tar.gz"
echo "DOWNLOAD=$out.tar.gz"
