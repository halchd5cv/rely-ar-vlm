#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C71_COMMIT=$(git rev-parse HEAD)
export C71_COMMIT
git diff --quiet HEAD -- research/visual_memory scripts/run_c71_autodl.sh tests/test_c71.py || exit 3
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
tag=${C71_COMMIT:0:12}
name="c71_phase_transition_scan_${tag}"
out="$root/$name"
mkdir -p "$root"
exec 9>"$root/$name.lock"
flock -n 9 || exit 1
if [[ ! -f "$out.tar.gz" ]]; then
  df -h "$root"
  python -m unittest discover -s tests -p test_c71.py
  python -u -m research.visual_memory.c71 "$out"
  python -B -m research.visual_memory.c71 "$out" --audit
  git archive --format=tar.gz -o "$out/source.tar.gz" HEAD research/visual_memory scripts/run_c71_autodl.sh tests/test_c71.py docs/research/c71-phase-transition-scan
  (cd "$out" && sha256sum source.tar.gz *.json > SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
  tar -czf "$out.tar.gz.tmp" --exclude='*.tmp' -C "$root" "$name"
  tar -tzf "$out.tar.gz.tmp" >/dev/null
  mv "$out.tar.gz.tmp" "$out.tar.gz"
fi
tar -tzf "$out.tar.gz" >/dev/null
sha256sum "$out.tar.gz"
echo "DOWNLOAD=$out.tar.gz"
