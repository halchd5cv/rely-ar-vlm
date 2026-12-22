#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C56_COMMIT=$(git rev-parse HEAD)
export C56_COMMIT
git diff --quiet HEAD -- research/visual_memory scripts/run_c56_autodl.sh tests/test_c56.py || exit 3
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
mkdir -p "$root"
export PYTHONPATH="$root/.c38_av${PYTHONPATH:+:$PYTHONPATH}"
if ! python -c 'import av' 2>/dev/null; then
  python -m pip install --target "$root/.c38_av" --only-binary=:all: --no-deps av==16.0.1
fi
tag=${C56_COMMIT:0:12}
name="c56_fg_assoc_$tag"
out="$root/$name"
exec 9>"$root/$name.lock"
flock -n 9 || exit 1
if [[ ! -f "$out.tar.gz" ]]; then
  df -h "$root"
  python -m unittest discover -s tests -p test_c56.py
  python -u -m research.visual_memory.c56 "$out"
  python -B -m research.visual_memory.c56 "$out" --audit
  git archive --format=tar.gz -o "$out/source.tar.gz" HEAD research/visual_memory scripts/run_c56_autodl.sh tests/test_c56.py docs/research/c56-fg-assoc
  (cd "$out" && sha256sum source.tar.gz *.json *.sha256 > SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
  tar -czf "$out.tar.gz.tmp" --exclude='*.tmp' -C "$root" "$name"
  tar -tzf "$out.tar.gz.tmp" >/dev/null
  mv "$out.tar.gz.tmp" "$out.tar.gz"
fi
tar -tzf "$out.tar.gz" >/dev/null
sha256sum "$out.tar.gz"
echo "DOWNLOAD=$out.tar.gz"
