#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C74_COMMIT=$(git rev-parse HEAD)
export C74_COMMIT
git diff --quiet HEAD -- research/visual_memory scripts/run_c74_autodl.sh tests/test_c74.py || exit 3
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
tag=${C74_COMMIT:0:12}
name="c74_kv_layer_allocation_${tag}"
out="$root/$name"
mkdir -p "$root"
exec 9>"$root/$name.lock"
flock -n 9 || exit 1
c73_ref="${C73_REF:-}"
if [[ -z "$c73_ref" ]]; then
  if [[ -f "$root/c73_blind_kv_phase_512_b65f8d4d420f.tar.gz" ]]; then
    c73_ref="$root/c73_blind_kv_phase_512_b65f8d4d420f.tar.gz"
  elif [[ -f "research/results/baselines_2026/c73_blind_kv_phase_512_b65f8d4d420f.tar.gz" ]]; then
    c73_ref="research/results/baselines_2026/c73_blind_kv_phase_512_b65f8d4d420f.tar.gz"
  fi
fi
if [[ ! -f "$out.tar.gz" ]]; then
  df -h "$root"
  python -m unittest discover -s tests -p test_c74.py
  python -u -m research.visual_memory.c74 "$out"
  if [[ -n "$c73_ref" ]]; then
    python -B -m research.visual_memory.c74 "$out" --audit --compare-c73 "$c73_ref"
  else
    echo "WARN: C73 archive not found; running --audit without --compare-c73" >&2
    python -B -m research.visual_memory.c74 "$out" --audit
  fi
  git archive --format=tar.gz -o "$out/source.tar.gz" HEAD research/visual_memory scripts/run_c74_autodl.sh tests/test_c74.py docs/research/c74-kv-layer-allocation
  (cd "$out" && sha256sum source.tar.gz *.json > SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
  tar -czf "$out.tar.gz.tmp" --exclude='*.tmp' -C "$root" "$name"
  tar -tzf "$out.tar.gz.tmp" >/dev/null
  mv "$out.tar.gz.tmp" "$out.tar.gz"
fi
tar -tzf "$out.tar.gz" >/dev/null
sha256sum "$out.tar.gz"
echo "DOWNLOAD=$out.tar.gz"
