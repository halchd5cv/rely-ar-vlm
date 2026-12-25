#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C75_COMMIT=$(git rev-parse HEAD)
export C75_COMMIT
git diff --quiet HEAD -- research/visual_memory scripts/run_c75_autodl.sh tests/test_c75.py || exit 3
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
tag=${C75_COMMIT:0:12}
name="c75_kv_layer_sensitivity_${tag}"
out="$root/$name"
mkdir -p "$root"
exec 9>"$root/$name.lock"
flock -n 9 || exit 1
ref_path="${C75_REF:-}"
if [[ -z "$ref_path" ]]; then
  for cand in \
    "$root/c74_kv_layer_allocation_fd648d2b807f.tar.gz" \
    "research/results/baselines_2026/c74_kv_layer_allocation_fd648d2b807f.tar.gz" \
    "$root/c73_blind_kv_phase_512_b65f8d4d420f.tar.gz" \
    "research/results/baselines_2026/c73_blind_kv_phase_512_b65f8d4d420f.tar.gz"; do
    if [[ -f "$cand" ]]; then
      ref_path="$cand"
      break
    fi
  done
fi
if [[ ! -f "$out.tar.gz" ]]; then
  df -h "$root"
  python -m unittest discover -s tests -p test_c75.py
  python -u -m research.visual_memory.c75 "$out"
  if [[ -n "$ref_path" ]]; then
    python -B -m research.visual_memory.c75 "$out" --audit --compare-ref "$ref_path"
  else
    echo "WARN: C74/C73 archive not found; running --audit without --compare-ref" >&2
    python -B -m research.visual_memory.c75 "$out" --audit
  fi
  git archive --format=tar.gz -o "$out/source.tar.gz" HEAD research/visual_memory scripts/run_c75_autodl.sh tests/test_c75.py docs/research/c75-kv-layer-sensitivity
  (cd "$out" && sha256sum source.tar.gz *.json > SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
  tar -czf "$out.tar.gz.tmp" --exclude='*.tmp' -C "$root" "$name"
  tar -tzf "$out.tar.gz.tmp" >/dev/null
  mv "$out.tar.gz.tmp" "$out.tar.gz"
fi
tar -tzf "$out.tar.gz" >/dev/null
sha256sum "$out.tar.gz"
echo "DOWNLOAD=$out.tar.gz"
