#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C63_COMMIT=$(git rev-parse HEAD)
export C63_COMMIT
git diff --quiet HEAD -- research/visual_memory scripts/run_c63_autodl.sh tests/test_c63.py docs/research/c63-evidence-swap || exit 3
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
data="${DATA_ROOT:-/root/autodl-tmp/datasets}"
name="c63_evidence_swap_${C63_COMMIT:0:12}"
out="$root/$name"
mkdir -p "$root" "$data"
exec 9>"$data/c58_herbench.lock"
flock -n 9 || { echo "HERBench cache is in use"; exit 1; }
python -m unittest discover -s tests -p 'test_c6[23].py'
df -h "$data"
python -u -m research.visual_memory.c63 "$out" "$@"
if [[ ${1:-} == --prepare ]]; then exit 0; fi
python -m research.visual_memory.c63 "$out" --audit
git archive --format=tar.gz -o "$out/source.tar.gz" HEAD research/visual_memory scripts/run_c63_autodl.sh tests/test_c63.py docs/research/c63-evidence-swap
(cd "$out" && sha256sum source.tar.gz *.json *.sha256 > SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
tar -czf "$out.tar.gz.tmp" -C "$root" "$name"
tar -tzf "$out.tar.gz.tmp" >/dev/null
mv "$out.tar.gz.tmp" "$out.tar.gz"
sha256sum "$out.tar.gz"
echo "DOWNLOAD=$out.tar.gz"
