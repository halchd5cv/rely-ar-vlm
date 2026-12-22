#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C50_COMMIT=$(git rev-parse HEAD)
export C50_COMMIT
git diff --quiet HEAD -- research/visual_memory scripts/run_c50_autodl.sh
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
name=c50_replay_${C50_COMMIT:0:12}
src="$root/c49_pilot_3d8e120a9baa"
mkdir -p "$root"
exec 9>"$root/$name.lock"
flock -n 9 || exit 1
if [[ ! -f "$src/run.json" && -f "$src.tar.gz" ]]; then
  tar -xzf "$src.tar.gz" -C "$root" --keep-old-files
fi
[[ -f "$src/run.json" ]] || { echo "Missing C49 pilot: $src or $src.tar.gz"; exit 2; }
python -m unittest discover -s tests -p test_c50.py
python -u -m research.visual_memory.c50 "$src" "$root/$name"
tar -czf "$root/$name.tar.gz" -C "$root" "$name/run.json" "$name/blind_review.json"
sha256sum "$root/$name.tar.gz"
echo "DOWNLOAD=$root/$name.tar.gz"
