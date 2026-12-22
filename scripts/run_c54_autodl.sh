#!/usr/bin/env bash
set -euo pipefail
echo "ERROR: C54 is halted (reused 21-video test set / proxy inversion / no net gain over tde65_single)." >&2
echo "Use C55 external validation instead: bash scripts/run_c55_autodl.sh" >&2
exit 1
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C54_COMMIT=$(git rev-parse HEAD)
export C54_COMMIT
git diff --quiet HEAD -- research/visual_memory scripts/run_c54_autodl.sh
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
name=c54_rank_${C54_COMMIT:0:12}
src="$root/c53_mlp_3595253d2e2c"
mkdir -p "$root"
exec 9>"$root/$name.lock"
flock -n 9 || exit 1
if [[ ! -f "$src/run.json" && -f "$src.tar.gz" ]]; then
  tar -xzf "$src.tar.gz" -C "$root" --keep-old-files
fi
[[ -f "$src/run.json" ]] || { echo "Missing C53 output: $src"; exit 2; }
python -u -m research.visual_memory.c54 "$src" "$root/$name"
tar -czf "$root/$name.tar.gz.tmp" -C "$root" "$name"
mv "$root/$name.tar.gz.tmp" "$root/$name.tar.gz"
sha256sum "$root/$name.tar.gz"
echo "DOWNLOAD=$root/$name.tar.gz"
