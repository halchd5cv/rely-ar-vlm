#!/usr/bin/env bash
# Run inside the C79 release or in a checkout. Never downloads videos or weights.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1

if [[ -f C79_RELEASE ]]; then
  sha256sum -c --quiet C79_SHA256SUMS
  C79_COMMIT=$(cat C79_RELEASE)
else
  git diff --quiet HEAD -- research/visual_memory scripts/run_c79_autodl.sh tests/test_c79.py \
    tests/test_post78_evidence.py docs/research/post78-evidence/{coverage,spread}.json
  C79_COMMIT=$(git rev-parse HEAD)
fi
export C79_COMMIT
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
if [[ ! -f research/results/baselines_2026/c78_uniform_slim_pareto_c47daf4d8239.tar.gz ]]; then
  export C79_REFERENCE_DIR="${C79_REFERENCE_DIR:-$root}"
fi
manifest="${C79_MANIFEST:-/root/autodl-tmp/datasets/c76_longvideobench_180/manifest.jsonl}"
smoke="${SMOKE_VIDEOS:-2}"
[[ "$smoke" =~ ^(0|[1-9][0-9]*)$ && "$smoke" -lt 180 ]] || exit 2
name="c79_evidence_${C79_COMMIT:0:12}"
if [[ "$smoke" -gt 0 ]]; then name="c79_smoke_${smoke}v_${C79_COMMIT:0:12}"; fi
out="$root/$name"
mkdir -p "$root"
exec 9>"$out.lock"
flock -n 9 || exit 1
if [[ ! -f "$out.tar.gz" ]]; then
  [[ -f "$manifest" ]] || { echo "Missing C76 manifest: $manifest" >&2; exit 2; }
  python -B -m unittest discover -s tests -p test_post78_evidence.py
  python -B -m unittest discover -s tests -p test_c79.py
  python -B -u -m research.visual_memory.c79 "$out" --manifest "$manifest" --smoke-videos "$smoke"
  python -B -m research.visual_memory.c79 "$out" --audit
  tar -czf "$out/source.tar.gz" research/visual_memory/*.py \
    research/visual_memory/{c34_targets,c37_transfer,c38_mlvu}.json scripts/run_c79_autodl.sh \
    tests/test_c79.py tests/test_post78_evidence.py docs/research/post78-evidence/{coverage,spread}.json
  (cd "$out" && sha256sum source.tar.gz *.json > SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
  tar -czf "$out.tar.gz.tmp" -C "$root" "$name"
  python -B -m research.visual_memory.c79 "$out.tar.gz.tmp" --audit
  mv "$out.tar.gz.tmp" "$out.tar.gz"
else
  python -B -m research.visual_memory.c79 "$out.tar.gz" --audit
fi
sha256sum "$out.tar.gz"
echo "DOWNLOAD=$out.tar.gz"
