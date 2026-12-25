#!/usr/bin/env bash
set -euo pipefail
# C76 Phase 2/3: GPU evaluation script (smoke test or formal 180-video run).
# Defaults to formal run on frozen manifest; set SMOKE_VIDEOS=2 for engineering sanity check.
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C76_COMMIT=$(git rev-parse HEAD)
export C76_COMMIT
git diff --quiet HEAD -- research/visual_memory scripts/run_c76_autodl.sh scripts/prepare_c76_data_autodl.sh tests/test_c76.py || exit 3

MANIFEST="${C76_MANIFEST:-/root/autodl-tmp/datasets/c76_longvideobench_180/manifest.jsonl}"
if [[ ! -f "$MANIFEST" ]]; then
  echo "ERROR: frozen manifest not found: $MANIFEST (run scripts/prepare_c76_data_autodl.sh first on CPU)" >&2
  exit 2
fi

SMOKE_VIDEOS="${SMOKE_VIDEOS:-0}"
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
tag="${C76_COMMIT:0:12}"
if [[ "$SMOKE_VIDEOS" -gt 0 ]]; then
  name="c76_smoke_${SMOKE_VIDEOS}v_${tag}"
else
  name="c76_cross_dataset_sensitivity_${tag}"
fi
out="$root/$name"
mkdir -p "$root"
exec 9>"$root/$name.lock"
flock -n 9 || exit 1

c75_ref="${C75_REF:-}"
if [[ -z "$c75_ref" ]]; then
  for cand in \
    "$root/c75_kv_layer_sensitivity_bb5f7dc3a03e.tar.gz" \
    "research/results/baselines_2026/c75_kv_layer_sensitivity_bb5f7dc3a03e.tar.gz"; do
    if [[ -f "$cand" ]]; then
      c75_ref="$cand"
      break
    fi
  done
fi
C75_FLAG=""
if [[ -n "$c75_ref" ]]; then
  C75_FLAG="--c75-ref $c75_ref"
fi
CONTINUE_FLAG=""
if [[ "${CONTINUE_ON_ERROR:-0}" == "1" ]]; then
  CONTINUE_FLAG="--continue-on-error"
fi

if [[ ! -f "$out.tar.gz" ]]; then
  df -h "$root"
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
  python -m unittest discover -s tests -p test_c76.py -v
  # shellcheck disable=SC2086
  python -u -m research.visual_memory.c76 "$out" \
    --manifest "$MANIFEST" \
    --smoke-videos "$SMOKE_VIDEOS" \
    $CONTINUE_FLAG $C75_FLAG
  # shellcheck disable=SC2086
  python -B -m research.visual_memory.c76 "$out" --audit $C75_FLAG
  # shellcheck disable=SC2086
  python -B -m research.visual_memory.c76_analyze "$out" $C75_FLAG --out-md "$out/C76_REPORT.md"
  cp -f "$(dirname "$MANIFEST")/manifest.sha256" "$out/" 2>/dev/null || true
  cp -f "$(dirname "$MANIFEST")/manifest_meta.json" "$out/" 2>/dev/null || true
  git archive --format=tar.gz -o "$out/source.tar.gz" HEAD \
    research/visual_memory scripts/prepare_c76_data_autodl.sh scripts/run_c76_autodl.sh \
    tests/test_c76.py docs/research/c76-cross-dataset-sensitivity
  (cd "$out" && sha256sum source.tar.gz *.json *.md > SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
  tar -czf "$out.tar.gz.tmp" --exclude='*.tmp' -C "$root" "$name"
  tar -tzf "$out.tar.gz.tmp" >/dev/null
  mv "$out.tar.gz.tmp" "$out.tar.gz"
fi
tar -tzf "$out.tar.gz" >/dev/null
sha256sum "$out.tar.gz"
echo "DOWNLOAD=$out.tar.gz"
