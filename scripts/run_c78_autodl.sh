#!/usr/bin/env bash
set -euo pipefail
# C78: Uniform-512 + Slim12 Pareto gate and standalone E2E benchmark on frozen LVB-180 manifest.
# Zero extra video download. Set SMOKE_VIDEOS=2 for engineering sanity check.
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C78_COMMIT=$(git rev-parse HEAD)
export C78_COMMIT
git diff --quiet HEAD -- \
  research/visual_memory/c78_design.py \
  research/visual_memory/c78.py \
  research/visual_memory/c78_analyze.py \
  research/visual_memory/c77_design.py \
  research/visual_memory/c77.py \
  research/visual_memory/c76_design.py \
  research/visual_memory/c76_data.py \
  research/visual_memory/c76.py \
  scripts/run_c78_autodl.sh \
  tests/test_c78.py || exit 3

MANIFEST="${C78_MANIFEST:-/root/autodl-tmp/datasets/c76_longvideobench_180/manifest.jsonl}"
if [[ ! -f "$MANIFEST" ]]; then
  echo "ERROR: frozen C76 manifest not found: $MANIFEST" >&2
  exit 2
fi

SMOKE_VIDEOS="${SMOKE_VIDEOS:-0}"
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
tag="${C78_COMMIT:0:12}"
if [[ "$SMOKE_VIDEOS" -gt 0 ]]; then
  name="c78_smoke_${SMOKE_VIDEOS}v_${tag}"
  E2E_VIDEOS="${E2E_VIDEOS:-1}"
  E2E_ROUNDS="${E2E_ROUNDS:-1}"
else
  name="c78_uniform_slim_pareto_${tag}"
  E2E_VIDEOS="${E2E_VIDEOS:-4}"
  E2E_ROUNDS="${E2E_ROUNDS:-3}"
fi
out="$root/$name"
mkdir -p "$root"
exec 9>"$root/$name.lock"
flock -n 9 || exit 1

c77_ref="${C77_REF:-}"
if [[ -z "$c77_ref" ]]; then
  for cand in \
    "$root/c77_joint_reduction_gate_474328399399.tar.gz" \
    "research/results/baselines_2026/c77_joint_reduction_gate_474328399399.tar.gz"; do
    if [[ -f "$cand" ]]; then
      c77_ref="$cand"
      break
    fi
  done
fi
C77_FLAG=""
if [[ -n "$c77_ref" ]]; then
  C77_FLAG="--c77-ref $c77_ref"
fi
CONTINUE_FLAG=""
if [[ "${CONTINUE_ON_ERROR:-0}" == "1" ]]; then
  CONTINUE_FLAG="--continue-on-error"
fi
STRICT_FLAG=""
if [[ "${STRICT_C77_LOGITS:-0}" == "1" ]]; then
  STRICT_FLAG="--strict-c77-logits"
fi

if [[ ! -f "$out.tar.gz" ]]; then
  df -h "$root"
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
  python -m unittest discover -s tests -p test_c78.py -v
  # shellcheck disable=SC2086
  python -u -m research.visual_memory.c78 "$out" \
    --manifest "$MANIFEST" \
    --smoke-videos "$SMOKE_VIDEOS" \
    --e2e-videos "$E2E_VIDEOS" \
    --e2e-rounds "$E2E_ROUNDS" \
    $CONTINUE_FLAG $C77_FLAG $STRICT_FLAG
  # shellcheck disable=SC2086
  python -B -m research.visual_memory.c78 "$out" --audit $C77_FLAG $STRICT_FLAG
  python -B -m research.visual_memory.c78_analyze "$out" --out-md "$out/C78_REPORT.md"
  cp -f "$(dirname "$MANIFEST")/manifest.sha256" "$out/" 2>/dev/null || true
  cp -f "$(dirname "$MANIFEST")/manifest_meta.json" "$out/" 2>/dev/null || true
  git archive --format=tar.gz -o "$out/source.tar.gz" HEAD \
    research/visual_memory/c78_design.py research/visual_memory/c78.py research/visual_memory/c78_analyze.py \
    research/visual_memory/c77_design.py research/visual_memory/c77.py \
    research/visual_memory/c76_design.py research/visual_memory/c76_data.py research/visual_memory/c76.py \
    scripts/run_c78_autodl.sh tests/test_c78.py docs/research/c78-uniform-slim-pareto
  (cd "$out" && sha256sum source.tar.gz *.json *.md > SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
  tar -czf "$out.tar.gz.tmp" --exclude='*.tmp' -C "$root" "$name"
  tar -tzf "$out.tar.gz.tmp" >/dev/null
  mv "$out.tar.gz.tmp" "$out.tar.gz"
fi
tar -tzf "$out.tar.gz" >/dev/null
sha256sum "$out.tar.gz"
echo "DOWNLOAD=$out.tar.gz"
