#!/usr/bin/env bash
set -euo pipefail
# C77: dual-track algorithm-gain and joint-reduction gate on frozen C76 LongVideoBench 180 manifest.
# Zero extra video download. Set SMOKE_VIDEOS=2 for engineering sanity check.
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
C77_COMMIT=$(git rev-parse HEAD)
export C77_COMMIT
git diff --quiet HEAD -- \
  research/visual_memory/c77_design.py \
  research/visual_memory/c77.py \
  research/visual_memory/c77_analyze.py \
  research/visual_memory/c76_design.py \
  research/visual_memory/c76_data.py \
  research/visual_memory/c76.py \
  research/visual_memory/eval_stc.py \
  scripts/run_c77_autodl.sh \
  tests/test_c77.py || exit 3

MANIFEST="${C77_MANIFEST:-/root/autodl-tmp/datasets/c76_longvideobench_180/manifest.jsonl}"
if [[ ! -f "$MANIFEST" ]]; then
  echo "ERROR: frozen C76 manifest not found: $MANIFEST" >&2
  exit 2
fi

SMOKE_VIDEOS="${SMOKE_VIDEOS:-0}"
root="${OUTPUT_ROOT:-/root/autodl-tmp/outputs}"
tag="${C77_COMMIT:0:12}"
if [[ "$SMOKE_VIDEOS" -gt 0 ]]; then
  name="c77_smoke_${SMOKE_VIDEOS}v_${tag}"
else
  name="c77_joint_reduction_gate_${tag}"
fi
out="$root/$name"
mkdir -p "$root"
exec 9>"$root/$name.lock"
flock -n 9 || exit 1

c76_ref="${C76_REF:-}"
if [[ -z "$c76_ref" ]]; then
  for cand in \
    "$root/c76_cross_dataset_sensitivity_a9be113ffb11.tar.gz" \
    "research/results/baselines_2026/c76_cross_dataset_sensitivity_a9be113ffb11.tar.gz"; do
    if [[ -f "$cand" ]]; then
      c76_ref="$cand"
      break
    fi
  done
fi
C76_FLAG=""
if [[ -n "$c76_ref" ]]; then
  C76_FLAG="--c76-ref $c76_ref"
fi
CONTINUE_FLAG=""
if [[ "${CONTINUE_ON_ERROR:-0}" == "1" ]]; then
  CONTINUE_FLAG="--continue-on-error"
fi
STRICT_FLAG=""
if [[ "${STRICT_C76_LOGITS:-0}" == "1" ]]; then
  STRICT_FLAG="--strict-c76-logits"
fi

if [[ ! -f "$out.tar.gz" ]]; then
  df -h "$root"
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
  python -m unittest discover -s tests -p test_c77.py -v
  # shellcheck disable=SC2086
  python -u -m research.visual_memory.c77 "$out" \
    --manifest "$MANIFEST" \
    --smoke-videos "$SMOKE_VIDEOS" \
    $CONTINUE_FLAG $C76_FLAG $STRICT_FLAG
  # shellcheck disable=SC2086
  python -B -m research.visual_memory.c77 "$out" --audit $C76_FLAG $STRICT_FLAG
  # shellcheck disable=SC2086
  python -B -m research.visual_memory.c77_analyze "$out" $C76_FLAG --out-md "$out/C77_REPORT.md"
  cp -f "$(dirname "$MANIFEST")/manifest.sha256" "$out/" 2>/dev/null || true
  cp -f "$(dirname "$MANIFEST")/manifest_meta.json" "$out/" 2>/dev/null || true
  git archive --format=tar.gz -o "$out/source.tar.gz" HEAD \
    research/visual_memory/c77_design.py research/visual_memory/c77.py research/visual_memory/c77_analyze.py \
    research/visual_memory/c76_design.py research/visual_memory/c76_data.py research/visual_memory/c76.py \
    research/visual_memory/eval_stc.py scripts/run_c77_autodl.sh tests/test_c77.py \
    docs/research/c77-joint-reduction-gate
  (cd "$out" && sha256sum source.tar.gz *.json *.md > SHA256SUMS && sha256sum -c --quiet SHA256SUMS)
  tar -czf "$out.tar.gz.tmp" --exclude='*.tmp' -C "$root" "$name"
  tar -tzf "$out.tar.gz.tmp" >/dev/null
  mv "$out.tar.gz.tmp" "$out.tar.gz"
fi
tar -tzf "$out.tar.gz" >/dev/null
sha256sum "$out.tar.gz"
echo "DOWNLOAD=$out.tar.gz"
