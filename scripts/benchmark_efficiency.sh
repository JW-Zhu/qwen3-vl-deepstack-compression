#!/usr/bin/env bash
# Latency / memory benchmark.  Defaults to the base-resolution protocol.
set -euo pipefail

ROOT="${VLM_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"
export VLM_ROOT="$ROOT"

OUT="${OUT:-results/efficiency/k16_1mp_cap}"
MAX_PIXELS="${VLM_IMAGE_MAX_PIXELS:-1003520}"
SIZES="${SIZES:-448x448,1024x1024,2048x1152,3840x2160}"
CKPT="${CKPT:-results/k16_8ep_32k}"
DEVICE="${VLM_DEVICE:-cuda:0}"

mkdir -p "$OUT" logs
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export VLM_IMAGE_MAX_PIXELS="$MAX_PIXELS"
export VLM_DATA_DIR="${VLM_DATA_DIR:-$ROOT/data/train_v3}"

bash scripts/run_python.sh code/benchmark_efficiency.py \
  --mode teacher --sizes "$SIZES" --out "$OUT/b0_teacher.json" --device "$DEVICE" \
  > "logs/efficiency_b0.log" 2>&1

bash scripts/run_python.sh code/benchmark_efficiency.py \
  --mode compressed --checkpoint-dir "$CKPT" --ks "${KS:-4,4,4,4}" \
  --sizes "$SIZES" --out "$OUT/k16.json" --device "$DEVICE" \
  > "logs/efficiency_k16.log" 2>&1

echo "efficiency benchmark finished at $(date '+%F %T')"
