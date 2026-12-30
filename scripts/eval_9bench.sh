#!/usr/bin/env bash
# Evaluate either the teacher B0 or a compressed visual tower on the 9-item set.
#
# Usage:
#   MODE=compressed CKPT=results/k16_8ep_32k OUT=results/eval/k16_1mp \
#     VLM_IMAGE_MAX_PIXELS=1003520 bash scripts/eval_9bench.sh
#
# OCRBench and POPE are intentionally excluded from the main set.
set -euo pipefail

ROOT="${VLM_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"
export VLM_ROOT="$ROOT"

MODE="${MODE:-compressed}"
OUT="${OUT:-results/eval/${MODE}_9bench}"
MAX_PIXELS="${VLM_IMAGE_MAX_PIXELS:-1003520}"
DEVICE="${VLM_DEVICE:-cuda:0}"
KS="${KS:-4,4,4,4}"
CKPT="${CKPT:-results/k16_8ep_32k}"

mkdir -p "$OUT" logs
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export VLM_DATA_DIR="${VLM_DATA_DIR:-$ROOT/data/train_v3}"
export VLM_IMAGE_MAX_PIXELS="$MAX_PIXELS"
export VLM_EXTERNAL_TEST_DIR="${VLM_EXTERNAL_TEST_DIR:-$ROOT/data/external_test}"
export LMMS_EVAL_ROOT="${LMMS_EVAL_ROOT:-$ROOT/vendor/lmms-eval-main}"

COMPRESSED_ARGS=()
if [ "$MODE" = "compressed" ]; then
  COMPRESSED_ARGS=(--checkpoint-dir "$CKPT" --ks "$KS")
fi

echo "ChartQA $(date '+%F %T')"
bash scripts/run_python.sh code/evaluate_external.py \
  --mode "$MODE" --datasets chartqa --out-dir "$OUT" --device "$DEVICE" \
  "${COMPRESSED_ARGS[@]}" > "logs/eval_chartqa_${MODE}.log" 2>&1

echo "AI2D / MMStar / RealWorldQA / HallusionBench $(date '+%F %T')"
bash scripts/run_python.sh code/evaluate_five_external.py \
  --mode "$MODE" --datasets ai2d,mmstar,realworldqa,hallusionbench \
  --out-dir "$OUT" --device "$DEVICE" \
  "${COMPRESSED_ARGS[@]}" > "logs/eval_four_${MODE}.log" 2>&1

echo "HRBench4K / VStar / MMBench / MMMU $(date '+%F %T')"
bash scripts/run_python.sh code/evaluate_extra_k16.py \
  --mode "$MODE" --datasets hrbench4k,vstar,mmbench,mmmu \
  --out-dir "$OUT" --device "$DEVICE" \
  "${COMPRESSED_ARGS[@]}" > "logs/eval_extra_${MODE}.log" 2>&1

echo "9-benchmark evaluation finished at $(date '+%F %T')"
