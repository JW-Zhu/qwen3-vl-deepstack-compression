#!/usr/bin/env bash
# Train the four visual student segments from cached teacher features.
#
# Defaults reproduce the uniform K16 baseline:
#   32K synthetic images, K=(4,4,4,4), 8 epochs/stage, base-resolution protocol.
# Override KS/RUN_DIR/CACHE_ROOT/VLM_IMAGE_MAX_PIXELS for a different allocation.
set -euo pipefail

ROOT="${VLM_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"
export VLM_ROOT="$ROOT"

RUN_DIR="${RUN_DIR:-results/k16_8ep_32k}"
CACHE_ROOT="${CACHE_ROOT:-cache/k16_32k}"
DATA_DIR="${VLM_DATA_DIR:-$ROOT/data/train_v3}"
KS="${KS:-4,4,4,4}"
EPOCHS="${EPOCHS:-8}"
MAX_PIXELS="${VLM_IMAGE_MAX_PIXELS:-1003520}"
DEVICE="${VLM_DEVICE:-cuda:0}"

mkdir -p "$RUN_DIR" "$CACHE_ROOT" logs

if [ ! -f "$DATA_DIR/images.jsonl" ]; then
  echo "missing $DATA_DIR/images.jsonl" >&2
  exit 1
fi

printf '{"data_dir":"%s","ks":"%s","stages":4,"epochs":%s,"batch_size":8,"cache":true,"micro_batch":2,"num_workers":4,"image_max_pixels":%s,"started":"%s"}\n' \
  "$DATA_DIR" "$KS" "$EPOCHS" "$MAX_PIXELS" "$(date '+%F %T')" > "$RUN_DIR/run_info.json"

export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export VLM_DATA_DIR="$DATA_DIR"
export VLM_IMAGE_MAX_PIXELS="$MAX_PIXELS"

for stage in 1 2 3 4; do
  if [ "$stage" -gt 1 ] && [ ! -f "$RUN_DIR/stage$((stage - 1))_best.pt" ]; then
    echo "missing $RUN_DIR/stage$((stage - 1))_best.pt" >&2
    exit 3
  fi

  echo "cache stage $stage at $(date '+%F %T')"
  bash scripts/run_python.sh code/cache_visual_stage.py \
    --stage "$stage" --ks "$KS" \
    --checkpoint-dir "$RUN_DIR" --cache-dir "$CACHE_ROOT" \
    --batch-size 8 --micro-batch 2 --num-workers 4 --device "$DEVICE" \
    > "logs/cache_stage${stage}.log" 2>&1

  echo "train stage $stage at $(date '+%F %T')"
  bash scripts/run_python.sh code/train_visual_cached.py \
    --stage "$stage" --epochs "$EPOCHS" --ks "$KS" \
    --cache-dir "$CACHE_ROOT" --checkpoint-dir "$RUN_DIR" \
    --num-workers 4 --select-metric merged_rel_l2 --device "$DEVICE" \
    > "logs/train_stage${stage}.log" 2>&1

  echo "finished stage $stage at $(date '+%F %T')"
  rm -rf "$CACHE_ROOT/stage${stage}"
done

echo "finished at $(date '+%F %T')"
