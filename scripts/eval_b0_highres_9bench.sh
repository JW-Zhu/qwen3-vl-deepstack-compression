#!/usr/bin/env bash
# B0 high-resolution reference: max_pixels=16,777,216 (matches the model's
# preprocessor config).  This is the protocol used for the resolution audit.
set -euo pipefail

MODE=teacher \
OUT="${OUT:-results/eval/b0_16mp}" \
VLM_IMAGE_MAX_PIXELS="${VLM_IMAGE_MAX_PIXELS:-16777216}" \
  bash "$(dirname "$0")/eval_9bench.sh"
