# Code

This is a research snapshot, not a packaged training framework. The modules are intentionally close to the experiment scripts that produced the results.

## Path configuration

`config.py` defines all path defaults. Override with environment variables:

| Variable | Purpose |
|---|---|
| `VLM_ROOT` | repository root |
| `VLM_MODEL_DIR` | local Qwen3-VL-2B-Instruct checkpoint |
| `VLM_DATA_DIR` | synthetic training split (`images.jsonl`, `images/`) |
| `VLM_EXTERNAL_TEST_DIR` | external benchmark data |
| `LMMS_EVAL_ROOT` | local `lmms-eval` source tree used for task utility loading |
| `VLM_IMAGE_MAX_PIXELS` | image-processor pixel cap (`1003520` or `16777216`) |

## Files

| File | Role |
|---|---|
| `config.py` | environment-driven path configuration |
| `teacher_common.py` | teacher loading, processor loading, visual taps, prompts, answer helpers |
| `visual_students.py` | construct independent student segments and load stage checkpoints |
| `compressed_visual.py` | assemble the compressed visual tower from four stage checkpoints |
| `cache_visual_stage.py` | cache teacher features and chained student inputs for one stage |
| `train_visual_cached.py` | train one student stage from cached batches |
| `train_visual_segments.py` | uncached stage training |
| `evaluate_visual_segments.py` | per-tap feature reconstruction metrics |
| `evaluate_external.py` | ChartQA (and optional OCRBench/DocVQA) |
| `evaluate_five_external.py` | AI2D, MMStar, RealWorldQA, HallusionBench (and optional MathVision) |
| `evaluate_extra_k16.py` | HRBench4K, VStarBench, MMBench, MMMU (and optional POPE) |
| `benchmark_efficiency.py` | ViT / TTFT / memory / generation throughput |
| `build_wrp_global.py` | exploratory global WRP selection, not budget-matched B3 |
| `k16_budget_design.py` | fixed-K=16 directed one-block transfer design |

The `evaluate_*` scripts import a small set of answer-extractor utilities from the local `lmms-eval` source; otherwise they are self-contained.

## Current limitation

The visual-only training code freezes the language model and DeepStack mergers. It does not implement LLM-output distillation. The synthetic data generator is not included. See `docs/PROTOCOL.md` for the exact protocol and `docs/RESULTS.md` for the current numbers.
