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
| `compressed_visual_merger.py` | assemble a tower using trained merger states from stage checkpoints |
| `cache_visual_stage.py` | cache teacher features and chained student inputs for one stage |
| `train_visual_cached.py` | train one student stage from cached batches; `--train-merger` jointly trains its merger |
| `train_visual_segments.py` | uncached stage training |
| `evaluate_visual_segments.py` | per-tap feature reconstruction metrics |
| `evaluate_external.py` | ChartQA (and optional OCRBench/DocVQA) |
| `evaluate_five_external.py` | AI2D, MMStar, RealWorldQA, HallusionBench (and optional MathVision) |
| `evaluate_extra_k16.py` | HRBench4K, VStarBench, MMBench, MMMU (and optional POPE) |
| `evaluate_external_tm.py`, `evaluate_five_external_tm.py`, `evaluate_extra_k16_tm.py` | merger-aware evaluation entrypoints |
| `benchmark_efficiency.py` | ViT / TTFT / memory / generation throughput |
| `build_wrp_global.py` | exploratory global WRP selection, not budget-matched B3 |
| `k16_budget_design.py` | fixed-K=16 directed one-block transfer design |

The `evaluate_*` scripts import a small set of answer-extractor utilities from the local `lmms-eval` source; otherwise they are self-contained. The `*_tm.py` entrypoints differ only in loading the compressed tower through `compressed_visual_merger.py`.

## Current limitation

The visual-only training code freezes the language model. The standard allocation runs freeze the DeepStack mergers; `--train-merger` enables the separate trainable-merger ablation, which saves `merger_state_dict` in each stage checkpoint. It does not implement LLM-output distillation. The synthetic data generator is not included. See `docs/PROTOCOL.md` for the exact protocol and `docs/RESULTS.md` for the current numbers.
