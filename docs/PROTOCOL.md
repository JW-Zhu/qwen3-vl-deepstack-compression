# Protocol

This document defines the current authoritative protocol for the visual-depth compression experiments in this repository. It supersedes older internal notes that mixed 1MP and 16MP results.

## 1. Model and architecture

| Component | Value |
|---|---|
| Base model | Qwen3-VL-2B-Instruct |
| Vision depth | 24 blocks |
| Vision hidden size | 1024 |
| Vision patch size | 16 |
| DeepStack endpoints | after blocks 6, 12, 18 and 24 |
| DeepStack mergers | 4; frozen during current student training |
| LLM depth | 28 layers |
| LLM hidden size | 2048 |
| LLM FFN intermediate size | 6144 |

The vision tower is divided into four 6-block teacher stages:

- `G1`: blocks `0..5`, teacher target after block 6
- `G2`: blocks `6..11`, teacher target after block 12
- `G3`: blocks `12..17`, teacher target after block 18
- `G4`: blocks `18..23`, final visual target after block 24

For a stage with budget `k`, the student has `k` independent blocks initialized from the first `k` teacher blocks in that stage. The student is trained on both the raw hidden state before the merger and the merged output. The merger itself is frozen. The four stage budgets must satisfy `sum(k) = 16` in the current K16 setting.

This is **not** an LLM-level distillation protocol. The language model, patch embedding, non-student components and DeepStack mergers are frozen. Each student segment's attention and MLP weights are trained. DeepStack features at each endpoint are trained locally. An LLM-output/CE alignment stage is future work.

## 2. Synthetic training data

The training corpus is programmatically generated and does not use external task data.

| Property | Value |
|---|---|
| Images | 32,000 |
| Train / validation | 28,992 / 3,008 |
| Families | text, chart, document, science, diagram, scene3d, spatial, natural |
| Family totals | text 5,000; chart 5,500; document 4,500; science 3,000; diagram 3,500; scene3d 4,000; spatial 2,500; natural 4,000 |
| Images with max dimension ≥ 1500 px | 1,000 |
| Programmatic QA pairs | 112,000 across 28,000 images |

Current visual training consumes only the images, not the QA text. The data generator itself is not included in this snapshot; see [data/README.md](../data/README.md).

## 3. Training recipe

The uniform K16 baseline uses:

| Setting | Value |
|---|---|
| Stage budgets | `(4,4,4,4)` |
| Epochs per stage | 8 |
| Batch size | 8 |
| Cached micro-batch | 2 |
| Optimizer | AdamW, `lr=1e-4`, betas `(0.9, 0.95)`, weight decay `0.01` |
| Schedule | 5% linear warmup, cosine to 5% of peak |
| Gradient clipping | 1.0 |
| Raw feature weight | 0.5 |
| Scale-loss weight | 0.1 |
| Student init | first `k` teacher blocks per stage |
| Checkpoint selection | lowest validation `merged_rel_l2` |
| Seed | 20261228 |

Teacher targets are cached for one stage at a time. After stage `g` is trained, its best checkpoint is used to produce the input for stage `g+1`; the cache for stage `g` can then be removed. This is a staged student-input curriculum, not a single end-to-end forward pass through all students.

The 16MP allocation runs use `cache_micro_batch=1`. In the standard allocation runs the four DeepStack mergers are frozen. The separate trainable-merger variant passes `--train-merger`; each stage's merger is deep-copied to FP32, optimized jointly with the student blocks, and saved in the stage checkpoint as `merger_state_dict` without modifying the teacher merger.

## 4. Image resolution protocols

The Qwen2VL image processor used by the checkpoint was observed to overwrite the requested `max_pixels` with `1,003,520`. This affected both training and evaluation.

Two explicit protocols are used from now on:

| Protocol | `VLM_IMAGE_MAX_PIXELS` | Use |
|---|---:|---|
| Base-1MP | `1003520` | Historical uniform K16 baseline and 1MP comparisons |
| HR-16MP | `16777216` | Final resolution audit and 16MP fixed-K allocation study |

The model's preprocessor config advertises a longest edge of 16,777,216 pixels. At 16MP, a 2048×1152 input produces grid `[1,72,128]`; a 3840×2160 input produces grid `[1,136,240]`. At the 1MP cap, both produce `[1,46,82]`.

Historical 1MP results were produced with the effective processor cap. The canonical scripts now set `VLM_IMAGE_MAX_PIXELS=1003520` explicitly for the Base-1MP protocol and `16777216` explicitly for the HR-16MP protocol. Never compare a Base-1MP model with an HR-16MP reference without labelling the mismatch.

### 4.1 Final high-resolution training protocol

The final HR-16MP protocol is locked to the 31,550-image high-resolution subset: it keeps the 500 2K images and 50 of the 500 4K images (stratified 15/10/10/10/5 across the dense-text/table/chart/objects/diagram subtypes; seed 20261230). It uses 28,542 training images and the same 3,008 validation images. The selected 4K IDs are recorded in `../results/configs/hr50_selection.json`.

The protocol uses the 8-epoch/stage student recipe with `batch_size=8`, `cache_micro_batch=1`, and `VLM_IMAGE_MAX_PIXELS=16777216`. Six frozen-merger K16 allocations have been evaluated under this protocol: uniform `(4,4,4,4)`, `(6,6,3,1)`, `(6,5,4,1)`, `(5,4,4,3)`, `(6,6,2,2)` and `(1,3,6,6)`. All use `init_mode=first`. Results are in [RESULTS.md](RESULTS.md) and `../results/summary/16mp_allocation_comparison.md`.

### 4.2 Trainable-merger variant

The trainable-merger variant is a separate interface ablation. It uses the same data, budgets and first-k initialization, but unfreezes all four stage mergers and trains them jointly with the student segments. Each stage checkpoint stores both the student `state_dict` and `merger_state_dict`. Evaluation entrypoints `evaluate_*_tm.py` assemble the compressed tower through `code/compressed_visual_merger.py`, which loads the trained merger for each stage. The `(6,6,3,1)` trainable-merger run is complete; the uniform `(4,4,4,4)` trainable-merger control was still being evaluated when this protocol note was written.

## 5. Evaluation set and metrics

The main set contains 9 benchmarks. OCRBench and POPE were excluded by project decision and are not part of the main table.

| Benchmark | Metric key | Metric | Max new tokens |
|---|---|---|---:|
| ChartQA | `score` | normalized exact/relaxed score × 100 | 32 |
| AI2D_TEST | `accuracy_percent` | accuracy | 16 |
| MMStar | `accuracy_percent` | accuracy | 16 |
| RealWorldQA | `accuracy_percent` | accuracy | 16 |
| HallusionBench | `Avg` | mean of `aAcc`, `qAcc`, `fAcc` | 128 |
| MMBench_DEV_EN_V11 | `accuracy_percent` | accuracy | 16 |
| HRBench4K | `accuracy_percent` | accuracy | 16 |
| VStarBench | `accuracy_percent` | accuracy | 16 |
| MMMU_DEV_VAL | `accuracy_percent` | accuracy | 64 |

Prompts, answer extraction and scoring follow the local `lmms-eval`/VLMEvalKit implementations used by the evaluator scripts. The values here are local-harness values, not official leaderboard submissions. MMBench reported 134/4,876 generations hitting the token limit.

For each benchmark, retention is:

```text
retention = 100 * K16_score / B0_score
```

The reported macro retention is the **mean of the nine per-benchmark retention percentages**, not the ratio of the two macro benchmark scores.

## 6. Efficiency protocol

Efficiency measurements use:

- one NVIDIA A800-SXM4-40GB;
- CUDA 0, fp16, SDPA;
- batch size 1, one fixed synthetic image and one fixed prompt;
- ViT timing excludes the image processor; TTFT includes prefill and the first generated token;
- 10 ViT repeats, 5 TTFT repeats, 3 generation repeats, 64 generated tokens.

Because the efficiency run used the 1MP-capped processor, the nominal 2048×1152 and 3840×2160 rows are effective 1MP inputs (grid `[1,46,82]`). They are not true 2K/4K measurements. There is no true high-resolution efficiency measurement yet.

## 7. What is excluded or withdrawn

- **OCRBench and POPE:** excluded from the 9-item main set. Older runs containing them are not part of the main comparison.
- **WRP-global `(6,6,3,1)`:** an exploratory weight-only global pruning run. It is not budget-matched to `(4,4,4,4)` and is not the B3 baseline. Raw metrics are archived under `results/metrics/wrp_global_6_6_3_1/`.
- **Earlier K16, 30K/4-epoch run:** superseded by the 32K/8-epoch run.
- **B4:** not run. Under the original wording it duplicated the current uniform K16 setting; it needs a different training target or interface treatment to be an independent baseline.
- **Side FFN expertization study:** parked and not part of this repository.
