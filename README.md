# Qwen3-VL DeepStack Visual Depth Compression

Research code and experiment notes for **visual-tower depth compression that preserves the four DeepStack interfaces of Qwen3-VL**. The project asks whether a 24-block visual tower can be reduced to 16 blocks while keeping the intermediate visual features used by DeepStack, and whether depth budgets should be allocated non-uniformly across the four DeepStack stages.

The training corpus is programmatically generated: no external instruction-tuning or task-training images are used.

> **Status: research preview, 2026-12-30.** The mainline is in progress; this snapshot documents the protocol, the current intermediate results, a resolution-protocol defect, and the next fixed-K=16 study.

## Current findings

- **Training data:** 32,000 synthetic images (28,992 train / 3,008 validation) across 8 visual families, plus 112,000 programmatically generated question-answer pairs. The current visual-only distillation consumes the images; the QA pipeline is not used for LLM-level alignment in this snapshot.
- **Model:** Qwen3-VL-2B-Instruct. Vision tower depth 24, hidden size 1024, four DeepStack stages of 6 blocks; LLM hidden size 2048 and FFN intermediate size 6144.
- **Baseline:** uniform K16, `K=(4,4,4,4)`, 8 epochs per stage, four stages.
- **Result:** **75.1% macro retention** on the 9-benchmark main set at the base-resolution (1MP) protocol. This is an intermediate negative result that motivates the tap-budget study.
- **Resolution audit:** the same B0 teacher at 16MP gains **+12.75** on HRBench4K and **+7.33** on VStarBench over the 1MP protocol. The cause was a hidden image-processor cap at 1,003,520 pixels. A 16MP uniform K16 run is in progress (500 2K + 50 4K images; 28,542 train / 3,008 validation images); no 16MP K16 result exists yet.
- **Efficiency:** measured under the capped protocol, ViT time is reduced by ~22–28% (B0/K16 speedup 1.29–1.39×) and end-to-end TTFT is 4–9% lower; decode throughput is unchanged. The nominal 2K/4K efficiency rows are not true 2K/4K rows because of the same cap.
- **Withdrawn exploratory run:** a global weight-only WRP selection with `K=(6,6,3,1)` is archived for transparency. It is **not** the budget-matched B3 baseline and must not be used as one.

Full tables: [docs/RESULTS.md](docs/RESULTS.md). The fixed-K study design is in [docs/K16_TAP_BUDGET_PLAN.md](docs/K16_TAP_BUDGET_PLAN.md).

## Method sketch

The visual tower is split into four 6-block teacher stages. A student stage with `k_g` blocks is initialized from the first `k_g` teacher blocks, trained to match both the raw and merged teacher features at that stage's DeepStack endpoint, and evaluated with the original mergers frozen. The four mergers are not retrained.

```mermaid
flowchart LR
  I[image] --> P[patch embed]
  P --> G1["G1: teacher blocks 0-5<br/>teacher tap after 6"]
  G1 --> M1[merger 1] --> L1[LLM prefix]
  G1 --> G2["G2: teacher blocks 6-11<br/>teacher tap after 12"]
  G2 --> M2[merger 2] --> L2[LLM]
  G2 --> G3["G3: teacher blocks 12-17<br/>teacher tap after 18"]
  G3 --> M3[merger 3] --> L3[LLM]
  G3 --> G4["G4: teacher blocks 18-23<br/>final visual output"]
  G4 --> M4[merger 4] --> L4[LLM]
  G1 -. "student: k1 blocks" .-> M1
  G2 -. "student: k2 blocks" .-> M2
  G3 -. "student: k3 blocks" .-> M3
  G4 -. "student: k4 blocks" .-> M4
```

Only the four student segments are optimized (including the attention and MLP inside those blocks); the LLM, DeepStack mergers, patch embedding and all other components remain frozen in the current snapshot. There is no LLM-output-level distillation yet.

## Next study: fixed K=16 tap-budget allocation

The planned study moves one block at a time between DeepStack stages while holding total `K=16`. The primary design is the uniform allocation plus all 12 directed one-block transfers, for 13 valid allocations. The design is implemented and unit-tested in [`code/k16_budget_design.py`](code/k16_budget_design.py).

The main question is:

> Which DeepStack exit is sensitive to losing depth, and does a non-uniform allocation yield a better high-resolution / general-understanding Pareto point than `(4,4,4,4)`?

The plan separates the **base-resolution protocol (1MP)** from the **high-resolution protocol (16MP)** and requires a resolution and training-feasibility gate before the allocation sweep. See [docs/K16_TAP_BUDGET_PLAN.md](docs/K16_TAP_BUDGET_PLAN.md).

## Repository layout

```text
code/        training, student segments, evaluation, efficiency, design utilities
scripts/     launch scripts with environment-configurable paths
docs/        protocol, results, experiment log, fixed-K study plan
results/     selected metric JSONs and unified summaries
tests/       CPU unit tests for the fixed-K design
data/        data-layout notes; datasets and model weights are not included
```

## Quickstart

The code expects the local Qwen3-VL-2B-Instruct checkpoint, the synthetic `train_v3` layout, and the external benchmark harness. They are not redistributed here.

```bash
export VLM_ROOT=/path/to/qwen3-vl-deepstack-compression
export VLM_MODEL_DIR=/path/to/Qwen3-VL-2B-Instruct
export VLM_DATA_DIR=/path/to/train_v3
export VLM_EXTERNAL_TEST_DIR=/path/to/external_test
export LMMS_EVAL_ROOT=/path/to/lmms-eval-main

# CPU-only checks
python -m unittest discover -s tests -v
python code/k16_budget_design.py

# Train the uniform K16 baseline on the base-resolution protocol
KS=4,4,4,4 RUN_DIR=results/k16_8ep_32k CACHE_ROOT=cache/k16_32k \
  bash scripts/train_k16_8ep_32k.sh

# Evaluate the 9-benchmark main set
MODE=compressed CKPT=results/k16_8ep_32k OUT=results/eval/k16_1mp \
  VLM_IMAGE_MAX_PIXELS=1003520 bash scripts/eval_9bench.sh
```

For the high-resolution reference:

```bash
MODE=teacher OUT=results/eval/b0_16mp VLM_IMAGE_MAX_PIXELS=16777216 \
  bash scripts/eval_9bench.sh
```

The current scripts require `lmms-eval` scoring files under `LMMS_EVAL_ROOT` and the benchmark TSVs/parquet files under `VLM_EXTERNAL_TEST_DIR`; see [docs/PROTOCOL.md](docs/PROTOCOL.md) and [data/README.md](data/README.md).

## Known limitations

- Uniform K16 has 75.1% macro retention at 1MP and is not a competitive compressed model yet.
- The 16MP K16 run is in progress; there is no 16MP K16-vs-B0 result yet.
- The current method has not been isolated from the student-replacement and supervised-reconstruction components; the interface-preservation contribution still needs an ablation.
- The 32K synthetic generator and the 112K QA generator are not part of this public snapshot. The numbers are reproducible only with the original data assets.
- The WRP-global run and the earlier 30K/4-epoch K16 run are historical/exploratory and are not part of the main comparison.
- The evaluation numbers come from the local evaluation harness, not official leaderboards.

## License

Code is released under the MIT License. Datasets, model weights, and third-party evaluation harnesses remain under their own licenses and are not redistributed.
