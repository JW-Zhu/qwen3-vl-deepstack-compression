# Qwen3-VL DeepStack Visual Depth Compression

Research code and experiment notes for **visual-tower depth compression that preserves the four DeepStack interfaces of Qwen3-VL**. The project asks whether a 24-block visual tower can be reduced to 16 blocks while keeping the intermediate visual features used by DeepStack, and whether depth budgets should be allocated non-uniformly across the four DeepStack stages.

The training corpus is programmatically generated: no external instruction-tuning or task-training images are used.

> **Status: research preview, 2027-01-02.** The 16MP fixed-K=16 study now has six allocation points plus a completed trainable-merger ablation. The mainline is in progress; results are single-seed and the paper-level controls are still being added.

## Current findings

- **Training data:** the base 1MP study uses 32,000 synthetic images (28,992 train / 3,008 validation) across 8 visual families, plus 112,000 programmatically generated QA pairs. The final 16MP protocol is locked to 31,550 images (28,542 train / 3,008 validation): 500 2K images and 50 of the 500 4K images; 450 4K images were dropped.
- **Model:** Qwen3-VL-2B-Instruct. Vision tower depth 24, hidden size 1024, four DeepStack stages of 6 blocks; LLM hidden size 2048 and FFN intermediate size 6144.
- **Base-resolution result:** uniform K16 `(4,4,4,4)` has **75.1% macro retention** at 1MP and is not a competitive compressed model yet.
- **16MP allocation study:** six K16 allocations were trained and evaluated under the same 16MP, 31,550-image protocol. `(6,6,3,1)` is the best frozen-merger point: **51.81** 9-benchmark average, **80.7%** macro retention. The uniform `(4,4,4,4)` average is 47.12 / 74.0%; `(6,5,4,1)` is 50.79 / 79.2%; `(6,6,2,2)` is 49.18 / 76.8%; `(5,4,4,3)` is 47.48 / 74.3%; and the deep-heavy mirror `(1,3,6,6)` is 38.81 / 62.5%.
- **Merger ablation:** joint merger training gives 51.22 average / 79.8% macro retention for `(6,6,3,1)` (slightly below the frozen-merger 51.81 / 80.7%) and 47.51 / 74.3% for uniform (slightly above the frozen-uniform 47.12 / 74.0%). The best model remains `(6,6,3,1)` with frozen mergers.
- **High-resolution detail:** `(6,6,3,1)` keeps **75.8%** of the 16MP B0 high-resolution subset, versus 56.3% for uniform K16 and 50.0% for `(1,3,6,6)`.
- **Resolution audit:** the same B0 teacher at 16MP gains **+12.75** on HRBench4K and **+7.33** on VStarBench over the 1MP protocol. The cause was a hidden image-processor cap at 1,003,520 pixels.
- **Efficiency:** measured under the capped protocol, ViT time is reduced by ~22–28% (B0/K16 speedup 1.29–1.39×) and end-to-end TTFT is 4–9% lower; decode throughput is unchanged. The nominal 2K/4K efficiency rows are not true 2K/4K rows because of the same cap.
- **Withdrawn exploratory run:** a global weight-only WRP selection with `K=(6,6,3,1)` is archived for transparency. It is **not** the budget-matched B3 baseline and must not be used as one.

16MP allocation results (same 31,550-image protocol, one seed; B0 16MP 9-benchmark average is 65.34):

| Allocation | Merger | 9-benchmark average | Macro retention | High-res retention | General retention |
|---|---|---:|---:|---:|---:|
| uniform `(4,4,4,4)` | frozen | 47.12 | 74.0% | 56.3% | 79.1% |
| uniform `(4,4,4,4)` | trainable | 47.51 | 74.3% | 58.2% | 79.0% |
| `(6,6,3,1)` | frozen | **51.81** | **80.7%** | **75.8%** | **82.1%** |
| `(6,6,3,1)` | trainable | 51.22 | 79.8% | 73.7% | 81.6% |
| `(6,5,4,1)` | frozen | 50.79 | 79.2% | 71.5% | 81.4% |
| `(5,4,4,3)` | frozen | 47.48 | 74.3% | 60.8% | 78.2% |
| `(6,6,2,2)` | frozen | 49.18 | 76.8% | 69.8% | 78.8% |
| `(1,3,6,6)` | frozen | 38.81 | 62.5% | 50.0% | 66.0% |

Full tables: [docs/RESULTS.md](docs/RESULTS.md), [`results/summary/16mp_allocation_comparison.md`](results/summary/16mp_allocation_comparison.md), and [`results/summary/16mp_trainable_merger_comparison.md`](results/summary/16mp_trainable_merger_comparison.md). The fixed-K study design and current status are in [docs/K16_TAP_BUDGET_PLAN.md](docs/K16_TAP_BUDGET_PLAN.md).

## Method sketch

The visual tower is split into four 6-block teacher stages. A student stage with `k_g` blocks is initialized from the first `k_g` teacher blocks, trained to match both the raw and merged teacher features at that stage's DeepStack endpoint, and evaluated against the original mergers in the standard allocation runs.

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

Only the four student segments are optimized (including the attention and MLP inside those blocks); the LLM, DeepStack mergers, patch embedding and all other components remain frozen in the main allocation runs. The separate trainable-merger ablation unfreezes each stage merger and saves its state in the stage checkpoint. There is no LLM-output-level distillation yet.

## Current study: fixed K=16 tap-budget allocation

The study moves blocks between DeepStack stages while holding total `K=16`. The original 13-point local design (uniform plus all 12 directed one-block transfers) is implemented and unit-tested in [`code/k16_budget_design.py`](code/k16_budget_design.py). After the initial 16MP results showed a strongly nonlinear gain at the shallow-heavy end, the 16MP runs also included the extreme mirror `(1,3,6,6)`, the neighbors `(6,6,2,2)` and `(6,5,4,1)`, and a trainable-merger variant of `(6,6,3,1)`.

The main question is:

> Which DeepStack exit is sensitive to losing depth, and does a non-uniform allocation yield a better high-resolution / general-understanding Pareto point than `(4,4,4,4)`?

The plan separates the **base-resolution protocol (1MP)** from the **high-resolution protocol (16MP)**. Under the 16MP protocol, B0 is the 16MP teacher reference and all K16 rows use the same 31,550-image training variant.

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

- Uniform K16 has 75.1% macro retention at 1MP; even the best current 16MP allocation, `(6,6,3,1)`, is at 80.7% macro retention and still below B0.
- All 16MP allocation results are single-seed. The main pairs need multi-seed replication.
- The 16MP protocol uses 31,550 images, not the full 32,000 base corpus; 450 4K images are not used.
- No budget-matched B3 baseline, no training-free direct-cut baseline, no final-only/single-tap supervision ablation, and no 16MP efficiency result are included yet.
- The trainable-merger ablation exists, but the interface-preservation contribution still needs a final-only/single-tap supervision control.
- The 32K synthetic generator and the 112K QA generator are not part of this public snapshot. The numbers are reproducible only with the original data assets.
- The WRP-global run and the earlier 30K/4-epoch K16 run are historical/exploratory and are not part of the main comparison.
- The evaluation numbers come from the local evaluation harness, not official leaderboards.

## License

Code is released under the MIT License. Datasets, model weights, and third-party evaluation harnesses remain under their own licenses and are not redistributed.
