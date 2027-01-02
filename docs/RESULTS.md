# Results

All numbers below use the canonical protocol in [PROTOCOL.md](PROTOCOL.md). Raw metric JSONs are in `results/metrics/`; generated tables are in `results/summary/`.

## 1. Uniform K16 at base resolution (1MP)

The base K16 model uses 32K synthetic training images, `K=(4,4,4,4)`, 8 epochs per stage and four stages. The B0 reference uses the same local 1MP evaluation protocol. OCRBench and POPE are excluded.

| Benchmark | B0 (1MP) | K16 (1MP) | Retention | Delta |
|---|---:|---:|---:|---:|
| ChartQA | 80.56 | 62.76 | 77.9% | -17.80 |
| AI2D_TEST | 73.54 | 64.70 | 88.0% | -8.84 |
| MMStar | 53.67 | 40.13 | 74.8% | -13.53 |
| RealWorldQA | 64.44 | 46.67 | 72.4% | -17.78 |
| HallusionBench (Avg) | 47.07 | 39.41 | 83.7% | -7.66 |
| MMBench_DEV_EN_V11 | 83.00 | 49.94 | 60.2% | -33.06 |
| HRBench4K | 57.62 | 42.00 | 72.9% | -15.62 |
| VStarBench | 67.02 | 33.51 | 50.0% | -33.51 |
| MMMU_DEV_VAL | 39.05 | 37.52 | 96.1% | -1.52 |

- Macro benchmark score: B0 **62.89**, K16 **46.29**.
- Macro retention: **75.1%**.

This was the first negative result and motivated the fixed-K allocation study.

## 2. Resolution audit: B0 at 1MP versus 16MP

The same teacher model and prompts were evaluated with two explicit pixel caps. This is an inference-only comparison, not a K16 result.

| Benchmark | B0 (1MP) | B0 (16MP) | Delta |
|---|---:|---:|---:|
| ChartQA | 80.56 | 80.56 | 0.00 |
| AI2D_TEST | 73.54 | 73.64 | +0.10 |
| MMStar | 53.67 | 53.80 | +0.13 |
| RealWorldQA | 64.44 | 65.62 | +1.18 |
| HallusionBench (Avg) | 47.07 | 47.39 | +0.31 |
| MMBench_DEV_EN_V11 | 83.00 | 83.02 | +0.02 |
| HRBench4K | 57.62 | 70.38 | **+12.75** |
| VStarBench | 67.02 | 74.35 | **+7.33** |
| MMMU_DEV_VAL | 39.05 | 39.33 | +0.29 |

- Macro benchmark score: 1MP **62.89**, 16MP **65.34**.
- The effect is concentrated in high-resolution benchmarks. The earlier 1MP numbers are not a valid high-resolution claim.

## 3. 16MP fixed-K=16 allocation study

Six frozen-merger K16 allocations were trained with the same 16MP protocol and the same 31,550-image training variant:

- 500 2K + 50 4K high-resolution images; 450 of 500 4K images were not used;
- 28,542 train / 3,008 validation images;
- first-k initialization, four stages, 8 epochs/stage;
- single training seed per allocation.

| Benchmark | B0 16MP | uniform `(4,4,4,4)` | `(6,6,3,1)` | `(6,5,4,1)` | `(5,4,4,3)` | `(6,6,2,2)` | `(1,3,6,6)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| ChartQA | 80.56 | 62.24 | 61.80 | 62.48 | 61.84 | 57.36 | 27.48 |
| AI2D_TEST | 73.64 | 65.25 | 64.93 | 64.96 | 64.12 | 63.24 | 59.46 |
| MMStar | 53.80 | 40.47 | **44.73** | 43.47 | 40.40 | 42.40 | 36.00 |
| RealWorldQA | 65.62 | 47.45 | **51.37** | 50.72 | 48.24 | 49.80 | 41.18 |
| HallusionBench (Avg) | 47.39 | **39.45** | 39.10 | 37.88 | 37.32 | 36.28 | 34.31 |
| MMBench_DEV_EN_V11 | 83.02 | 50.33 | **56.15** | 55.09 | 49.94 | 54.18 | 40.89 |
| HRBench4K | 70.38 | 46.50 | **53.62** | 52.62 | 48.88 | 52.12 | 38.62 |
| VStarBench | 74.35 | 34.55 | **56.02** | 50.79 | 38.74 | 48.69 | 33.51 |
| MMMU_DEV_VAL | 39.33 | 37.81 | 38.57 | **39.14** | 37.81 | 38.57 | 37.81 |
| **9-benchmark average** | **65.34** | **47.12** | **51.81** | **50.79** | **47.48** | **49.18** | **38.81** |

Retention is `100 * K16 / B0` per benchmark (where applicable); the macro values below are means of per-benchmark retention.

| Metric | uniform | `(6,6,3,1)` | `(6,5,4,1)` | `(5,4,4,3)` | `(6,6,2,2)` | `(1,3,6,6)` |
|---|---:|---:|---:|---:|---:|---:|
| 9-benchmark macro retention | 74.0% | **80.7%** | 79.2% | 74.3% | 76.8% | 62.5% |
| High-res subset retention | 56.3% | **75.8%** | 71.5% | 60.8% | 69.8% | 50.0% |
| General subset retention | 79.1% | **82.1%** | 81.4% | 78.2% | 78.8% | 66.0% |

The subset averages in the table are computed from the per-benchmark retention values. The combined artifact is `results/summary/16mp_allocation_comparison.md`.

### Findings

1. **Tap allocation matters.** At the same total K=16 and same training data, the 9-benchmark average ranges from 38.81 to 51.81.
2. **The shallow-heavy allocation `(6,6,3,1)` is the current best.** It improves over uniform from 47.12 to 51.81 average and from 74.0% to 80.7% macro retention.
3. **The high-resolution gain is much larger than the general gain.** High-res retention rises from 56.3% to 75.8%; general retention from 79.1% to 82.1%.
4. **The opposite extreme is much worse.** `(1,3,6,6)` falls to 38.81 average and 62.5% macro retention, with ChartQA at 27.48.
5. **The near-uniform transfer is weak.** `(5,4,4,3)` moves the average only from 47.12 to 47.48 and slightly lowers general retention.
6. **Moving one block from G3 to G4 also hurts.** `(6,6,2,2)` (49.18) is below `(6,6,3,1)` (51.81), so the gain is not explained by simply giving G4 more capacity.
7. **Moving one block from G2 to G3 also does not recover the gap.** `(6,5,4,1)` reaches 50.79 / 79.2%, below `(6,6,3,1)`. The tested neighborhood still points to `(6,6,3,1)` as the best allocation.

### 3.1 Trainable-merger ablation

The `(6,6,3,1)` model was retrained with all four stage mergers unfrozen and optimized jointly with the student segments. The mergers were initialized from the teacher and saved with each stage checkpoint.

| Model | Merger | 9-benchmark average | Macro retention | High-res retention | General retention |
|---|---|---:|---:|---:|---:|
| uniform `(4,4,4,4)` | frozen | 47.12 | 74.0% | 56.3% | 79.1% |
| uniform `(4,4,4,4)` | trainable | 47.51 | 74.3% | 58.2% | 79.0% |
| `(6,6,3,1)` | frozen | **51.81** | **80.7%** | **75.8%** | **82.1%** |
| `(6,6,3,1)` | trainable | 51.22 | 79.8% | 73.7% | 81.6% |

Uniform gains slightly from merger training (average +0.39, high-res +1.9pp), while `(6,6,3,1)` loses slightly. The best model remains `(6,6,3,1)` with frozen mergers; there is no current evidence that unfreezing mergers is useful for the best allocation.

### Limitations

- Single seed; no confidence intervals or per-question paired tests yet.
- The final 16MP protocol uses 31,550 images; 450 4K images are not part of the training corpus.
- No 16MP efficiency measurement yet.
- No budget-matched WRP B3 baseline at 16MP yet.
- First-k is the fixed block-selection rule; WRP-selected or spread block choices are not tested in this table.

## 4. Visual feature reconstruction at 16MP

Merged relative L2 error on the 3,008-image validation split:

| Tap | uniform | `(6,6,3,1)` | `(6,5,4,1)` | `(5,4,4,3)` | `(6,6,2,2)` | `(1,3,6,6)` |
|---|---:|---:|---:|---:|---:|---:|
| G1 | 0.0871 | 0.0237 | 0.0236 | 0.0718 | 0.0239 | 0.2459 |
| G2 | 0.2251 | 0.0791 | 0.1655 | 0.2180 | 0.0793 | 0.3153 |
| G3 | 0.2286 | 0.1870 | 0.1885 | 0.2226 | 0.2185 | 0.2661 |
| G4 | 0.2438 | 0.2510 | 0.2592 | 0.2461 | 0.2272 | 0.2543 |

Lower feature error does not monotonically translate into better downstream accuracy: the best configuration does not have the lowest G4 error, and the G4 feature error ordering alone cannot explain the benchmark table.

## 5. Efficiency under the 1MP-capped protocol

Hardware: NVIDIA A800-SXM4-40GB, one GPU, fp16, SDPA, batch size 1. Full raw records are in `results/efficiency/b0_teacher_1mp_cap.json` and `results/efficiency/k16_compressed_1mp_cap.json`.

| Nominal input | Effective grid | B0 ViT ms | K16 ViT ms | ViT speedup | B0 TTFT e2e ms | K16 TTFT e2e ms |
|---|---|---:|---:|---:|---:|---:|
| 448×448 | 28×28 | 16.72 | 12.46 | 1.34× | 56.01 | 51.99 |
| 1024×1024 | 62×62 | 41.16 | 31.85 | 1.29× | 136.10 | 124.31 |
| 2048×1152 | 46×82 (capped) | 40.32 | 29.09 | 1.39× | 147.81 | 142.10 |
| 3840×2160 | 46×82 (capped) | 40.45 | 29.12 | 1.39× | 206.46 | 196.48 |

- Peak allocated model weights: B0 4,058.96 MB, K16 3,866.76 MB.
- Model load time: B0 5.42 s, K16 7.18 s.
- Generation throughput is essentially unchanged at about 36 tokens/s.
- The 2048×1152 and 3840×2160 rows are **not** true high-resolution measurements: the 1MP processor cap maps both to grid `[1,46,82]`. There is no valid 16MP efficiency result yet.

## 6. Archived exploratory run: WRP-global `(6,6,3,1)`

An earlier weight-only global pruning selection produced stage budgets `(6,6,3,1)`. It is not a budget-matched K16 baseline and must not be reported as B3. Its raw metrics are kept in `results/metrics/wrp_global_6_6_3_1/`. Against the 1MP B0 reference it gives approximately 63.2% macro retention; it is not used in the main comparison. The intended budget-matched B3 baseline would need to retain 4/4/4/4 blocks, or otherwise define a new controlled training target; that experiment has not been run.

## 7. What the results do and do not support

Supported:

- Preserving four DeepStack segments and training independent student segments can compress the visual tower.
- The 1MP image-processor cap was a serious protocol defect for high-resolution claims.
- At fixed K=16 under the 16MP protocol, tap allocation has a large effect and `(6,6,3,1)` is the current best tested allocation.
- The shallow-heavy extreme beats uniform, and the mirror extreme is much worse.

Not yet supported:

- That `(6,6,3,1)` is the global optimum over all 125 ordered K16 allocations.
- That the effect survives multi-seed replication.
- That the result generalizes to another backbone.
- That DeepStack interface preservation is the causal reason, rather than generic depth allocation.
- That the LLM-level alignment or full-model output alignment works; it is not implemented here.
- That the WRP-global selection is a valid B3 comparison.

## 8. Next decisions

1. The final data protocol is locked to the 31,550-image high-res subset.
2. `(6,5,4,1)` was tested and did not beat `(6,6,3,1)`. `(6,6,3,1)` remains the best frozen-merger allocation; stop adding nearby allocations unless a control reveals a new direction.
3. The merger ablation is complete; keep frozen mergers for the best allocation and report the trainable-merger interaction as a control.
4. Add budget-matched WRP B3 and a training-free direct-cut baseline.
5. Add multi-seed replication for uniform, `(6,6,3,1)`, and the trainable-merger variant.
6. Add 16MP efficiency and the final-only/single-tap supervision ablation.
7. Add a second backbone before claiming generality.
