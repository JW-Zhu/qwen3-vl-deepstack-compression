# Results

All numbers below use the canonical protocol in [PROTOCOL.md](PROTOCOL.md). Raw metric JSONs are in `results/metrics/`; generated tables are in `results/summary/`.

## 1. Uniform K16 at base resolution (1MP)

The K16 model uses 32K synthetic training images, `K=(4,4,4,4)`, 8 epochs per stage, 4 stages. The teacher B0 reference uses the same local 1MP evaluation protocol. OCRBench and POPE are excluded.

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
- Macro retention (mean of the nine per-benchmark retention percentages): **75.1%**.

This is the current headline result. It is also the main negative result: the uniform compressed model loses 24.9 points of macro retention, with large drops on MMBench, VStarBench and RealWorldQA. This motivates the DeepStack tap-budget study.

## 2. Resolution audit: B0 at 1MP versus 16MP

The same teacher model and prompts were evaluated with two explicit pixel caps. This is an inference-only resolution comparison, not a K16 result.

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
- The effect is concentrated in high-resolution benchmarks. This is why the earlier 1MP results are not a valid high-resolution protocol.
- The K16 model has **not** been trained or evaluated at 16MP. A K16-vs-16MP-B0 comparison is therefore not available. For reference only, plugging the 1MP K16 numbers into the 16MP B0 denominators would give 72.8% macro retention; that number is not a valid compressed-model result and is not used as a claim.

## 3. Visual feature reconstruction for K16

The visual feature evaluation uses all 3,008 synthetic validation images, 1,169,150 merged tokens.

| Tap | Merged rel-L2 | Merged cosine | Raw rel-L2 |
|---|---:|---:|---:|
| G1 (after block 6) | 0.0855 | 0.9957 | 0.1116 |
| G2 (after block 12) | 0.2227 | 0.9693 | 0.1694 |
| G3 (after block 18) | 0.2263 | 0.9688 | 0.2182 |
| G4 (after block 24) | 0.2430 | 0.9679 | 0.3050 |

The feature error is lowest at the first tap and rises at the later taps, but downstream benchmark loss is not simply ordered by feature error. This is one reason the next study measures both per-tap feature error and downstream Pareto, rather than selecting an allocation from feature loss alone.

## 4. Efficiency under the 1MP-capped protocol

Hardware: NVIDIA A800-SXM4-40GB, one GPU, fp16, SDPA, batch size 1. Full raw records are in `results/efficiency/b0_teacher_1mp_cap.json` and `results/efficiency/k16_compressed_1mp_cap.json`.

| Nominal input | Effective grid | B0 ViT ms | K16 ViT ms | ViT speedup | B0 TTFT e2e ms | K16 TTFT e2e ms |
|---|---|---:|---:|---:|---:|---:|
| 448×448 | 28×28 | 16.72 | 12.46 | 1.34× | 56.01 | 51.99 |
| 1024×1024 | 62×62 | 41.16 | 31.85 | 1.29× | 136.10 | 124.31 |
| 2048×1152 | 46×82 (capped) | 40.32 | 29.09 | 1.39× | 147.81 | 142.10 |
| 3840×2160 | 46×82 (capped) | 40.45 | 29.12 | 1.39× | 206.46 | 196.48 |

- Peak allocated model weights: B0 4,058.96 MB, K16 3,866.76 MB.
- Model load time: B0 5.42 s, K16 7.18 s (K16 requires loading and assembling four stage checkpoints).
- Generation throughput is essentially unchanged at about 36 tokens/s, because only the visual tower is compressed.
- The 2048×1152 and 3840×2160 rows are **not** true high-resolution measurements: the 1MP processor cap maps both to grid `[1,46,82]`. There is no valid high-resolution efficiency result yet.

## 5. Archived exploratory run: WRP-global `(6,6,3,1)`

An earlier weight-only global pruning selection produced stage budgets `(6,6,3,1)`. It is not a budget-matched K16 baseline and must not be reported as B3. Its raw metrics are kept in `results/metrics/wrp_global_6_6_3_1/` to preserve the record.

Against the 1MP B0 reference it gives approximately 63.2% macro retention; it is not used in the main comparison. The intended budget-matched B3 baseline would need to retain 4/4/4/4 blocks, or otherwise define a new controlled training target; that experiment has not been run.

## 6. What the current results do and do not support

Supported:

- The DeepStack interface is preserved by the current segmentation and frozen mergers.
- Uniform K16 is a hard negative baseline: retaining 16 of 24 visual blocks in this setting loses substantial downstream accuracy.
- The 1MP image-processor cap was a serious protocol defect for high-resolution claims.
- Student segmentation can be trained and assembled; the ViT and end-to-end prefill timing improve at base resolution.

Not yet supported:

- That the current method is competitive or publication-ready.
- That a non-uniform DeepStack budget allocation improves the Pareto frontier.
- That any observed gain would survive a 16MP protocol.
- That the LLM-level alignment or full-model output alignment works; it is not implemented here.
- That the WRP-global selection is a valid B3 comparison.

## 7. Next decision

The next experiment is the fixed-K=16 tap-budget study in [K16_TAP_BUDGET_PLAN.md](K16_TAP_BUDGET_PLAN.md). Its first gate is the resolution and high-resolution training-feasibility check; it does not assume that a model trained at 1MP can answer a 16MP claim.
