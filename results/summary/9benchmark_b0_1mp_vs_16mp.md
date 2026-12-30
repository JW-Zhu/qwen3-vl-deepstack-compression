# Resolution comparison: B0 at 1MP vs 16MP

These are B0 (teacher) inference results with identical prompts. This is a resolution audit, not a K16 result.

| Benchmark | B0 (1MP) | B0 (16MP) | Delta |
|---|---:|---:|---:|
| ChartQA | 80.56 | 80.56 | +0.00 |
| AI2D_TEST | 73.54 | 73.64 | +0.10 |
| MMStar | 53.67 | 53.80 | +0.13 |
| RealWorldQA | 64.44 | 65.62 | +1.18 |
| HallusionBench (Avg) | 47.07 | 47.39 | +0.31 |
| MMBench_DEV_EN_V11 | 83.00 | 83.02 | +0.02 |
| HRBench4K | 57.62 | 70.38 | +12.75 |
| VStarBench | 67.02 | 74.35 | +7.33 |
| MMMU_DEV_VAL | 39.05 | 39.33 | +0.29 |

- Macro benchmark score: 1MP 62.89, 16MP 65.34

## Interpretation

The 16MP run substantially changes HRBench4K and VStarBench, while most other benchmarks move little. The 1MP cap is therefore a protocol defect for high-resolution claims. No K16 high-resolution accuracy or efficiency result exists yet.
