# Nine-benchmark summary: base-resolution protocol (1MP)

Main set: OCRBench and POPE are excluded. `K16` is the 32K synthetic-image model with `K=(4,4,4,4)`, 8 epochs/stage, 4 stages.
Both columns use the same local 1MP evaluation protocol. Retention is computed per benchmark and then macro-averaged.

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

- Macro benchmark score: B0 62.89, K16 46.29
- Macro retention (mean of per-benchmark retention): **75.1%**

> The K16 model was not trained or evaluated under the 16MP protocol. Do not compare this table with the 16MP B0 table.
