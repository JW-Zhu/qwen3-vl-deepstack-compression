# Nine-benchmark summary: K16 16MP vs B0 16MP

K16: 16MP training, 500 2K + 50 4K high-resolution subset, 31,550 images total.
B0: Qwen3-VL-2B-Instruct teacher at 16MP.
OCRBench and POPE are excluded.

| Benchmark | B0 (16MP) | K16 (16MP) | Retention | Delta | Group |
|---|---:|---:|---:|---:|---|
| ChartQA | 80.56 | 62.24 | 77.3% | -18.32 | general |
| AI2D_TEST | 73.64 | 65.25 | 88.6% | -8.39 | general |
| MMStar | 53.80 | 40.47 | 75.2% | -13.33 | general |
| RealWorldQA | 65.62 | 47.45 | 72.3% | -18.17 | general |
| HallusionBench (Avg) | 47.39 | 39.45 | 83.3% | -7.93 | general |
| MMBench_DEV_EN_V11 | 83.02 | 50.33 | 60.6% | -32.69 | general |
| HRBench4K | 70.38 | 46.50 | 66.1% | -23.88 | highres |
| VStarBench | 74.35 | 34.55 | 46.5% | -39.79 | highres |
| MMMU_DEV_VAL | 39.33 | 37.81 | 96.1% | -1.52 | general |

- All 9: macro benchmark 47.12 vs 65.34; macro retention **74.0%**
- High-res subset (HRBench4K, VStarBench): macro retention **56.3%**
- General subset (7 benchmarks): macro retention **79.1%**
