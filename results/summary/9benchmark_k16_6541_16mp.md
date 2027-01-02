# Nine-benchmark summary: K16=(6,5,4,1) first-k vs B0 16MP

K16: 16MP training, 500 2K + 50 4K high-resolution subset, 31,550 images total.
B0: Qwen3-VL-2B-Instruct teacher at 16MP.
OCRBench and POPE are excluded.

| Benchmark | B0 (16MP) | K16 (16MP) | Retention | Delta | Group |
|---|---:|---:|---:|---:|---|
| ChartQA | 80.56 | 62.48 | 77.6% | -18.08 | general |
| AI2D_TEST | 73.64 | 64.96 | 88.2% | -8.68 | general |
| MMStar | 53.80 | 43.47 | 80.8% | -10.33 | general |
| RealWorldQA | 65.62 | 50.72 | 77.3% | -14.90 | general |
| HallusionBench (Avg) | 47.39 | 37.88 | 80.0% | -9.50 | general |
| MMBench_DEV_EN_V11 | 83.02 | 55.09 | 66.3% | -27.93 | general |
| HRBench4K | 70.38 | 52.62 | 74.8% | -17.75 | highres |
| VStarBench | 74.35 | 50.79 | 68.3% | -23.56 | highres |
| MMMU_DEV_VAL | 39.33 | 39.14 | 99.5% | -0.19 | general |

- All 9: macro benchmark 50.79 vs 65.34; macro retention **79.2%**
- High-res subset: macro retention **71.5%**
- General subset: macro retention **81.4%**
