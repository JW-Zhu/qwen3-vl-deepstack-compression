# Nine-benchmark summary: K16=(6,6,3,1) first-k vs B0 16MP

K16: 16MP training, 500 2K + 50 4K high-resolution subset, 31,550 images total.
B0: Qwen3-VL-2B-Instruct teacher at 16MP.
OCRBench and POPE are excluded.

| Benchmark | B0 (16MP) | K16 (16MP) | Retention | Delta | Group |
|---|---:|---:|---:|---:|---|
| ChartQA | 80.56 | 61.80 | 76.7% | -18.76 | general |
| AI2D_TEST | 73.64 | 64.93 | 88.2% | -8.71 | general |
| MMStar | 53.80 | 44.73 | 83.2% | -9.07 | general |
| RealWorldQA | 65.62 | 51.37 | 78.3% | -14.25 | general |
| HallusionBench (Avg) | 47.39 | 39.10 | 82.5% | -8.29 | general |
| MMBench_DEV_EN_V11 | 83.02 | 56.15 | 67.6% | -26.87 | general |
| HRBench4K | 70.38 | 53.62 | 76.2% | -16.75 | highres |
| VStarBench | 74.35 | 56.02 | 75.3% | -18.32 | highres |
| MMMU_DEV_VAL | 39.33 | 38.57 | 98.1% | -0.76 | general |

- All 9: macro benchmark 51.81 vs 65.34; macro retention **80.7%**
- High-res subset: macro retention **75.8%**
- General subset: macro retention **82.1%**
