# Nine-benchmark summary: K16=(6,6,3,1) trainable-merger vs B0 16MP

K16: 16MP training, 500 2K + 50 4K high-resolution subset, 31,550 images total.
B0: Qwen3-VL-2B-Instruct teacher at 16MP.
OCRBench and POPE are excluded.

| Benchmark | B0 (16MP) | K16 (16MP) | Retention | Delta | Group |
|---|---:|---:|---:|---:|---|
| ChartQA | 80.56 | 61.40 | 76.2% | -19.16 | general |
| AI2D_TEST | 73.64 | 64.70 | 87.9% | -8.94 | general |
| MMStar | 53.80 | 44.87 | 83.4% | -8.93 | general |
| RealWorldQA | 65.62 | 50.85 | 77.5% | -14.77 | general |
| HallusionBench (Avg) | 47.39 | 37.49 | 79.1% | -9.90 | general |
| MMBench_DEV_EN_V11 | 83.02 | 56.09 | 67.6% | -26.93 | general |
| HRBench4K | 70.38 | 53.62 | 76.2% | -16.75 | highres |
| VStarBench | 74.35 | 52.88 | 71.1% | -21.47 | highres |
| MMMU_DEV_VAL | 39.33 | 39.05 | 99.3% | -0.29 | general |

- All 9: macro benchmark 51.22 vs 65.34; macro retention **79.8%**
- High-res subset: macro retention **73.7%**
- General subset: macro retention **81.6%**
