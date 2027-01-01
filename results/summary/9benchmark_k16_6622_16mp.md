# Nine-benchmark summary: K16=(6,6,2,2) first-k vs B0 16MP

K16: 16MP training, 500 2K + 50 4K high-resolution subset, 31,550 images total.
B0: Qwen3-VL-2B-Instruct teacher at 16MP.
OCRBench and POPE are excluded.

| Benchmark | B0 (16MP) | K16 (16MP) | Retention | Delta | Group |
|---|---:|---:|---:|---:|---|
| ChartQA | 80.56 | 57.36 | 71.2% | -23.20 | general |
| AI2D_TEST | 73.64 | 63.24 | 85.9% | -10.40 | general |
| MMStar | 53.80 | 42.40 | 78.8% | -11.40 | general |
| RealWorldQA | 65.62 | 49.80 | 75.9% | -15.82 | general |
| HallusionBench (Avg) | 47.39 | 36.28 | 76.5% | -11.11 | general |
| MMBench_DEV_EN_V11 | 83.02 | 54.18 | 65.3% | -28.84 | general |
| HRBench4K | 70.38 | 52.12 | 74.1% | -18.25 | highres |
| VStarBench | 74.35 | 48.69 | 65.5% | -25.65 | highres |
| MMMU_DEV_VAL | 39.33 | 38.57 | 98.1% | -0.76 | general |

- All 9: macro benchmark 49.18 vs 65.34; macro retention **76.8%**
- High-res subset: macro retention **69.8%**
- General subset: macro retention **78.8%**
