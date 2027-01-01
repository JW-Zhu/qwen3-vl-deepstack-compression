# Nine-benchmark summary: K16=(5,4,4,3) first-k vs B0 16MP

K16: 16MP training, 500 2K + 50 4K high-resolution subset, 31,550 images total.
B0: Qwen3-VL-2B-Instruct teacher at 16MP.
OCRBench and POPE are excluded.

| Benchmark | B0 (16MP) | K16 (16MP) | Retention | Delta | Group |
|---|---:|---:|---:|---:|---|
| ChartQA | 80.56 | 61.84 | 76.8% | -18.72 | general |
| AI2D_TEST | 73.64 | 64.12 | 87.1% | -9.52 | general |
| MMStar | 53.80 | 40.40 | 75.1% | -13.40 | general |
| RealWorldQA | 65.62 | 48.24 | 73.5% | -17.39 | general |
| HallusionBench (Avg) | 47.39 | 37.32 | 78.8% | -10.07 | general |
| MMBench_DEV_EN_V11 | 83.02 | 49.94 | 60.1% | -33.08 | general |
| HRBench4K | 70.38 | 48.88 | 69.5% | -21.50 | highres |
| VStarBench | 74.35 | 38.74 | 52.1% | -35.60 | highres |
| MMMU_DEV_VAL | 39.33 | 37.81 | 96.1% | -1.52 | general |

- All 9: macro benchmark 47.48 vs 65.34; macro retention **74.3%**
- High-res subset: macro retention **60.8%**
- General subset: macro retention **78.2%**
