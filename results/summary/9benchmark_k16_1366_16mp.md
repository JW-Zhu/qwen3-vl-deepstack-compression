# Nine-benchmark summary: K16=(1,3,6,6) first-k vs B0 16MP

K16: 16MP training, 500 2K + 50 4K high-resolution subset, 31,550 images total.
B0: Qwen3-VL-2B-Instruct teacher at 16MP.
OCRBench and POPE are excluded.

| Benchmark | B0 (16MP) | K16 (16MP) | Retention | Delta | Group |
|---|---:|---:|---:|---:|---|
| ChartQA | 80.56 | 27.48 | 34.1% | -53.08 | general |
| AI2D_TEST | 73.64 | 59.46 | 80.7% | -14.18 | general |
| MMStar | 53.80 | 36.00 | 66.9% | -17.80 | general |
| RealWorldQA | 65.62 | 41.18 | 62.8% | -24.44 | general |
| HallusionBench (Avg) | 47.39 | 34.31 | 72.4% | -13.07 | general |
| MMBench_DEV_EN_V11 | 83.02 | 40.89 | 49.3% | -42.12 | general |
| HRBench4K | 70.38 | 38.62 | 54.9% | -31.75 | highres |
| VStarBench | 74.35 | 33.51 | 45.1% | -40.84 | highres |
| MMMU_DEV_VAL | 39.33 | 37.81 | 96.1% | -1.52 | general |

- All 9: macro benchmark 38.81 vs 65.34; macro retention **62.5%**
- High-res subset: macro retention **50.0%**
- General subset: macro retention **66.0%**
