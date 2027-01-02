# Nine-benchmark summary: K16=(4,4,4,4) trainable-merger control vs B0 16MP

K16: 16MP training, 500 2K + 50 4K high-resolution subset, 31,550 images total.
B0: Qwen3-VL-2B-Instruct teacher at 16MP.
OCRBench and POPE are excluded.

| Benchmark | B0 (16MP) | K16 (16MP) | Retention | Delta | Group |
|---|---:|---:|---:|---:|---|
| ChartQA | 80.56 | 63.80 | 79.2% | -16.76 | general |
| AI2D_TEST | 73.64 | 65.64 | 89.1% | -8.00 | general |
| MMStar | 53.80 | 40.47 | 75.2% | -13.33 | general |
| RealWorldQA | 65.62 | 47.45 | 72.3% | -18.17 | general |
| HallusionBench (Avg) | 47.39 | 39.05 | 82.4% | -8.34 | general |
| MMBench_DEV_EN_V11 | 83.02 | 50.43 | 60.8% | -32.59 | general |
| HRBench4K | 70.38 | 47.25 | 67.1% | -23.12 | highres |
| VStarBench | 74.35 | 36.65 | 49.3% | -37.70 | highres |
| MMMU_DEV_VAL | 39.33 | 36.86 | 93.7% | -2.48 | general |

- All 9: macro benchmark 47.51 vs 65.34; macro retention **74.3%**
- High-res subset: macro retention **58.2%**
- General subset: macro retention **79.0%**
