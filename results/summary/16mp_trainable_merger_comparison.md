# 16MP trainable-merger ablation

All K16 models use the same 16MP protocol and 31,550-image training variant.

| Benchmark | B0 16MP | uniform frozen | uniform trainable | 6631 frozen | 6631 trainable |
|---|---|---|---|---|---|
| ChartQA | 80.56 | 62.24 | 63.80 | 61.80 | 61.40 |
| AI2D_TEST | 73.64 | 65.25 | 65.64 | 64.93 | 64.70 |
| MMStar | 53.80 | 40.47 | 40.47 | 44.73 | 44.87 |
| RealWorldQA | 65.62 | 47.45 | 47.45 | 51.37 | 50.85 |
| HallusionBench (Avg) | 47.39 | 39.45 | 39.05 | 39.10 | 37.49 |
| MMBench_DEV_EN_V11 | 83.02 | 50.33 | 50.43 | 56.15 | 56.09 |
| HRBench4K | 70.38 | 46.50 | 47.25 | 53.62 | 53.62 |
| VStarBench | 74.35 | 34.55 | 36.65 | 56.02 | 52.88 |
| MMMU_DEV_VAL | 39.33 | 37.81 | 36.86 | 38.57 | 39.05 |
| **9-benchmark average** | **65.34** | **47.12** | **47.51** | **51.81** | **51.22** |

## Retention

| Metric | uniform frozen | uniform trainable | 6631 frozen | 6631 trainable |
|---|---|---|---|---|
| 9-benchmark macro retention | 74.0% | 74.3% | 80.7% | 79.8% |
| High-res subset retention | 56.3% | 58.2% | 75.8% | 73.7% |
| General subset retention | 79.1% | 79.0% | 82.1% | 81.6% |
