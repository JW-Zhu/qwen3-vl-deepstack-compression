# 16MP K16 allocation comparison

All K16 models use the same 16MP protocol and 31,550-image training variant.
Mergers are frozen in all rows of this table. The trainable-merger ablation is a separate table.

| Benchmark | B0 16MP | uniform | 6631 | 5443 | 6622 | 1366 | 6541 |
|---|---|---|---|---|---|---|---|
| ChartQA | 80.56 | 62.24 | 61.80 | 61.84 | 57.36 | 27.48 | 62.48 |
| AI2D_TEST | 73.64 | 65.25 | 64.93 | 64.12 | 63.24 | 59.46 | 64.96 |
| MMStar | 53.80 | 40.47 | 44.73 | 40.40 | 42.40 | 36.00 | 43.47 |
| RealWorldQA | 65.62 | 47.45 | 51.37 | 48.24 | 49.80 | 41.18 | 50.72 |
| HallusionBench (Avg) | 47.39 | 39.45 | 39.10 | 37.32 | 36.28 | 34.31 | 37.88 |
| MMBench_DEV_EN_V11 | 83.02 | 50.33 | 56.15 | 49.94 | 54.18 | 40.89 | 55.09 |
| HRBench4K | 70.38 | 46.50 | 53.62 | 48.88 | 52.12 | 38.62 | 52.62 |
| VStarBench | 74.35 | 34.55 | 56.02 | 38.74 | 48.69 | 33.51 | 50.79 |
| MMMU_DEV_VAL | 39.33 | 37.81 | 38.57 | 37.81 | 38.57 | 37.81 | 39.14 |
| **9-benchmark average** | **65.34** | **47.12** | **51.81** | **47.48** | **49.18** | **38.81** | **50.79** |

## Retention

| Metric | uniform | 6631 | 5443 | 6622 | 1366 | 6541 |
|---|---|---|---|---|---|---|
| 9-benchmark macro retention | 74.0% | 80.7% | 74.3% | 76.8% | 62.5% | 79.2% |
| High-res subset retention | 56.3% | 75.8% | 60.8% | 69.8% | 50.0% | 71.5% |
| General subset retention | 79.1% | 82.1% | 78.2% | 78.8% | 66.0% | 81.4% |
