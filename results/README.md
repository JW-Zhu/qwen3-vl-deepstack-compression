# Results

## Layout

```text
results/
  metrics/
    b0_1mp/                  # teacher B0, 9 benchmarks, 1MP protocol
    k16_1mp/                 # uniform K16, 32K/8-epoch, 1MP protocol
    b0_16mp/                 # teacher B0, 9 benchmarks, 16MP protocol
    wrp_global_6_6_3_1/      # exploratory global WRP, not budget-matched B3
  features/
    k16_1mp_visual_segments_eval.json
  summary/
    9benchmark_b0_vs_k16_1mp.{json,md}
    9benchmark_b0_1mp_vs_16mp.{json,md}
  efficiency/
    b0_teacher_1mp_cap.json
    k16_compressed_1mp_cap.json
  configs/
    k16_8ep_32k_run_info.json
    b0_16mp_run_info.json
    wrp_global_6_6_3_1_selection.json
```

## Reading the numbers

- The main table is **B0 1MP vs K16 1MP**.
- The 16MP file is a **B0-only resolution audit**. There is no K16 16MP accuracy result.
- The efficiency JSONs were produced under the 1MP-capped processor. Their nominal 2048×1152 and 3840×2160 rows are effective 1MP inputs.
- `wrp_global_6_6_3_1` is archived exploratory material. It is not B3 and not a controlled K16 comparison.
- OCRBench and POPE are excluded from the main set.

Metric JSONs retain the evaluator's original field names. The summary files apply the scale factors and explicitly label the metric used for each benchmark.
