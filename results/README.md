# Results

## Layout

```text
results/
  metrics/
    b0_1mp/                  # teacher B0, 9 benchmarks, 1MP protocol
    k16_1mp/                 # uniform K16, 32K/8-epoch, 1MP protocol
    b0_16mp/                 # teacher B0, 9 benchmarks, 16MP protocol
    k16_4444_16mp/           # uniform K16, 16MP high-res variant
    k16_6631_16mp/           # K16=(6,6,3,1), 16MP high-res variant
    k16_6631_tm_16mp/        # K16=(6,6,3,1), trainable merger
    k16_4444_tm_16mp/        # uniform K16, trainable merger control
    k16_6541_16mp/           # K16=(6,5,4,1), 16MP high-res variant
    k16_5443_16mp/           # K16=(5,4,4,3), 16MP high-res variant
    k16_6622_16mp/           # K16=(6,6,2,2), 16MP high-res variant
    k16_1366_16mp/           # K16=(1,3,6,6), 16MP high-res variant
    wrp_global_6_6_3_1/      # exploratory global WRP, not budget-matched B3
  features/
    k16_1mp_visual_segments_eval.json
    k16_*_16mp_visual_segments_eval.json
  summary/
    9benchmark_b0_vs_k16_1mp.{json,md}
    9benchmark_b0_1mp_vs_16mp.{json,md}
    16mp_allocation_comparison.{json,md}
    16mp_trainable_merger_comparison.{json,md}
    9benchmark_k16_*_16mp.{json,md}
  efficiency/
    b0_teacher_1mp_cap.json
    k16_compressed_1mp_cap.json
  configs/
    k16_8ep_32k_run_info.json
    b0_16mp_run_info.json
    wrp_global_6_6_3_1_selection.json
    hr50_selection.json
```

## Reading the numbers

- The base 1MP result is B0 1MP vs uniform K16 1MP.
- The current allocation comparison is **16MP B0 vs six frozen-merger 16MP K16 allocations**, in `16mp_allocation_comparison.md`.
- The trainable-merger ablation is in `16mp_trainable_merger_comparison.md` and includes both uniform and `(6,6,3,1)` trainable-merger runs.
- All 16MP K16 runs use the locked 31,550-image high-res variant, first-k initialization and one seed.
- The efficiency JSONs were produced under the 1MP-capped processor. Their nominal 2048×1152 and 3840×2160 rows are effective 1MP inputs.
- `wrp_global_6_6_3_1` is archived exploratory material. It is not B3 and not a controlled K16 comparison.
- OCRBench and POPE are excluded from the main set.

Metric JSONs retain the evaluator's original field names. The summary files apply the scale factors and explicitly label the metric used for each benchmark.
