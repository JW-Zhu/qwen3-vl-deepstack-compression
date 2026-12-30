# Experiment log and decision record

This log records the state changes that matter for interpreting the repository. Dates are local experiment dates (Asia/Shanghai).

## 2026-12-28 — mainline proposal

- Proposed zero-external-data visual depth compression with preserved DeepStack interfaces.
- Split the 24-block vision tower into four 6-block stages and replace each stage with an independent student segment.
- Training data: programmatic images and teacher-generated QA. The planned LLM-level output alignment was not implemented in the first visual-only iteration.

## 2026-12-29 — teacher/student pipeline and intermediate runs

- Built the teacher tap extraction, stage cache, student init and segment training code.
- Trained an earlier K16 run with 30K data and 4 epochs/stage. It was later superseded by the 32K/8-epoch run.
- Ran a weight-only WRP selection (`K=(6,6,3,1)`) as an exploratory global pruning check. It is not the intended budget-matched B3 baseline because its stage budgets are not `(4,4,4,4)`.

## 2026-12-30 03:53 — new K16 32K/8-epoch run completed

- Stage budgets: `(4,4,4,4)`; 32K synthetic images; 8 epochs/stage; 4 stages; cached teacher features; one A800.
- External 9-benchmark main set (OCRBench/POPE excluded) completed later that morning.
- Result: 75.1% macro retention versus the local 1MP B0 reference.
- Raw metrics: `results/metrics/k16_1mp/`; summary: `results/summary/9benchmark_b0_vs_k16_1mp.*`.

## 2026-12-30 16:51 — high-resolution B0 resolution audit completed

- The checkpoint's image processor had been quietly clamping images to 1,003,520 pixels. This affected the K16 evaluation and the earlier efficiency runs.
- Re-ran B0 with `VLM_IMAGE_MAX_PIXELS=16777216`.
- High-resolution benchmarks improved substantially: HRBench4K +12.75, VStarBench +7.33; other benchmarks moved little.
- Raw metrics: `results/metrics/b0_16mp/`; comparison: `results/summary/9benchmark_b0_1mp_vs_16mp.*`.
- The K16 model has not been retrained or evaluated at 16MP. No valid K16 high-resolution claim exists yet.

## 2026-12-30 — side FFN expertization proposal parked

- A separate design proposed splitting the LLM FFN's 6144 intermediate channels into E groups with a Top-K router.
- After a design review, the proposal was parked and is not part of this repository. It is not part of the current visual-depth mainline.

## 2026-12-30 — K16 tap-budget study proposed

- The mainline question was narrowed to: which DeepStack exit is sensitive to losing depth, and how should a fixed K=16 budget be allocated across the four exits?
- Primary design: uniform `(4,4,4,4)` plus all 12 directed one-block transfers.
- The design is implemented in `code/k16_budget_design.py`; the research plan is `docs/K16_TAP_BUDGET_PLAN.md`.
- A resolution gate and high-resolution training-feasibility smoke are required before the sweep.

## 2026-12-30 — 16MP uniform K16 run launched

- Created the high-resolution training variant `data/train_v3_hr50`: kept all 500 2K images and 50 of the 500 4K images (stratified 15/10/10/10/5 by subtype, seed 20261230); 450 4K images were dropped.
- Variant size: 28,542 train + 3,008 validation images, 550 high-resolution train images.
- Patched the cache batch builder to allow a partial final batch (28,542 is not divisible by 8).
- Smoke-tested one batch containing a 4K image through cache creation and one student training epoch; both fit on one A800.
- Launched the 4-stage, 8-epoch K16 uniform run at 22:29 local time with `VLM_IMAGE_MAX_PIXELS=16777216`, `batch_size=8`, `cache_micro_batch=1`.
- Run directory: `results/visual_v3_k16_16mp_hr50_8ep_cached/` on the training machine. Results are pending.

## Current canonical decisions

1. The main evaluation set is 9 benchmarks; OCRBench and POPE are excluded.
2. Canonical B0/K16 comparisons use matched resolution. The current K16 anchor is Base-1MP.
3. Macro retention means the mean of the nine per-benchmark retention percentages.
4. The WRP-global `(6,6,3,1)` run is archived as exploratory, not as B3.
5. B4, as originally worded, duplicates the uniform K16 setting and has not been run.
6. The K16 30K/4-epoch run is historical and not part of the main comparison.
7. High-resolution claims require 16MP training/evaluation or an explicitly labelled cross-resolution test.
8. The FFN expertization side line is parked.

## Open issues

- Uniform K16 is below submission quality.
- There is no K16 high-resolution training result.
- The interface-preservation contribution has not been isolated from student replacement and local feature supervision.
- The high-resolution training memory/time budget is not yet measured.
- The synthetic data generator and 112K QA generator are not included in this public snapshot.
