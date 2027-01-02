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
- At this point, no K16 model had yet been retrained or evaluated at 16MP; the 16MP K16 runs are recorded below.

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
- Run directory: `results/visual_v3_k16_16mp_hr50_8ep_cached/` on the training machine. The run completed; see the 2026-12-31 entry below.

## 2026-12-31 — 16MP uniform K16 completed

- Training 2026-12-30 22:29:55 → 2026-12-31 03:46:19; auto-eval completed at 06:03:09.
- 9-benchmark average 47.12; macro retention 74.0%; high-res retention 56.3%.
- Raw metrics and summaries: `results/metrics/k16_4444_16mp/` and `results/summary/9benchmark_k16_4444_16mp.*`.

## 2026-12-31 — 16MP `(6,6,3,1)` completed

- Training 08:03:33 → 13:35:15; auto-eval completed at 15:51:49.
- Result: 9-benchmark average 51.81; macro retention 80.7%; high-res retention 75.8%.
- This is the current best K16 allocation.

## 2026-12-31 — 16MP `(5,4,4,3)` completed

- Training 2026-12-31 16:51:10 → 22:09:58; auto-eval completed 2027-01-01 00:27:40.
- Result: average 47.48; macro retention 74.3%; high-res retention 60.8%.

## 2027-01-01 — 16MP `(6,6,2,2)` completed

- Training 00:36:27 → 06:03:19; auto-eval completed at 08:21:12.
- Result: average 49.18; macro retention 76.8%; high-res retention 69.8%.
- Below `(6,6,3,1)` on 8 of 9 benchmarks.

## 2027-01-01 — 16MP `(1,3,6,6)` completed

- Training 08:29:31 → 13:51:32; auto-eval completed at 16:08:46.
- Result: average 38.81; macro retention 62.5%; high-res retention 50.0%.
- The deep-heavy mirror is much worse than uniform K16 on every aggregate.

## 2027-01-01/02 — 16MP `(6,5,4,1)` completed

- Training 2026-12-31 16:59:00 → 2027-01-01 22:30:29; auto-eval completed at 00:48.
- Result: average 50.79; macro retention 79.2%; high-res retention 71.5%.
- Below `(6,6,3,1)` (51.81 / 80.7%), so the local allocation search did not produce a better point.

## 2027-01-02 — trainable-merger `(6,6,3,1)` and uniform control

- Added trainable-merger support to `train_visual_cached.py` and merger-state loading through `compressed_visual_merger.py`; a single-stage smoke test confirmed that `merger_state_dict` is saved.
- Trainable-merger `(6,6,3,1)`: training 2027-01-02 00:48:30 → 06:28:18; auto-eval completed at 08:43:02.
- Result: average 51.22; macro retention 79.8%; high-res retention 73.7%. This is slightly below the frozen-merger `(6,6,3,1)` result (51.81 / 80.7% / 75.8%).
- Uniform trainable-merger control: training 08:43:02 → 14:06:47; auto-eval completed at 16:21:34.
- Uniform trainable-merger final result: average 47.51; macro retention 74.3%; high-res retention 58.2%. This is slightly above frozen uniform (47.12 / 74.0% / 56.3%), but `(6,6,3,1)` with frozen mergers remains the best overall model.

## Current canonical decisions

1. The main evaluation set is 9 benchmarks; OCRBench and POPE are excluded.
2. Base-1MP and HR-16MP are separate protocols. The current fixed-K allocation study uses HR-16MP with the 31,550-image high-res variant.
3. Macro retention means the mean of the nine per-benchmark retention percentages.
4. The WRP-global `(6,6,3,1)` run is archived as exploratory, not as B3.
5. B4, as originally worded, duplicates the uniform K16 setting and has not been run.
6. The K16 30K/4-epoch run is historical and not part of the main comparison.
7. High-resolution claims require 16MP training/evaluation or an explicitly labelled cross-resolution test.
8. The FFN expertization side line is parked.
9. The final 16MP training protocol is locked to the 31,550-image high-res subset.
10. All 16MP allocation runs use first-k initialization, frozen mergers, and a single seed (20261228); trainable merger is a separate ablation.
11. The original 13-point local sweep was not completed; the current allocation evidence is from six frozen-merger points plus one trainable-merger ablation.

## Open issues

- The best current K16 point `(6,6,3,1)` is still below B0, and all results are single-seed.
- No budget-matched B3, direct-cut/no-recovery baseline, or 16MP efficiency result has been run.
- The interface-preservation contribution has not been isolated from student replacement and local feature supervision.
- No second DeepStack backbone has been tested.
- The synthetic data generator and 112K QA generator are not included in this public snapshot.
