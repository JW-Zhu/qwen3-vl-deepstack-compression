# Data

No training images, benchmark datasets, predictions, or model checkpoints are redistributed in this repository. The experiment code expects the following local layout.

## Training data (`VLM_DATA_DIR`)

The current synthetic corpus is generated in-house and is not included here.

```text
data/train_v3/
  images.jsonl           # 32,000 records: 28,992 train + 3,008 validation
  qa.jsonl               # 112,000 generated QA records; not used by visual-only training
  images/
    <family>/<image>.png
```

Relevant record fields include `id`, `family`, `image`, `width`, `height`, `split`, `qa_count`, and `qa_ids`. The eight families are text, chart, document, science, diagram, scene3d, spatial and natural.

The 32K corpus contains 1,000 images with a maximum dimension of at least 1,500 pixels. Under Base-1MP these are downscaled by the image processor; under HR-16MP they are not.

The generator code and generated assets are not part of this public snapshot.

### Final 16MP high-resolution subset (locked)

The final 16MP protocol is locked to a derived manifest with 31,550 images: 28,542 train / 3,008 validation, containing the 500 2K images and 50 of the 500 4K images. The 450 dropped 4K IDs and the deterministic selection are recorded in [`results/configs/hr50_selection.json`](../results/configs/hr50_selection.json). All training images can be reached through the original `train_v3/images/` directory.

```text
data/train_v3_hr50/
  images.jsonl           # 31,550 records: 28,542 train + 3,008 validation
  hr50_selection.json    # same selection record (also in results/configs/)
  images -> ../train_v3/images
  qa.jsonl -> ../train_v3/qa.jsonl
```

## External evaluation data (`VLM_EXTERNAL_TEST_DIR`)

The 9-benchmark main set uses these local assets:

```text
data/external_test/
  ChartQA/test/test-00000-of-00001.parquet
  AI2D/test/test-0000{0,1}-of-00002.parquet
  MMStar/test/mmstar.parquet
  RealWorldQA/test/test-0000{0,1}-of-00002.parquet
  HallusionBench/test/image-00000-of-00001.parquet
  HRBench4K/hr_bench_4k.tsv
  VStarBench/VStarBench.tsv
  MMBench/MMBench_DEV_EN_V11.tsv
  MMMU/MMMU_DEV_VAL.tsv
```

OCRBench and POPE assets are not part of the main protocol. The external benchmark datasets and the `lmms-eval`/VLMEvalKit evaluation code are subject to their original licenses; users must obtain them separately.

The local evaluation scripts load `lmms-eval` task utilities from `LMMS_EVAL_ROOT` (default: `vendor/lmms-eval-main`). That dependency is not bundled.
