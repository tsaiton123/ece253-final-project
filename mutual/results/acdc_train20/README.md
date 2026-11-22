# ACDC night/train — fixed 20-image pilot

Team Helicopter · Shared Exposure/Reflection Evaluation · ECE 253

Executed notebook: [02_acdc_train_benchmark.ipynb](../../02_acdc_train_benchmark.ipynb).

All 20 selected train images were evaluated with five branches and four fixed SAM 3 prompts (400 actual prompt predictions). No model was trained, and no validation/test images were used.

## Pooled results

| Branch | mIoU (%) | Change vs. Original (pp) | Car IoU | Building IoU | Traffic light IoU | Traffic sign IoU* |
|---|---:|---:|---:|---:|---:|---:|
| original | 61.44 | 0.00 | 87.46 | 71.63 | 55.26 | 31.42 |
| a_global | 62.54 | 1.10 | 87.49 | 75.72 | 55.52 | 31.44 |
| b_local | 62.83 | 1.39 | 87.45 | 75.72 | 55.49 | 32.65 |
| lb_half | 60.95 | -0.49 | 87.21 | 72.93 | 55.50 | 28.17 |
| lb_full | 59.12 | -2.32 | 86.21 | 59.97 | 63.43 | 26.88 |

* GT covers traffic signs; the fixed SAM prompt remains the broader `sign`.

The headline score sums all image confusion matrices before calculating class IoUs. Per-image means are diagnostics, not the aggregate score. These are project-class semantic scores, not instance mAP or the official ACDC 19-class benchmark.

## Fixed protocol

- Four frames from each of five training sequences; seed 253, one draw per temporal quartile. No image/label/prediction content was used to select frames. The sequence-balanced sample is exploratory, not a random image-weighted estimate of the full train split.
- All preprocessing outputs and masks retain the native 1920 × 1080 grid. SAM internal resizing, checkpoint, prompts and thresholds are identical across branches.
- Exposure A/B use gamma 0.85, highlight strength 1, knee 0.75; B uses guided radius 16 and regularization 0.001. Li–Brown uses lambda 50, threshold 0.05, three iterations, Eq. 9 offset, strengths 0.5/1.0. No accuracy-based tuning was performed.
- Prediction score threshold 0.5 and mask threshold 0.5; raw candidates retained from 0.01. Highest score wins at overlapping pixels, with deterministic later-instance tie breaking.
- Ignore only GT labelTrainIds 255. Other labeled semantic classes can produce false positives. A class with zero pooled union is N/A.
- Runtime uses one pass without warmup. Shared reflection decomposition is reported separately in the raw run; each branch summary includes its standalone decomposition cost.
- ACDC night capture is in front of the windshield. Reflection branches measure transfer to night scenes, not demonstrated windshield-reflection removal. No clean RGB references are used, so no PSNR/SSIM is reported.

## Files

- `selection.json`: frozen image membership and input/GT hashes.
- `summary.csv`: pooled scores, deltas and timing.
- `per_image.csv`: image-level diagnostics.
- `ground_truth_support.csv`: target pixels and class presence.
- `metrics.json`: complete confusion counts, per-sequence scores, policies and model/environment provenance.
- `figures/`: aggregate chart, full selection contact sheet and one preselected example per sequence.
- `latest_run.json`: pointer to the local raw run. Prepared images and NPZ masks stay in ignored `outputs/`.

Qualitative examples use the first sampled frame of each sequence, without ranking methods or selecting favorable outcomes.

## Verification

All 100 prepared input hashes, 400 prediction hashes, selected source images, semantic GT and experiment settings passed verification. Per-image confusion counts were checked against independent Boolean pixel counts. The first real frame, across all five branches, also matched the existing single-image scorer exactly. Seven synthetic sampling/scoring/cache tests and four existing single-image semantic tests passed.

NumPy emitted divide-by-zero/overflow/invalid matmul warnings during the original execution's exposure luma calculation. All output images remained finite and bounded. An independent scalar weighted-sum calculation on all 20 source frames matched the matrix result exactly (maximum absolute difference 0). The original notebook archived with the relocation provenance retains the warnings; `luma_crosscheck.json` preserves the checks. Cached replay does not repeat preprocessing.

Raw run: `outputs/mutual/acdc_train20/20261122T041150_848588Z`.

The runner, notebook, selection and results were relocated into `mutual/`. The move changes paths only; all 400 prediction files and numerical results are preserved. The shared notebook was replayed successfully with zero new model calls; all numerical results and seven figure files are identical. See [relocation.json](relocation.json) for the migration record. The raw run's `provenance/pre_mutual_relocation/` directory preserves the original execution sources and metadata.

Sources: [ACDC](https://acdc.vision.ee.ethz.ch/overview), [Cityscapes labels](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py).
