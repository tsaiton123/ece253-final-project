# Shared preprocessing experiments

## Current work: combined exposure/reflection — December 4, 2026

The seven-condition train400, val106 and self57 runs are complete. The next
experiment is [06_combined_pipeline_benchmark.ipynb](06_combined_pipeline_benchmark.ipynb):
**Exposure B → Li–Brown 0.5** and **Li–Brown 0.5 → Exposure B**, with components
selected from the frozen train400 ranking. It adds **848 + 570 = 1,418** SAM
class queries on val106 and self57, while keeping Original/B/R reference scores.
There are no combined semantic scores yet; CPU previews are preprocessing only.

Defaults prepare a four-image CPU smoke check without SAM. Gary should enable
`RUN_INFERENCE=True` in the existing CUDA environment, complete and replay the
36-query smoke check, then set `SMOKE_TEST=False` for full coverage. Details are in
[the combined-method handoff](DATA_SHARING_PIPELINE.md#combined-exposure-and-reflection-extension-december-4-2026).
Raw self57 archived targets are required, so all five conditions share identical GT.
This is a post-hoc extension after the original val review; no tuning or claims
of a new blind validation study. Historical progress notes below retain their
original dates and may describe pauses that have since been resolved.

Gary: use the [AI-method integration and run handoff](DATA_SHARING_PIPELINE.md#6-garys-ai-method-and-shared-benchmark-handoff)
for setup, the exact adapter/runner changes and cache-transfer requirements.
That earlier integration and the seven-condition inference have now completed.

## Primary evaluation metric — 2026-11-23

Future self-collected and ACDC comparisons use **per-class semantic IoU and pooled mIoU**. Instance counts are diagnostics, and mask AP is optional secondary analysis. See the [adopted semantic evaluation plan](../evaluation/semantic_evaluation_plan.json) for overlap, threshold, class-scope, ignore and aggregation rules. The existing ACDC scorer already follows the intended prediction merging and pooled aggregation. All 57 self-collected GT maps have now been derived with explicit foreground/ignore rules; independent annotation review remains pending. [Notebook 08](../yun_tong/notebooks/08_exposure_slot_demo.ipynb) scores its two saved four-branch examples with the shared [semantic utilities](../evaluation/semantic.py), without new inference. Integration into full-manifest comparisons remains pending. Historical metrics below retain their original definitions and have not been recomputed.

## Self-collected dataset selection

See [the sharing and experiment pipeline](DATA_SHARING_PIPELINE.md) to build the
portable annotated dataset ZIP, transfer it via Drive, and verify Gary's copy.
`scripts/dataset_package.py` materializes all image links and includes a standalone
verifier in the release; downloading the data does not automatically run inference.

The current self-collected dataset is fixed at **57 annotated images** (41 road,
16 helicopter), with 524 polygons across car, building, traffic light, sign and
tree. [The active manifest](../data/road_v1/active_dataset.json) records the exact
membership and hashes; local inputs are in `data/road_v1/text/batch_001_57/`.
The user excluded `video02_candidates__000000.png` because it was absent from the
CVAT export. No supplementary annotation is required. All compared preprocessing
branches must share this selection and five prompts. This is a dataset update;
it does not add a completed 57-image inference run.

## Full ACDC night/train — Notebook 03

Open [03_acdc_train400_benchmark.ipynb](03_acdc_train400_benchmark.ipynb) with
**Python (SAM 3 demos)**. Its configured scope covers all **400 training images**
with **Original / Exposure A / Exposure B / Li–Brown 0.5 / Li–Brown 1.0 /
Exposure-slot** and four SAM prompts: **2,400 branch inputs and 9,600 prompt
predictions**. This is a training/development benchmark; val/test images are not
opened. **Current status (2026-11-23): paused at the user's request, awaiting
Gary's AI-based branch.** The later full run prepared all 2,400 inputs and saved
1,655/9,600 predictions before a KeyboardInterrupt. The kernel is idle. Those
artifacts remain unchanged for compatible reuse after the comparison is extended.
There is no complete train400 score.

Defaults are `RUN_PIPELINE=False` (paused), `REUSE_PILOT=True`, `FORCE_NEW_RUN=False`, and
`SMOKE_TEST=False`. The current compatible train20 cache can supply 400 prompt
predictions, leaving 9,200 to execute. Cache reuse requires matching data,
settings, implementations, model/processor, runtime packages and backend. Missing
or incompatible optional caches lead to fresh inference; corrupted artifacts
raise an error. The original pilot files are preserved. Only run one kernel
against a given run at a time.

After the pending method integration, resume under a verified compatible
configuration with `FORCE_NEW_RUN=False`; changed method sets require an explicit
cache migration rather than bypassing provenance checks.
Preprocessing saves each branch image, inference saves each prompt, and scoring
saves each image/branch confusion matrix. Completed artifacts are verified before
reuse. Incomplete prediction coverage cannot produce a full-dataset score.
`SMOKE_TEST=True` uses two fixed train frames in a separate output directory;
it never replaces full train400 exports. `RUN_PIPELINE=False` rescans and rescores
an already complete local run without loading either model for inference; local
checkpoint/data files are still required for integrity checks.

- Runner: [acdc_train400.py](acdc_train400.py).
- Fixed settings: [configs/acdc_train400.json](configs/acdc_train400.json).
- All 400 image/GT hashes: [configs/acdc_train400_selection.json](configs/acdc_train400_selection.json).
- Raw runs and progress log: `outputs/mutual/acdc_train400/<run>/`.
- Completed exports: `mutual/results/acdc_train400/` — pooled/per-class IoU,
  per-image diagnostics, per-sequence scores, support counts, charts and five
  qualitative examples chosen before inference.

Scores pool native-grid confusion counts over all 400 frames before computing
IoU/mIoU. Thresholds and GT mapping match notebook 02. No instance AP, tree score,
official 19-class score or clean-target image-quality score is claimed. Based on
the earlier pilot, SAM alone can take several hours on this Mac, with additional
mask compression/scoring/I/O. Keep the computer awake; partial work is resumable.

Validation: all 400 RGB/GT pairs passed native-size/hash checks. A separate real
MPS smoke run completed all 10 notebook code cells on two training images:
12 branch inputs, 28 fresh SAM prompts and 20 reused prompts. The five reused
branch scores exactly matched the pilot. A second Run All made zero new model
calls; plots were inspected and 15 split/cache/coverage/scoring tests passed.
See [validation.json](results/acdc_train400/validation.json). Smoke scores are
implementation checks and are not exported as full-dataset results.

### Paused-run analysis: 53 matched frames

At the user-requested pause, **53 frames had all six branches and all four prompts
complete**. These are the completed-frame intersection, not every frame with any
saved prediction. The incomplete next frame and cached-only frames were excluded
from all six methods equally. All 53 come from **GOPR0351**, selected by execution
progress rather than scores; neighboring frames are correlated. This is a
single-sequence partial development result, not the full400 benchmark or an
independent 53-scene test.

| Method | Pooled mIoU (%) | Change vs. Original (pp) |
|---|---:|---:|
| Original | 61.39 | 0.00 |
| Exposure A | 61.72 | +0.33 |
| Exposure B | 62.13 | +0.73 |
| Li–Brown 0.5 | 58.55 | −2.84 |
| Li–Brown 1.0 | 48.55 | −12.84 |
| Exposure-slot | 61.54 | +0.15 |

All six means include the same four classes. GT class presence is car 53/53,
building 52/53, traffic light 12/53 and sign 52/53. Scores pool confusion counts
before computing IoU. Analysis used **zero new model calls**, verified all
**1,272 saved prediction files**, checked TP/FP/FN independently and preserved
the interrupted source run's summary and artifact hashes.

- **Exposure B** improves all four class IoUs in this subset, especially building
  (+1.04 pp) and sign (+1.39 pp). Building has both fewer false-positive and fewer
  missed pixels. It also ranked highest among the five classical branches on the
  earlier fixed 20-frame/five-sequence pilot (62.83%, +1.39 pp).
- **Exposure-slot** has a small net gain (+0.15 pp), below B on these matched
  frames. Sign improves +1.25 pp primarily through fewer false-positive pixels,
  while building falls −1.06 pp with 315,847 additional false-positive pixels.
  Learned enhancement has not yet shown an advantage over B in this comparison.
- **Li–Brown 1.0** loses building/light/sign coverage in this sequence: IoU changes
  are −14.62 / −17.80 / −18.11 pp. Sign false-negative pixels increase from
  117,792 to 212,590. This measures downstream segmentation on these night images;
  it does not establish reflection-removal quality or invalidate the method on
  self-collected reflection scenes. Its traffic-light change was positive on
  the earlier 20-image pilot, illustrating the importance of scene composition.

Do not compare the raw score levels across the 20- and 53-frame subsets, merge
them without deduplicating shared frames, or claim statistical significance from
the small gains. Gary's AI method remains pending. Self-collected full57 scoring
also remains pending; the previous one-frame Exposure-slot dashboard/car false
positive is a useful qualitative failure case, not a dataset-level ranking.

Artifacts: [score table](results/acdc_train400_partial/summary.csv),
[analysis chart](results/acdc_train400_partial/matched53_analysis.png),
[per-class counts, provenance and limitations](results/acdc_train400_partial/analysis.json),
and [fixed matched selection](results/acdc_train400_partial/selection.json).
The CPU-only reproduction script is archived with the separate local analysis
under `outputs/mutual/acdc_train400_partial/`; the source inference run was not
modified. Resume inference only after the pending method integration.

## ACDC training pilot — Notebook 02

Open [02_acdc_train_benchmark.ipynb](02_acdc_train_benchmark.ipynb) for the completed 20-image ACDC night/train experiment. It compares Original, Yun-Tong's exposure A/B, and Gary's Li–Brown strengths 0.5/1.0 using frozen SAM 3. The fixed sample contains four frames from each of five training sequences, selected with seed 253 across temporal quartiles. No validation/test images are used.

Run with the existing **Python (SAM 3 demos)** kernel. `RUN_SAM3=True` executes missing predictions and reuses verified completed predictions. `RUN_SAM3=False` evaluates a completed local run without loading the model. `FORCE_NEW_RUN=True` starts fresh inference while retaining the image selection. `SAM3_MODEL_DIR` and `SAM3_DEVICE` can override the existing local checkpoint and backend.

- Runner: [acdc_benchmark.py](acdc_benchmark.py).
- Frozen selection: [configs/acdc_train20_selection.json](configs/acdc_train20_selection.json).
- Results and figures: [results/acdc_train20/README.md](results/acdc_train20/README.md).
- Raw inputs, masks and execution provenance: `outputs/mutual/acdc_train20/` (local only).

All 400 prompt predictions were completed. Scores are **pooled project-class semantic mIoU**, not instance mAP or official ACDC 19-class scores. The notebook documents the broad `sign` versus traffic-sign GT mismatch, overlap/ignore policies, class support, per-sequence results and runtime limits. This is an exploratory training subset.

This shared experiment was relocated from Yun-Tong's workspace without new model inference. [relocation.json](results/acdc_train20/relocation.json) records path changes and preserved hashes; the raw run archives the original execution notebook, runner and metadata. Each person's preprocessing implementation remains in their own workspace.

## Midterm two-image inference — Notebook 01

Open [01_midterm_two_image_inference.ipynb](01_midterm_two_image_inference.ipynb)
with the existing **Python (SAM 3 demos)** kernel and Run All. The notebook is in
English and uses the project implementations for both preprocessing methods.

Selected images:

- Self-collected: `img6078_27s__000000.png` (development pilot).
- ACDC: `GOPR0351_frame_000233_rgb_anon.png` (`night/train`).

The notebook performs 40 fresh SAM 3 calls: two images, five input branches and
four prompts. The five branches are Original, exposure A, exposure B, Li–Brown
strength 0.5 and strength 1.0. Original is shared within the same run and appears
in both the exposure and reflection figures.

The committed notebook contains a completed run and all four embedded figures.
[validation.json](validation.json) records 40 actual inference pairs, verified
mask dimensions and hashes, and an independent luma calculation check for the
NumPy warnings retained in the notebook. Full datasets, checkpoints and raw local
run files are not included in the repository.

Four final report figures are exported to `figures/`:

1. `self_collected_exposure.png`: GT / Original / A / B.
2. `self_collected_reflection.png`: GT / Original / strength 0.5 / strength 1.0.
3. `acdc_exposure.png`: GT / Original / A / B.
4. `acdc_reflection.png`: GT / Original / strength 0.5 / strength 1.0.

Predicted masks appear on each processed image; GT appears on the original.
Class colors and thresholds are identical throughout. Portrait images use a
single row. Both four-panel landscape figures use a 2×2 layout to keep
the masks legible. Image aspect ratios are preserved.

The reflection figures were updated to include Original using the same saved,
hash-verified predictions as the exposure figures. Rendering, display and
verification cells were rerun; the original inference log is retained. This
layout update did not require new model inference or change any predictions.

`report_inference.py` contains reusable preprocessing, inference, rendering and
verification functions. Every fresh run saves full-resolution inputs, per-prompt
masks, scores, input/model hashes and environment information under
`outputs/mutual/midterm/`. `latest_run.json` points to the latest run. Set
`RUN_SAM3=False` to display an already completed local run without model loading.

The notebook defaults to available MPS, CUDA, then CPU. `SAM3_DEVICE` and
`SAM3_MODEL_DIR` can override the device and checkpoint path. It discovers either
`models/sam3` or a sibling `sam3-baseline/models/sam3` and uses local files only.

## Interpretation

The self-collected GT has two emitter-only traffic-light polygons and pending
human completeness review. ACDC GT is semantic segmentation, and its traffic-sign
category is narrower than the fixed `sign` prompt. The GT panels display only the
four project classes. This notebook does not compute AP or mIoU.

### Single-image quantitative results

Run `python -m mutual.evaluate_figure_metrics` from the repository root to
evaluate the same saved predictions without loading SAM 3. Results and their
definitions are in [metrics/two_image_metrics.json](metrics/two_image_metrics.json),
with a compact [CSV summary](metrics/two_image_summary.csv).

The self-collected frame uses provisional mask mAP over IoU 0.50:0.05:0.95,
averaging building, traffic light and sign; car has no GT and is N/A. The primary
score uses the existing emitter-reference ignore policy. Strict and drop modes
are also recorded. Annotation review is pending. AP ranks saved candidates from
the 0.01 candidate threshold, while the displayed panels use score >= 0.50.

The ACDC frame uses semantic mIoU over the project classes, merging displayed
instances by highest confidence per pixel. Car, building and traffic sign have
nonzero union; traffic light is absent from GT and predictions and is N/A.
Only labelTrainIds 255 is excluded. Predictions on other labeled semantic
classes can contribute false positives. SAM's broad `sign` prompt still differs
from ACDC's traffic-sign label. This is not the official ACDC 19-class score.

These metrics describe the two selected images only. The different metrics
must not be compared directly across datasets, and they do not establish
performance on a held-out dataset. The original inference notebook and its
validation record remain a record of the earlier qualitative run.

ACDC night images were captured in front of the windshield. The Li–Brown result
on that image demonstrates transfer to public night data, not confirmed removal
of windshield reflections. Parameters are copied from the existing pilots and
are not tuned to make these two examples look better.

Sources: [ACDC](https://acdc.vision.ee.ethz.ch/overview),
[Cityscapes labels](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py),
[Yun-Tong's exposure method](../yun_tong/exposure/README.md), and
[Gary's Li–Brown implementation](../gary/reflection/README.md).
## Self-collected five-class benchmark — completed and audited

Run [04_self_collected57_benchmark.ipynb](04_self_collected57_benchmark.ipynb) after
the [setup and smoke checks](DATA_SHARING_PIPELINE.md#7-run-the-self-collected57-five-class-benchmark).
This adds all seven frozen methods to the exact 57-image Drive release with
`car / building / traffic light / sign / tree`: 399 prepared inputs and 1,995
prompt predictions. Report 41 road/development and 16 helicopter/demo images
separately. The all57 pooled table is supplementary; GT remains provisional.
The notebook defaults to `RUN_PIPELINE=False`, `SMOKE_TEST=True` (70 predictions).
Gary completed all 1,995 predictions. The December 3 archive/raw-mask audit reproduces all 399 semantic maps and scores exactly from the saved run. See [the verification and val handoff](DATA_SHARING_PIPELINE.md#8-verified-self57-handoff-and-frozen-acdc-nightval106) for annotation-review limits and the three-pixel local GT-regeneration difference.

## ACDC night/val106 — ready for Gary

[05_acdc_val106_benchmark.ipynb](05_acdc_val106_benchmark.ipynb) pins all 106 official
night/val pairs and the seven development methods, with four original prompts.
The full run is 742 inputs / 2,968 predictions; two-image smoke is 56 predictions.
Defaults perform CPU data checks only. Complete the smoke/replay/full sequence in
the [handoff guide](DATA_SHARING_PIPELINE.md#gary-run-the-final-acdc-val-experiment).
Do not tune from val or import training caches. Real val GPU inference is pending.
