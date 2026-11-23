# Shared preprocessing experiments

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
CVAT export. No supplementary annotation is required. All five preprocessing
branches must share this selection and five prompts. This is a dataset update;
it does not add a completed 57-image inference run.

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

ACDC night images were captured in front of the windshield. The Li–Brown result
on that image demonstrates transfer to public night data, not confirmed removal
of windshield reflections. Parameters are copied from the existing pilots and
are not tuned to make these two examples look better.

Sources: [ACDC](https://acdc.vision.ee.ethz.ch/overview),
[Cityscapes labels](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py),
[Yun-Tong's exposure method](../yun_tong/exposure/README.md), and
[Gary's Li–Brown implementation](../gary/reflection/README.md).
