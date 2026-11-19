# Shared midterm-report inference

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
