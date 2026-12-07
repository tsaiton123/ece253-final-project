# Notebook 07: local filter sensitivity at a fixed tone curve

The run covers 5 frames × radius 16 / 32 / 64 × regularization 0.001 / 0.01 / 0.1. It produced:

- **45 local outputs**;
- 45 float64 bases;
- 30 control and diagnostic figures.

Five Original images and five Global controls with the same curve are also saved.

- **Source run:** `20261116T230412_794262Z`.
- **Links:** [executed notebook 07](../../yun_tong/notebooks/07_local_filter_sensitivity.ipynb) · [config](../../yun_tong/configs/local_sensitivity.json) · [runner](../../yun_tong/local_sensitivity.py).

## Fixed and varied settings

- **Fixed:** gamma 0.85, a = 2, knee 0.75, numerical epsilon 1e-6.
- **Varied:** only the guided-filter radius and regularization.
  - r = 16, reg = 0.001 (top left) is notebook 06's local setting; it is not the identity.
  - reg = 0.1 is a strong-smoothing contrast, not a chosen default.
  - Regularization is defined on the squared [0, 1] brightness scale, separately from epsilon.
- **Inputs:** the same five frames. The original images, GT, review, notebook 06 and earlier inference are unchanged.
- **Scope:** **no SAM inference, no AP and no best setting.**

## Previews

- **Grid layout:** rows are radius 16, 32 and 64; columns are regularization 0.001, 0.01 and 0.1. The base image is an intermediate representation, not the image sent to the model.
- **Colour scales:** each kind of difference map uses one symmetric scale across all 45 cases. B − Y uses ±198, Local − Original ±70 and Local − Global ±60.
- **Grayscale base:** fixed to 0–255.

| Frame | Controls | Local RGB | Base B | B − Y | Local − Original | Local − Global |
|---|---|---|---|---|---|---|
| img6078_08s | [fig](previews/01_controls.jpg) | [fig](previews/01_rgb.jpg) | [fig](previews/01_base.jpg) | [fig](previews/01_base_delta.jpg) | [fig](previews/01_output_delta.jpg) | [fig](previews/01_global_delta.jpg) |
| img6078_27s | [fig](previews/02_controls.jpg) | [fig](previews/02_rgb.jpg) | [fig](previews/02_base.jpg) | [fig](previews/02_base_delta.jpg) | [fig](previews/02_output_delta.jpg) | [fig](previews/02_global_delta.jpg) |
| img6079_41s | [fig](previews/03_controls.jpg) | [fig](previews/03_rgb.jpg) | [fig](previews/03_base.jpg) | [fig](previews/03_base_delta.jpg) | [fig](previews/03_output_delta.jpg) | [fig](previews/03_global_delta.jpg) |
| img6080_16s | [fig](previews/04_controls.jpg) | [fig](previews/04_rgb.jpg) | [fig](previews/04_base.jpg) | [fig](previews/04_base_delta.jpg) | [fig](previews/04_output_delta.jpg) | [fig](previews/04_global_delta.jpg) |
| img6088_04s | [fig](previews/05_controls.jpg) | [fig](previews/05_rgb.jpg) | [fig](previews/05_base.jpg) | [fig](previews/05_base_delta.jpg) | [fig](previews/05_output_delta.jpg) | [fig](previews/05_global_delta.jpg) |

These previews are downscaled JPEGs; full PNGs and float64 NPZ bases are kept locally. `show_local(1, "rgb", full_resolution=True)` in the notebook shows a full-resolution figure.

## Results

Each value is an equal-weight average over the five frames. MAE and region brightness are on a 0–255 scale.

- Dark regions are pixels with Original Y < 25.5.
- Bright regions are pixels with Original Y > 191.25.

| radius | regularization | Base MAE | RGB vs global | RGB clip % | Dark Y | Bright Y |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.001 | 0.985 | 0.234 | 0.149 | 14.53 | 205.31 |
| 16 | 0.01 | 2.446 | 0.567 | 0.202 | 14.25 | 207.65 |
| 16 | 0.1 | 4.622 | 0.994 | 0.489 | 13.94 | 211.95 |
| 32 | 0.001 | 1.058 | 0.250 | 0.152 | 14.49 | 205.42 |
| 32 | 0.01 | 3.106 | 0.720 | 0.230 | 14.16 | 209.09 |
| 32 | 0.1 | 6.631 | 1.400 | 0.661 | 13.77 | 215.04 |
| 64 | 0.001 | 1.128 | 0.266 | 0.153 | 14.44 | 205.37 |
| 64 | 0.01 | 3.913 | 0.916 | 0.253 | 14.00 | 210.28 |
| 64 | 0.1 | 9.580 | 1.983 | 0.780 | 13.57 | 218.49 |

**RGB clip %** is the fraction of pixels with any channel above 1 before clipping. It is not a segmentation score.

Full data: [45-row diagnostics](local_diagnostics.csv), [Original and Global controls](controls.csv) and [provenance and verification](summary.json).

## Interpretation

- **Radius alone matters little.** Going from radius 16 to 64 at reg = 0.001 raises RGB vs global only from 0.234 to 0.266.
- **Regularization matters more.** At r = 64, reg = 0.1, the base MAE is 9.580 and RGB vs global is 1.983, compared with 0.985 and 0.234 for the original setting.
- **A larger difference is not better highlight handling.**
  - The mean bright-region brightness rises from 205.31 to 218.49.
  - RGB clipping rises from 0.149% to 0.780%, versus 0.142% for Global.
- **Why highlights get brighter.** Stronger smoothing lowers the base around some light sources. That raises the gamma gain on the base and can push it below the highlight knee. Once the relative detail is added back, the light sources end up brighter. Higher regularization is therefore not a de-glow method.
- **No winner.** Segmentation was not tested in this round.

## Verification

- **Replay:** `RUN_CPU=False` was tested in a fresh kernel without loading Torch.
  - `RUN_CPU=True` rebuilds every output in a new run.
  - `RUN_CPU=False` reads the saved results and verifies the code, config and figure hashes.
- **Checks:** all of these passed:
  - the 45 identity checks;
  - the 10 Global/Local PNG hashes shared with notebook 06;
  - the five-frame luma check against independent per-channel arithmetic.
- **NumPy warnings:** the matmul warnings are recorded in the summary. Their cause was not identified.
