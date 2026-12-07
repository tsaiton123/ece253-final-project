# Notebook 06: full proposal parameter grid (CPU preview)

The grid covers 5 development frames × global/local × 9 settings:

- **90 full-resolution exposure outputs**;
- 10 RGB 3×3 grids and 10 luma-difference 3×3 grids.

- **Source run:** `20261116T201634_045222Z`.
- **Entry point:** [notebook 06, sections 8–11](../../yun_tong/notebooks/06_classical_exposure.ipynb). Section 8 runs without the model.
- **Runner:** [classical_grid.py](../../yun_tong/classical_grid.py).

## Conditions

- **Grid:** gamma 0.85 / 1 / 1.15; a 0 / 1 / 2; knee 0.75.
- **Local filter:** radius 16, regularization 0.001, epsilon 1e-6. The filter itself was not tuned.
- **Images and algorithms:** the same five frames, A/B algorithms and RGB quantization as the first round.
- **Scope:** **this grid ran no SAM inference.** It produces no AP, best setting or test score. The 80 SAM results earlier in the notebook belong to the single fixed setting only.

## How to read the grids

- **Grid layout:** rows are gamma 0.85, 1 and 1.15; columns are a = 0, 1 and 2.
  - Row 2, column 1 is the identity (original pixels).
  - The a = 0 column is gamma-only.
- **Difference maps:** they show processed luma minus original luma, as display-encoded luma on a 0–255 scale (not EV).
  - All 90 maps share one **−27 to +27** colour scale: red is brighter, blue darker, white unchanged.
- **Previews:** the files here are downscaled JPEGs. Differences and statistics are computed on the full uint8 PNGs.
- **Full resolution:** `show_grid(index, "global" | "local", "rgb" | "delta", full_resolution=True)` in the notebook shows the full-resolution grid.

| Frame | Global RGB | Local RGB | Global ΔY | Local ΔY |
|---|---|---|---|---|
| img6078_08s | [preview](previews/01_global_rgb.jpg) | [preview](previews/01_local_rgb.jpg) | [diff](previews/01_global_delta.jpg) | [diff](previews/01_local_delta.jpg) |
| img6078_27s | [preview](previews/02_global_rgb.jpg) | [preview](previews/02_local_rgb.jpg) | [diff](previews/02_global_delta.jpg) | [diff](previews/02_local_delta.jpg) |
| img6079_41s | [preview](previews/03_global_rgb.jpg) | [preview](previews/03_local_rgb.jpg) | [diff](previews/03_global_delta.jpg) | [diff](previews/03_local_delta.jpg) |
| img6080_16s | [preview](previews/04_global_rgb.jpg) | [preview](previews/04_local_rgb.jpg) | [diff](previews/04_global_delta.jpg) | [diff](previews/04_local_delta.jpg) |
| img6088_04s | [preview](previews/05_global_rgb.jpg) | [preview](previews/05_local_rgb.jpg) | [diff](previews/05_global_delta.jpg) | [diff](previews/05_local_delta.jpg) |

## Observations

- **gamma = 0.85:** mean ΔY is about +9, a broad brightening. Increasing a pulls down some highlights.
- **gamma = 1, a = 0:** both methods reproduce the original exactly. With a > 0, the changes are mostly darker highlights.
- **gamma = 1.15:** mean ΔY is about −7.4 to −7.7, a broad darkening, not only of the lights.
- **Global vs local:** the mean absolute RGB difference between them is 0 to about 0.234/255. At a fixed radius and regularization, the two stay very close.
- **What this shows:** these are changes to the image, not measures of segmentation accuracy. No setting was chosen or excluded by eye.

## Numeric summary

Each value is an equal-weight average over the five frames.

- **brighter %** is the share of pixels with ΔY > 1.
- **darker %** is the share with ΔY < −1.
- The remaining pixels changed by at most one luma level.

| method | gamma | a | mean ΔY | brighter % | darker % |
|---|---:|---:|---:|---:|---:|
| global | 0.85 | 0 | +9.454 | 99.77 | 0.00 |
| global | 0.85 | 1 | +9.209 | 97.87 | 1.39 |
| global | 0.85 | 2 | +8.963 | 96.78 | 2.56 |
| global | 1 | 0 | +0.000 | 0.00 | 0.00 |
| global | 1 | 1 | -0.156 | 0.00 | 3.09 |
| global | 1 | 2 | -0.315 | 0.00 | 3.69 |
| global | 1.15 | 0 | -7.430 | 0.00 | 98.97 |
| global | 1.15 | 1 | -7.539 | 0.00 | 99.08 |
| global | 1.15 | 2 | -7.651 | 0.00 | 99.09 |
| local | 0.85 | 0 | +9.462 | 99.79 | 0.00 |
| local | 0.85 | 1 | +9.224 | 97.97 | 1.32 |
| local | 0.85 | 2 | +8.984 | 96.94 | 2.43 |
| local | 1 | 0 | +0.000 | 0.00 | 0.00 |
| local | 1 | 1 | -0.150 | 0.00 | 2.92 |
| local | 1 | 2 | -0.303 | 0.00 | 3.49 |
| local | 1.15 | 0 | -7.434 | 0.00 | 98.32 |
| local | 1.15 | 1 | -7.539 | 0.00 | 98.40 |
| local | 1.15 | 2 | -7.645 | 0.00 | 98.40 |

| gamma | a | mean RGB difference, global vs local |
|---:|---:|---:|
| 0.85 | 0 | 0.1895 |
| 0.85 | 1 | 0.2102 |
| 0.85 | 2 | 0.2340 |
| 1 | 0 | 0.0000 |
| 1 | 1 | 0.0194 |
| 1 | 2 | 0.0391 |
| 1.15 | 0 | 0.1196 |
| 1.15 | 1 | 0.1225 |
| 1.15 | 2 | 0.1373 |

Full data: [90-row image diagnostics](image_diagnostics.csv), [45-row global/local comparison](global_local_comparison.csv) and [settings and verification record](summary.json).

## Verification

- **Output format:** all 90 outputs are the same size and finite, computed in float32 in [0, 1], then rounded to RGB uint8 PNG.
- **Reproduction:** all 10 identity cases match pixel for pixel. The 15 PNG hashes shared with the first round match exactly.
- **NumPy warnings:** the matmul warnings are recorded in the summary; the algorithm was not changed to hide them.
- **Hashes:** `summary.json` stores the hashes of all 90 PNGs, the full-resolution figures and the JPEG previews. Only the lightweight previews, CSVs and records are in Git.
