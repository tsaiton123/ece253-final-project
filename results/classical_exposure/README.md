# Notebook 06: classical exposure, first round

This round compares 5 frames × 4 conditions × 4 prompts, 80 combinations in all.

- **SAM 3 runs:** the 20 Original results from notebook 05b were reused after verification; the other **60 were new SAM 3 runs**.
- **Run:** `20261113T205534_987376Z`, on MPS with FP32 and eager attention.
- **Entry point:** the [executed notebook 06](../../yun_tong/notebooks/06_classical_exposure.ipynb).
- **Methods:** described in [the exposure README](../../yun_tong/exposure/README.md).

## Conditions

- **Conditions:** Original, gamma-only, A (global gamma + highlight curve) and B (local base/detail).
- **Fixed settings:**
  - gamma 0.85; highlight strength 1 and knee 0.75 for A and B; strength 0 for gamma-only.
  - B uses radius 16, regularization 0.001 and epsilon 1e-6.
- **Selection:** one pre-specified development setting, not tuned after seeing the results. This is not the nine-setting search.
- **Shared inputs:** all conditions use the same five 720×1280 frames, colour conversion and four prompts.
- **SAM 3 thresholds:** candidate 0.01, mask 0.5, display 0.5. No extra NMS or tracking.
- **Rounding:** exposure outputs are rounded to RGB uint8 lossless PNG before SAM 3. Original PNGs are used byte-for-byte.

## Checks

- **Identity cases:** all 10 real-frame cases (5 frames × A/B) passed. The maximum float32 error is 0, and the PNG pixels are identical.
- **Output range:** all outputs are finite, the same size, float32 and in [0, 1].
- **Replay:** `RUN_SAM3=False` was tested in a fresh kernel. The CPU exposure rerun, the verification of the 80 saved predictions and the figures all work without loading Torch or the model.
- **NumPy warnings:** NumPy 2.2.6 matrix multiplication raised divide/overflow/invalid warnings. An independent per-channel luma check matched exactly, and the input hashes reproduced. The warnings are kept in the notebook; their cause was not identified.

The counts below are **predictions with score ≥ 0.5**, not GT counts, recall or AP.

| Frame | prompt | Original | gamma-only | A | B |
|---|---|---:|---:|---:|---:|
| img6078_08s | car | 6 | 6 | 6 | 6 |
| img6078_08s | building | 3 | 3 | 3 | 3 |
| img6078_08s | traffic light | 0 | 0 | 0 | 0 |
| img6078_08s | sign | 3 | 3 | 3 | 3 |
| img6078_27s | car | 0 | 0 | 0 | 0 |
| img6078_27s | building | 2 | 2 | 3 | 3 |
| img6078_27s | traffic light | 5 | 5 | 5 | 5 |
| img6078_27s | sign | 5 | 5 | 5 | 5 |
| img6079_41s | car | 7 | 7 | 7 | 7 |
| img6079_41s | building | 0 | 0 | 0 | 0 |
| img6079_41s | traffic light | 0 | 0 | 0 | 0 |
| img6079_41s | sign | 9 | 7 | 7 | 7 |
| img6080_16s | car | 5 | 5 | 5 | 5 |
| img6080_16s | building | 3 | 4 | 4 | 4 |
| img6080_16s | traffic light | 2 | 2 | 2 | 2 |
| img6080_16s | sign | 14 | 14 | 14 | 14 |
| img6088_04s | car | 7 | 7 | 7 | 7 |
| img6088_04s | building | 1 | 1 | 1 | 1 |
| img6088_04s | traffic light | 0 | 0 | 0 | 0 |
| img6088_04s | sign | 2 | 2 | 2 | 2 |

In 17 of the 20 frame × class pairs, all four conditions have the same count. Equal counts do not mean equal masks, scores or object identities.

## Visual observations

- [Intersection building](comparisons/02_building.png): Original and gamma-only have 2 masks; A and B have 3. The extra mask is another section of the left building's facade, possibly the same building split in two.
- [Highway sign](comparisons/03_sign.png): Original has 9 masks; the other conditions have 7. A change in the total alone does not show improvement or regression.
- [Dashboard car](comparisons/04_car.png): all four conditions keep a large mask over the car interior (score about 0.537–0.540).
- [Intersection traffic light](comparisons/02_traffic_light.png): each condition has 5 masks, some still including blue-green glow.
- [Parking-lot sign](comparisons/05_sign.png): all conditions find the 2 commercial signs, which count as `sign` under protocol v0.4.

This round shows that the A/B and SAM 3 pipeline is reproducible. It does not show that A or B is more accurate: **no IoU, AP or mIoU was computed**. The dataset-level comparison is in [`mutual/`](../../mutual/README.md).

## Figures and diagnostics

**Signed luma-difference maps** (notebook 06, section 7): [frame 1](luma_differences/01_luma_difference.png), [intersection](luma_differences/02_luma_difference.png), [highway 1](luma_differences/03_luma_difference.png), [highway 2](luma_differences/04_luma_difference.png), [parking lot](luma_differences/05_luma_difference.png).

- **Layout:** each map shows the original in grayscale, followed by gamma-only, A and B minus the original. Values are display-encoded luma on a 0–255 scale.
- **Colour scale:** shared and centred at zero. Red means brighter, blue darker and white unchanged.
- **Files:** values are in [luma_difference_stats.csv](luma_differences/luma_difference_stats.csv) and hashes in [manifest.json](luma_differences/manifest.json).

"Local" means the brightness base is estimated from a neighbourhood, not that only an ROI is adjusted. There is no dark-region weight mask, so most of the frame gets brighter.

**Other files:**

- **Image comparisons:** [frame 1](comparisons/01_images.png), [intersection](comparisons/02_images.png), [highway 1](comparisons/03_images.png), [highway 2](comparisons/04_images.png), [parking lot](comparisons/05_images.png). The [tone curves](comparisons/00_tone_curves.png) and per-prompt mask comparisons are also in `comparisons/`.
- **[counts.csv](counts.csv):** candidate and display counts for all 80 combinations, with inference times. Original times marked `cached=True` come from notebook 05b and are not a speed comparison.
- **[image_diagnostics.csv](image_diagnostics.csv):** luma of the dark and bright regions, RGB change and CPU time. CPU timing uses one warm-up and three measured runs per frame and condition.
  - The clipping rate is the fraction of pixels with any channel above 1 before clipping. The maximum is about 0.471% for gamma-only, 0.301% for A and 0.309% for B.
  - It is not a quality score.
- **[summary.json](summary.json):** all candidate scores, boxes and areas, plus model and code hashes, settings, sources, and GT and review hashes.
- **[sanity.json](sanity.json):** the identity check results.

Raw NPZ masks and full-resolution images are kept locally under `outputs/yun_tong/classical_exposure/`.

## Rerunning

- `RUN_SAM3=True` runs new inference.
- `RUN_SAM3=False` reruns the CPU exposure step and reads the saved predictions.
- Disable `REUSE_ORIGINAL` when the hardware backend, images or inference packages change.

To export a run:

```bash
python scripts/export_classical_pilot.py outputs/yun_tong/classical_exposure/<run-id> --output <new-folder>
```
