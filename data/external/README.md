# External datasets

ACDC is stored locally under `acdc/`. The original archives and extracted images
are excluded from Git; source documentation and the user-selected demonstration
manifest remain available for project tracking.

- [ACDC data documentation](acdc/README.md)
- [Selected presentation image and matching GT](acdc/demo_selection.json)

The selected image is `GOPR0351_frame_000233_rgb_anon.png` from `night/train`.
Its official path includes a sequence directory:
`acdc/rgb_anon/night/train/GOPR0351/GOPR0351_frame_000233_rgb_anon.png`.

The matching ground truth is semantic segmentation data, not an exposure-corrected
reference image. Preserve the original train and validation split assignments.

Generate the selected example with the existing fixed exposure A/B settings:

```sh
python scripts/create_acdc_exposure_demo.py
```

This runs CPU preprocessing and writes a new timestamped local run under
`outputs/yun_tong/acdc_demo/GOPR0351_frame_000233/`. Each run contains full-resolution
Original/A/B PNGs, a presentation comparison panel, parameters and source hashes.
It does not run SAM 3 or compute AP. The latest run is recorded in `latest.json`.
