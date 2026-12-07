# Data

## Self-collected dataset (final)

[`road_v1/`](road_v1/README.md) holds the final self-collected dataset.

- **Size:** 57 annotated images (41 road, 16 helicopter) with 524 polygons.
- **Classes:** car, building, traffic light, sign and tree.
- **Membership:** [`road_v1/active_dataset.json`](road_v1/active_dataset.json) defines the exact images and their hashes.
- **Download:** the images and annotations are distributed as a ZIP; see [`road_v1/releases/`](road_v1/releases/README.md).
- **Excluded image:** `video02_candidates__000000.png` was left out because it was missing from the CVAT export. The original 58-image package is kept as an archive.

## Five-image road pilot (`pilots/road_pilot_001/`)

This is an early development pilot, used to test the annotation format and the first exposure experiments.

- **Images:** five 720×1280 PNGs taken from four road videos:
  - IMG_6078 at 8 s and 27 s
  - IMG_6079 at 41 s
  - IMG_6080 at 16 s
  - IMG_6088 at 4 s

  The times are FFmpeg sampling-grid times, not exact source timestamps.
- **Metadata:** `task.json` records the source and colour conversion. The folder also has the review list (`review.json`) and the CVAT label set.
- **Colour conversion:** HLG/BT.2020 → BT.709 SDR with a fixed Hable tone map (`hdr_derived`).
- **Annotations:** [`annotations/road_pilot_001/`](annotations/README.md).
- **Split:** all five frames belong to one development session; there is no held-out test split.

## Helicopter demo clip (`sample_clip/`)

Seconds 40–50 of `IMG_0535.MOV`, recorded at night through the window of a helicopter, sampled at 1 fps. It is used by the SAM 3 feature demos in [`notebooks/`](../notebooks/README.md).

- `frames/000000.png` … `000009.png`: 720×1280 RGB, lossless PNG.
- `manifest.json`: source hash, per-frame SHA-256, nominal times and the colour-conversion record.
- `original_preview.mp4`: a 10-second silent preview of the same frames.

The conversion is fixed:

- HLG/BT.2020 → linear light → BT.709 primaries → Hable tone map → BT.709 transfer.
- Peak brightness is assumed to be 1000 nits.
- Only the HLG-compatible Dolby Vision 8.4 base layer is used; dynamic metadata (RPU) is not applied.

If you have the original MOV, rebuild the clip into a new folder with:

```bash
python -m sam3_baseline prepare \
  --input /path/to/IMG_0535.MOV \
  --output outputs/prepared_example \
  --start 40 --duration 10 --sample-fps 1 \
  --color-policy hdr-to-sdr --hdr-peak-nits 1000 \
  --source-id IMG_0535 --split demo
```

## Other folders

| Folder | Contents |
|---|---|
| [`annotations/`](annotations/README.md) | Human annotations for the five-image pilot |
| [`splits/`](splits/README.md) | Session registry: which clip belongs to which recording session and split |
| [`external/`](external/README.md) | Where to place ACDC and other downloaded assets (not tracked) |

Original recordings, `data/raw/`, `data/prepared/` and `data/external/` contents are excluded by `.gitignore`.
