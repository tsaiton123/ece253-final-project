# SAM 3 feature demos

These four notebooks explore SAM 3's capabilities on the helicopter sample clip (`data/sample_clip/`). They were run before the main benchmarks.

Read them in order, 01 → 04. Each runs independently and needs the SAM 3 weights in `models/sam3/`.

| Notebook | Adjustable parameters | Input and limits |
|---|---|---|
| [01 Text concept segmentation](01_text_concept_segmentation.ipynb) | `FRAME_INDEX`, `PROMPTS`, `DISPLAY_THRESHOLD` | One image plus text prompts. A false `person` detection is kept as a failure case |
| [02 Visual prompt segmentation](02_visual_prompt_segmentation.ipynb) | `CASES`: points, boxes, positive/negative clicks | Manual location prompts; coordinates must change with the frame |
| [03 Automatic mask generation](03_automatic_mask_generation.ipynb) | `POINTS_PER_SIDE`, quality and stability thresholds | No text concepts; produces no text descriptors |
| [04 Video tracking](04_video_segmentation_tracking.ipynb) | `OBJECTS`: first-frame points and IDs | Visual-prompt video tracking, not text-driven |

- **Coordinates:** `(x, y)` pixels on the 720×1280 working frames.
- **Frame indices:** 0–9 correspond to seconds 40–49 of the source video.

## Outputs and environment

- **Saved outputs:** the PNG and numeric outputs come from a real MPS run on 2026-11-08. Model predictions were not edited, and failure cases were kept.
- **Videos:** linked as files instead of being embedded in the notebooks.
- **New runs:** written to `outputs/`.
- **Reference images and video:** in [`results/`](../results/).

Setup instructions are in the [main README](../README.md).
