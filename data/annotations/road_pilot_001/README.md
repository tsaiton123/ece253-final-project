# Pilot annotations: version 2

On 2026-11-13 the CVAT export `annotations/instances_default.json` was imported.

- **Contents:** **46 polygons**: car 15, building 8, traffic light 3, sign 20.
- **Format check:** file names, the 720×1280 size, the four category names and the polygon structure all passed.
- **Kept on purpose:**
  - **Commercial signs** were labelled on purpose, to compare with the broad `sign` prompt in notebook 05b.
  - **Two traffic lights** are outlined only by their visible light because their housing cannot be seen.

  Both choices follow [annotation protocol v0.4](../../../evaluation/ANNOTATION_PROTOCOL.md).
- **Files:**
  - [The active COCO file](annotations.coco.json) is byte-identical to the [raw v2 snapshot](exports/2026-11-13_v2/instances_default.json).
  - No category, coordinate or outline was changed automatically.
  - Source hashes, the change summary and format results are in [import_report.json](import_report.json).

## Images and counts

| Frame (original and annotation overlay) | car | building | traffic light | sign | total |
|---|---:|---:|---:|---:|---:|
| [IMG_6078, 8 s](previews_v2/01_img6078_08s__000000.png) | 4 | 3 | 0 | 3 | 10 |
| [IMG_6078, 27 s](previews_v2/02_img6078_27s__000000.png) | 0 | 3 | 3 | 1 | 7 |
| [IMG_6079, 41 s](previews_v2/03_img6079_41s__000000.png) | 5 | 0 | 0 | 6 | 11 |
| [IMG_6080, 16 s](previews_v2/04_img6080_16s__000000.png) | 3 | 1 | 0 | 8 | 12 |
| [IMG_6088, 4 s](previews_v2/05_img6088_04s__000000.png) | 3 | 1 | 0 | 2 | 6 |
| **Total** | **15** | **8** | **3** | **20** | **46** |

**Previews:**

- Each preview shows the original on the left and the human annotation on the right; neither side is a SAM 3 prediction.
- `#` numbers are COCO annotation IDs, which may differ from CVAT object IDs.
- The counts are not a completeness or accuracy measure.

## Changes from version 1

- Added 8 building polygons.
- The empty segmentation of sign #7 in the first image was filled in; it is now #5.
- The classes and segmentations of the 37 existing objects are unchanged, but COCO IDs were renumbered.
- Commercial signs are kept: #17 in image 2, and #44 and #45 in image 5.
- #11 and #16 in image 2 keep only the visible light, since their housing is not visible.

The version 1 [raw JSON](exports/2026-11-13/instances_default.json), its [import report](exports/2026-11-13/import_report.json) and `previews/` are kept for reference.

## Notes on the partial references

[annotation_notes.json](annotation_notes.json) adds notes bound to the COCO file's hash, without editing the export:

- **Signs:** `sign` includes road and commercial signs. The three obvious commercial signs carry a preliminary subtype note; not every sign subtype has been reviewed.
- **Traffic lights #11 and #16:** these are tagged `visible_emitter_only`, `housing_boundary_visible=false`, `boundary_uncertain=true` and `full_housing_iou_eligible=false`.
  - They are partial references, suitable for qualitative comparison only.
  - [`evaluation/mask_ap.py`](../../../evaluation/mask_ap.py) supports ignore, strict and drop handling for them.

**Status:** the format check passed. The human completeness review and the cross-review are not complete; `review.json` is still `pending`.

## Reproducing the checks

```bash
# Polygon structure check (does not mean the human review is complete)
python -m evaluation.pilot inspect \
  --batch data/pilots/road_pilot_001 \
  --annotations data/annotations/road_pilot_001/annotations.coco.json

# Regenerate the full-frame previews (the output folder must not exist)
python scripts/preview_annotations.py \
  --batch data/pilots/road_pilot_001 \
  --annotations data/annotations/road_pilot_001/annotations.coco.json \
  --output outputs/yun_tong/annotation_review/new_preview
```
