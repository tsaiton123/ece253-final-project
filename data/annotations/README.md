# Human ground truth (five-image pilot)

The active annotation file is:

```text
data/annotations/road_pilot_001/annotations.coco.json
```

- **Contents:** 46 polygons: car 15, building 8, traffic light 3, sign 20.
- **Imported:** 2026-11-13 (version 2).
- **Format check:** passed.
- **Pending:** a full completeness review.
- **Images and review list:** `data/pilots/road_pilot_001/`.
- **Annotation rules:** [`evaluation/ANNOTATION_PROTOCOL.md`](../../evaluation/ANNOTATION_PROTOCOL.md).

Rules for this folder:

- Do not use an empty `annotations: []` file to stand for unfinished annotation.
- Never rename model predictions into GT.
- A frame confirmed to contain no objects must be marked `empty` in the review list, together with its reviewer.

Details are in the [import report](road_pilot_001/README.md).
