# Evaluation and annotation tools

| File | Contents |
|---|---|
| [`semantic.py`](semantic.py) | Semantic IoU utilities: polygon → semantic GT conversion, prediction merging, confusion matrices and pooled mIoU |
| [`semantic_evaluation_plan.json`](semantic_evaluation_plan.json) | Adopted metric rules: overlap, thresholds, class scope, ignore handling and aggregation |
| [`pilot.py`](pilot.py) | Session registry, annotation-package builder and COCO polygon checks (`inventory`, `prepare`, `inspect`, `check`) |
| [`shared_selection.py`](shared_selection.py) | Collaborative frame selection: `candidates`, `inventory` and `freeze`, which produce a CVAT image task |
| [`mask_ap.py`](mask_ap.py) | Instance mask AP evaluator (secondary metric; used only for early pilots) |
| [`ANNOTATION_PROTOCOL.md`](ANNOTATION_PROTOCOL.md) | Annotation rules, version 0.4 (pinned by hash in the import report; see note below) |
| [`protocol_history/v0.3.md`](protocol_history/v0.3.md) | Previous protocol version |

## Primary metric: pooled semantic mIoU

All dataset-level comparisons use **per-class semantic IoU and pooled mIoU**. Instance counts are diagnostics only, and mask AP is an optional secondary analysis.

- **Merging predictions:**
  - Masks of the same class are unioned.
  - Where classes overlap, each pixel takes the class of the most confident instance.
  - Score and mask thresholds are 0.5 for every condition.
- **Pooling:** pixel confusion counts are summed over the whole dataset before IoU is computed, rather than averaging per-image mIoU.
- **Reporting:** target classes, class support and ignored pixels are reported explicitly.
- **Self-collected GT conversion:**
  - Same-class polygons are unioned.
  - A single foreground class (car, traffic light or sign) overrides building or tree.
  - Conflicts between foreground classes, and building/tree overlaps without a foreground class, are ignored (255).
  - The conversion does not depend on predictions or on annotation order.
- **Class schemas:**
  - The five-class schema (`road_car_building_traffic_light_sign_tree_v4`) adds tree as ID 5.
  - ACDC uses the four-class schema.
  - ACDC vegetation is not relabelled as tree.

## Annotation checks

The default classes are `car`, `building`, `traffic light` and `sign` (IDs 1–4), shared with the SAM 3 baseline through `sam3_baseline/categories.py`.

```bash
python -m evaluation.pilot inventory
python -m evaluation.pilot inspect \
  --batch data/pilots/road_pilot_001 \
  --annotations data/annotations/road_pilot_001/annotations.coco.json
python -m evaluation.pilot check \
  --batch data/pilots/road_pilot_001 \
  --annotations data/annotations/road_pilot_001/annotations.coco.json
```

- **`inspect`** validates structure: image names, sizes, category names and polygons.
- **`check`** also requires a completed human review in `review.json`.
- **Neither command** edits annotations or fills in reviews.

The checker accepts COCO polygon annotations. It rejects:

- boxes-only annotations;
- RLE masks;
- crowd and ignore annotations;
- empty annotations that were never reviewed;
- prediction files that carry model scores.

### Split rules

- One recording session cannot span two splits.
- The pilot tool rejects the test split.
- Helicopter footage must be `demo` and needs `--allow-demo`.
- HDR-derived and native-SDR frames are not mixed in one batch.

## Annotation protocol and pinned hash

`ANNOTATION_PROTOCOL.md` (v0.4) widens `sign` to include commercial signs. It also keeps two traffic lights whose housing is not visible as "visible emitter only" partial references.

Its SHA-256 is recorded in `data/annotations/road_pilot_001/import_report.json` and verified by `scripts/check_repository.py`. The file is therefore kept byte-for-byte as it was when the annotations were imported.

The unit tests use synthetic polygons as software fixtures. They are separate from the research data and results.
