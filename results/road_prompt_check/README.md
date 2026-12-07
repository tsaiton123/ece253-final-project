# Prompt check: 4 prompts × 5 road frames

Twenty real SAM 3 runs were made with the fixed prompts `car`, `building`, `traffic light` and `sign`. This is a development concept check that reuses the method of notebook 01. The helicopter demo prompts and outputs of notebook 01 are unchanged.

Entry point: [executed notebook 05b](../../yun_tong/notebooks/05b_prompt_sanity_check.ipynb). Each original frame is shown next to its four prompt results, with the ID, score and area of every visible mask.

**Definition update (2026-11-13):** after this check, [annotation protocol v0.4](../../evaluation/ANNOTATION_PROTOCOL.md) widened `sign` to include commercial signs.

- Traffic lights whose housing is not visible keep only the visible light, as a partial reference.
- The remark below that commercial signs are "not targets" reflects protocol v0.3 and has been superseded.
- The 20 predictions are unchanged and can be compared qualitatively with the [updated annotations](../../data/annotations/road_pilot_001/README.md).

## Counts

The values are **predicted masks with score ≥ 0.5**, not object counts or accuracy. Each frame is processed independently, without tracking.

| Frame | car | building | traffic light | sign |
|---|---:|---:|---:|---:|
| [IMG_6078, 8 s](comparison_01.png) | 6 | 3 | 0 | 3 |
| [IMG_6078, 27 s](comparison_02.png) | 0 | 2 | 5 | 5 |
| [IMG_6079, 41 s](comparison_03.png) | 7 | 0 | 0 | 9 |
| [IMG_6080, 16 s](comparison_04.png) | 5 | 3 | 2 | 14 |
| [IMG_6088, 4 s](comparison_05.png) | 7 | 1 | 0 | 2 |

Counts at all thresholds are in [counts.csv](counts.csv).

A zero means no prediction passed the display threshold; it does not mean the frame has no target. For example, the best traffic-light candidate in the first frame scores about 0.338.

## Visual inspection notes (under protocol v0.3)

These are preliminary comparisons of originals and overlays, made before any GT existed. Mask IDs are valid only within the given frame and prompt.

| Finding | Evidence | Implication for annotation |
|---|---|---|
| `sign` includes shop signs | [IMG_6088 sign](panels/img6088_04s__000000__sign.png): #42 (0.8471) and #87 (0.7762) cover the right and left shop signs | The English word "sign" is broader than "road traffic sign". (v0.4 later included shop signs) |
| `car` includes the car interior | [IMG_6080 car](panels/img6080_16s__000000__car.png): #173 (0.5399) covers the dashboard and interior at the bottom of the frame | If the target is vehicles outside the car, this region must not become car GT; the protocol excludes the recording car's interior |
| `traffic light` masks extend into glow | [IMG_6078 27 s traffic light](panels/img6078_27s__000000__traffic_light.png): #45 (0.7298) and #134 (0.7604) cover large blue-green halos | Finding a light does not mean the outline is correct. Annotators trace the physical housing, not the glow |
| `building` extents need review | [IMG_6078 27 s building](panels/img6078_27s__000000__building.png): #55 (0.8647) covers only the bright upper facade | A high score does not guarantee a complete building mask, and model fragments are not separate buildings |

Prompts, thresholds and annotations were not changed after seeing these results.

## Reproduction and files

- **Model:** `facebook/sam3`, revision `3c879f39826c281e95690f02c7821c4de09afae7`. MPS, FP32, eager attention.
- **Inputs:** the five 720×1280 HDR-derived working frames, with no extra preprocessing.
- **Thresholds:** candidate 0.01, mask 0.5, display 0.5. Counts at ≥ 0.25 are also listed for diagnosis.
- **Timing:** no warm-up, so the timings are not a speed benchmark.
- **Files:**
  - [summary.json](summary.json): scores, boxes and areas of all candidates, plus image, model and output hashes. `measured_accuracy` is null and `ground_truth_created` is false.
  - `panels/`: 20 overlays at 720×1280.
  - `comparison_01.png`–`comparison_05.png`: each original next to its four prompt results.
- **Raw masks:** kept locally under `outputs/yun_tong/prompt_check/20261112T044603_496227Z/masks/`; their hashes are in the summary.
- **Rerun options:**
  - `RUN_INFERENCE=False` in the notebook reads the saved results without loading the model.
  - `python scripts/export_prompt_check.py outputs/yun_tong/prompt_check/<run-id> --output <new-folder>` exports another completed run.
