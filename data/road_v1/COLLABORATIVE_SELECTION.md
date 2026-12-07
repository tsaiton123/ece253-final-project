# Frame selection and CVAT workflow

This document records how the self-collected frames were selected and packaged for annotation. The final result is the 57-image dataset described in [README.md](README.md).

## Roles

- **Gary:** browsed the candidate frames and reported the full file names of the frames he selected.
- **Yun-Tong:** organized the selections, removed duplicates, finalized the set, built the CVAT package, annotated, checked, exported and preprocessed.

Candidate frames stay as Original images. Exposure and reflection processing is applied only after the annotations are frozen.

## Candidate pool

- **Size:** 413 PNGs at 720×1280 and 1 fps from six videos.
  - `video01` is helicopter footage (`helicopter_demo`).
  - `video02`–`video06` are road footage (`road_windshield`).
- **Scene tags:** each frame keeps its scene tag, and scores are reported per scene.
- **Rebuilding the pool:**

```bash
python -m evaluation.shared_selection candidates \
  --clip-id video01_candidates --clip-id video02_candidates \
  --clip-id video03_candidates --clip-id video04_candidates \
  --clip-id video05_candidates --clip-id video06_candidates \
  --include-demo --output outputs/road_v1/drive_frames/candidates_v2
```

This command exports every candidate frame under a uniform name, with a `task.json` that records the source and sampling time of each frame. It does not select frames. `--include-demo` explicitly allows the helicopter clip while keeping each frame's scene and split tags.

The shared Drive folder offered the same PNGs grouped by video (`images_by_video/<clip_id>/`) for browsing online.

## Selection rules

- Cover different lighting, reflections, object sizes and classes, and avoid near-duplicate neighbouring frames.
- Do not select frames based on whether SAM succeeded.
- Selected frames are byte-identical copies of the candidates. They are not screenshots, re-saved JPEGs, or brightened or resized images.
- Copies go to `selected/<name>/`. A frame chosen by both members counts once and keeps both names.
- Video 02 has only 5 candidates, so there is no equal quota per video.

## Inventory and freeze

```bash
python -m evaluation.shared_selection inventory \
  --catalog data/road_v1/linked/frames/candidates_v1 \
  --selected data/road_v1/linked/frames/selected

python -m evaluation.shared_selection freeze \
  --catalog data/road_v1/linked/frames/candidates_v1 \
  --selected data/road_v1/linked/frames/selected \
  --expected-count <N> --expected-videos 6 \
  --output data/road_v1/text/batch_001
```

**`inventory`** is a read-only report. It shows:

- uploads, unique frames and merged duplicates;
- counts per video and per selector;
- identical PNGs that have different frame IDs.

**`freeze`** checks PNGs, hashes and sizes, keeps the source and selector of every frame, and writes the package below.

- Unknown images, missing downloads, ZIP or JPEG files in a selection folder, and same-name files with different content are all errors.
- It never adds, drops or re-samples frames to reach the expected count.

| File | Contents |
|---|---|
| `images.zip`, `images/` | The frozen PNGs (the ZIP contains images only) |
| `cvat_labels.json` | CVAT label set |
| `task.json` | Source, time, hash and selector of each image, plus the freeze version |
| `selection_report.json` | Deduplication and count report |
| `review.json` | Per-image review status, initially `pending` |
| `CVAT_IMPORT.md` | CVAT import steps |
| `package_manifest.json` | Hashes of the ZIP and companion files |

A frozen batch is never changed. New selections would go into a new batch, such as `batch_002`.

## Annotation in CVAT

1. Create one image task.
   - Upload `images.zip` as its data.
   - Paste `cvat_labels.json` into the label editor.
   - Use lexicographical sorting, frame step 1 and overlap 0.
2. Draw one polygon per instance on the Original coordinates, following the [annotation protocol](../../evaluation/ANNOTATION_PROTOCOL.md).
3. Export the **whole task** as COCO 1.0 instances. Keep the original ZIP.
4. Validate the export:

```bash
python -m evaluation.pilot inspect \
  --batch data/road_v1/text/batch_001_57 \
  --annotations data/road_v1/annotations/text/batch_001/annotations.coco.json
```

For CVAT details, see the [Tasks](https://docs.cvat.ai/docs/workspace/tasks-page/) and [export](https://docs.cvat.ai/docs/dataset_management/export-datasets/) documentation.
