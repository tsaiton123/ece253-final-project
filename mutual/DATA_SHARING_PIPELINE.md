# Team Helicopter: annotated dataset sharing and experiment pipeline

The current release is **self_collected57_v1**: 57 original 720 x 1280 PNGs,
524 COCO polygon annotations, and five classes in this exact order:
`car`, `building`, `traffic light`, `sign`, `tree`.
It contains 41 road/development and 16 helicopter/demo images from six videos.
`video02_candidates__000000.png` is excluded by the user's decision; no supplement
is required. Tree completeness was confirmed across all retained images.

**Download v1:** [self_collected57_v1.zip on Google Drive](https://drive.google.com/file/d/1kWxLyeO0ofshBCZj-BhNFgM9hCiT9Etl/view?usp=drivesdk).
The [release receipt](../data/road_v1/releases/self_collected57_v1.release.json)
records its size and SHA-256. The ZIP has been uploaded; its Drive name and size
match the locally verified release. Follow the download/verification step below.
Build/publish instructions are retained for the dataset maintainer and future versions.

## 1. Publish one dataset version

Yun-Tong owns the annotation release. The local active inventory is
`data/road_v1/active_dataset.json`. From the repository root, build a portable ZIP:

```bash
python3 scripts/dataset_package.py build --output outputs/releases --version v1
```

The command refuses to replace an existing release. It copies the actual pixels
behind local links, preserves the COCO annotation bytes, and verifies the package.
Upload **self_collected57_v1.zip** and **self_collected57_v1.release.json** to a
shared Drive folder such as `datasets/self_collected57/v1/`. Give Gary access to
that folder. Both people use the same ZIP; do not exchange separate annotation
JSONs and image folders with uncertain versions.

The ZIP contains this self-contained directory:

```text
self_collected57_v1/
  images/                       57 real PNG files; no symbolic links
  annotations.coco.json          524 polygons; filenames match images/
  dataset.json                  version, classes, counts and annotation hash
  task.json                     image IDs, source videos, timestamps, scenes, hashes
  review.json                   existing review and tree-completeness records
  selection_decision.json        explicit exclusion from the original 58-image package
  cvat_labels.json               five-class CVAT settings
  per_image_counts.csv          annotation counts by image and class
  preview_overview.png           examples from all six source videos
  provenance/                   original local selection/task records
  checksums.json                 SHA-256 and byte count of every other file
  dataset_package.py             standalone verifier
  README.md                     this guide
```

Drive stores dataset releases and large prediction files. GitHub stores code,
notebooks, experiment settings, and compact result tables. The ZIP does not need
the sender's original 58-image folder, raw videos, local paths or model checkpoint.
The paths in `provenance/` describe the source checkout only; active package paths
are relative to this directory in `dataset.json` and `task.json`.

## 2. Gary downloads and verifies

Download and unzip the release. Verification requires Python 3.11 or newer and
only its standard library; SAM 3 and a GPU are not needed. From inside the
extracted `self_collected57_v1` folder:

```bash
python3 dataset_package.py verify
```

Expected output: `status: verified`, `images: 57`, `annotations: 524`,
`symbolic_links: 0`. The check also verifies five categories, all image hashes,
COCO/task/review alignment, image sizes, polygon structure and scene counts.
Compare the ZIP's SHA-256 with the adjacent `.release.json` if verifying the
download itself. No failed check should be silently skipped.

For use in the project, put the extracted directory at
`data/external/self_collected57_v1/`. This path is already ignored by Git. Both
people can verify it from the repository root with:

```bash
python3 data/external/self_collected57_v1/dataset_package.py verify
```

The packaged verifier works even if a teammate has not pulled the newest project
code. Update the shared code before starting new experiments. Existing pilot and
ACDC notebooks are not automatically redirected by downloading this dataset.

## 3. Freeze a shared experiment before inference

Use all 57 images and the same COCO file for every branch. Preserve the original
image grid, filenames, orientation and RGB encoding. Read class IDs from the
release, not the old four-class defaults. The current five-class batch has no
completed shared inference run yet; the benchmark runner must be connected to
this release before this stage is executable end to end.

Reuse the fixed SAM 3 checkpoint and settings from the existing shared experiment:
model `facebook/sam3`, revision `3c879f39826c281e95690f02c7821c4de09afae7`,
FP32/eager attention, candidate threshold 0.01, mask threshold 0.5, display
threshold 0.5, no extra NMS. Record the actual code commit, device, library
versions, preprocessing parameters, five prompts and release/annotation hashes.
Do not substitute four-prompt prediction caches for five-class results.

| Branch | Implementation owner | Method |
|---|---|---|
| Original | Shared baseline | Original RGB; compute once and reuse for both comparisons |
| A | Yun-Tong | Global exposure correction |
| B | Yun-Tong | Local exposure correction |
| Strength 0.5 | Gary | Li-Brown reflection correction, blend 0.5 |
| Strength 1.0 | Gary | Li-Brown reflection correction, blend 1.0 |

Ownership refers to the method code, not a new assignment for Gary. Yun-Tong can
execute all branches through a shared notebook, consistent with the existing
workflow. If both people run jobs, allocate disjoint branches and agree on the
same configuration first. Never run each method only on its owner's selected
frames: `selected_by` is provenance, not an evaluation split.

The intended flow is:

```text
Versioned ZIP on Drive -> both verify the same 57 images and COCO annotation hash
                            |
          Original / Exposure A / Exposure B / Reflection 0.5 / Reflection 1
                            |
                    identical frozen SAM 3 + five prompts
                            |
                 per-image masks, scores and run provenance
                            |
                one shared evaluator and comparison tables
```

## 4. Return comparable outputs and report scores

Keep generated files outside the immutable dataset directory, for example under
`outputs/mutual/self_collected57/<run_id>/<branch>/`. Each run must record release
ID and annotation SHA-256, exact filenames, image dimensions, preprocessing
parameters, model revision, prompts, code version, environment and output hashes.
Save candidate masks and confidence scores, not just colored overlays. Retain
candidates down to 0.01 for AP; use 0.5 only for visual display unless the metric
protocol explicitly says otherwise. Transfer large raw predictions via Drive;
put the shared analysis notebook, compact CSV/JSON results and figures in GitHub.

The planned instance metrics are mask AP50, AP50:95 and per-class AP, with a
clearly labelled five-class mean and change from Original. Report road and
helicopter groups separately, and label any all-57 score as a mixed-scene summary.
Compute dataset AP from all relevant predictions and annotations together rather
than averaging single-image APs. Classes without GT in a subgroup are N/A, not
zero. Do not compare these instance AP values directly with ACDC semantic mIoU.

The release preserves actual review status; tree completeness is confirmed,
while independent full semantic/instance-boundary review is not recorded.
Resolve any grouping or partial traffic-light reference decisions consistently
before interpreting scores; transferring data does not create or approve GT.

## 5. Version annotation corrections

Keep v1 unchanged after sharing. For a correction, Yun-Tong updates the working
annotations and their source manifest, records affected images and the reason,
then builds v2. Both people download and verify the same new version. Prediction
caches can be reused only when image bytes, preprocessing, model and prompts are
unchanged; recalculate metrics whenever the annotation hash changes. Results from
different annotation versions must not be combined in one comparison table.
