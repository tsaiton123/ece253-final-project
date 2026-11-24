# Team Helicopter: annotated dataset sharing and experiment pipeline

The current release is **self_collected57_v1**: 57 original 720 x 1280 PNGs,
524 COCO polygon annotations, and five classes in this exact order:
`car`, `building`, `traffic light`, `sign`, `tree`.
It contains 41 road/development and 16 helicopter/demo images from six videos.
`video02_candidates__000000.png` is excluded by the user's decision; no supplement
is required. Tree completeness was confirmed across all retained images.

**Current metric decision (2026-11-23): use per-class semantic IoU and pooled
mIoU for both datasets.** This supersedes the earlier instance-AP plan in the
original dataset handoff issue. See [the evaluation plan](../evaluation/semantic_evaluation_plan.json).
For Gary's AI-method implementation and run instructions, start at
[section 6](#6-garys-ai-method-and-shared-benchmark-handoff).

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
| Exposure-slot | Yun-Tong | Frozen official MSEC 2-level model; implemented |
| Reflection AI | Gary | Pending model/checkpoint confirmation and shared-runner integration |

Ownership refers to the method code, not a new assignment for Gary. Yun-Tong can
execute all branches through a shared notebook, consistent with the existing
workflow. If both people run jobs, allocate disjoint branches and agree on the
same configuration first. Never run each method only on its owner's selected
frames: `selected_by` is provenance, not an evaluation split.

The intended flow is:

```text
Versioned ZIP on Drive -> both verify the same 57 images and COCO annotation hash
                            |
          Original / A / B / Reflection 0.5 / Reflection 1 / Exposure-slot / Reflection AI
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
candidates down to 0.01 for provenance and optional later AP. The adopted semantic
scorer accepts predictions at score >= 0.5, with binary masks thresholded at 0.5.
Transfer large raw predictions via Drive;
put the shared analysis notebook, compact CSV/JSON results and figures in GitHub.

The primary metrics are per-class semantic IoU and pooled mIoU, with change from
Original in percentage points. Pool TP/FP/FN through confusion matrices before
computing IoU; do not average image-level mIoUs. Same-class masks are unioned,
and cross-class overlap uses the highest covering instance confidence. A class
with zero union is N/A; an absent GT class with predicted pixels has IoU 0.
Background participates in confusion counts but not the target-class mean.
Report road and helicopter groups separately, and keep ACDC separate. The self
dataset has five classes including tree; ACDC currently has four project classes
and no tree-only GT. Do not rename vegetation to tree. Instance AP is optional
secondary analysis, and historical AP results retain their original definitions.

All 57 self-collected polygon-derived semantic targets have been generated using
the explicit foreground/ignore policy in the evaluation plan, but the full57
five-prompt inference run is still pending. GT review status remains unchanged.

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

## 6. Gary's AI method and shared benchmark handoff

The shared entry point is [03_acdc_train400_benchmark.ipynb](03_acdc_train400_benchmark.ipynb).
The six-branch run is **paused**, awaiting Gary's learned reflection method.
`RUN_PIPELINE=False` is intentional. This handoff does not restart Yun-Tong's job.

### What is available now

- Exposure-slot enhancement, SAM predictions, semantic metrics and an executed
  two-image demo: [notebook 08](../yun_tong/notebooks/08_exposure_slot_demo.ipynb).
- Existing 20-image/five-sequence results: [train20 results](results/acdc_train20/README.md).
- Interrupted full-run snapshot: **2,400 prepared images; 1,655/9,600 predictions**.
  The complete six-method intersection is **53 GOPR0351 frames**, evaluated
  separately in [the partial table](results/acdc_train400_partial/summary.csv) and
  [analysis chart](results/acdc_train400_partial/matched53_analysis.png).
  This is one sequence, not a full400 score. B has 62.13% mIoU (+0.73 pp),
  Exposure-slot 61.54% (+0.15 pp); see [interpretation and limitations](README.md#paused-run-analysis-53-matched-frames).
- Git contains code, notebooks, frozen selection hashes, compact results and
  figures. It does **not** contain ACDC archives/images, model weights, prepared
  full-run PNGs or raw SAM NPZs. `git pull` alone does not transfer the 1,655
  predictions. The new machine-local resume pointers are ignored by Git.

### Set up Gary's machine

From the repository root, use Python 3.12 and the project environment:

```bash
git pull --ff-only
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[inference,notebooks]'
uv pip install --python .venv/bin/python --no-deps -r requirements-exposure-slot.txt
source .venv/bin/activate
```

Reuse an existing compatible environment if already installed. The macOS lock
file is a recorded Mac environment, not a CUDA installation recipe. On CUDA,
install the appropriate PyTorch build for that host and record actual versions.

1. Download official ACDC RGB and GT packages through
   [ACDC](https://acdc.vision.ee.ethz.ch/download). Extract original night/train
   files without recompression or renaming:

   ```text
   data/external/acdc/rgb_anon/night/train/<sequence>/*_rgb_anon.png
   data/external/acdc/gt/night/train/<sequence>/*_gt_labelTrainIds.png
   ```

   The committed [400-frame selection](configs/acdc_train400_selection.json)
   verifies every image/GT hash and native size. A fresh checkout does not need
   Yun-Tong's timestamped downloader manifest. Keep val untouched.
2. Obtain gated SAM access using your own account, then:

   ```bash
   hf auth login
   python -m sam3_baseline download-model --model-dir models/sam3
   python -m sam3_baseline doctor --model-dir models/sam3
   python scripts/setup_exposure_slot.py
   python -m ipykernel install --prefix .venv --name sam3-demos --display-name 'Python (SAM 3 demos)'
   jupyter lab mutual/03_acdc_train400_benchmark.ipynb
   ```

   Skip downloading SAM if that directory already contains the verified pinned
   snapshot. Set `SAM3_MODEL_DIR` for another local location and `SAM3_DEVICE=cuda`
   (or `mps` on Mac) before starting Jupyter. No credentials go into Git or issues.
3. Validate the current six-branch plumbing first with `RUN_PIPELINE=True` and
   `SMOKE_TEST=True`. It uses two fixed train frames and separate local outputs:
   **12 inputs / 48 prompt predictions**, fewer fresh calls if a verified cache
   is available. Then integrate the AI method before starting the full run.
4. After the seven-branch integration passes its checks, use
   `RUN_PIPELINE=True`, `SMOKE_TEST=False` for the fixed full train set.
   Expected coverage becomes **400 × 7 × 4 = 11,200 predictions**.
   A fresh machine with no transferred compatible raw cache runs every pair.
   Keep `FORCE_NEW_RUN=False` for normal continuation of an unchanged run.

### Implement the learned reflection adapter

Gary's README currently lists RDNet/XReflection as planned. Confirm the actual
architecture, official code revision and pretrained checkpoint before wiring it
in; no placeholder model is implemented in this handoff.

Recommended locations are `gary/reflection/ai.py`, `gary/configs/reflection_ai.json`,
and `gary/notebooks/02_ai_reflection_demo.ipynb`. Follow the structure of
[`ExposureSlot`](../yun_tong/exposure/slot.py), with this proposed interface:

```python
# Proposed API to implement, not an existing import.
model = ReflectionAI(repo_root, device=device, config=config)
restored_rgb, diagnostics = model.enhance(rgb_float32)
```

Input is H×W×3 RGB float32 in [0,1]. Output must be the restored transmission/
background image on the identical coordinate grid, RGB float32 in [0,1], finite,
and must not modify the source array. Never return the predicted reflection layer
as the corrected image. Apply the official model's normalization internally;
document padding/cropping, output range/clipping and any unavoidable resizing.
Do not silently stretch, crop away content, or change geometry. GT is only for
evaluation and never enters enhancement or SAM inference.

Load the model once per preparation stage. Strictly verify source/checkpoint
hashes, use frozen evaluation/inference mode, and fail on missing/incompatible
weights. Record checkpoint URL/revision/hash, input normalization, output policy,
actual precision/backend, runtime and model details. Store weights under ignored
`models/`, and preserve external source/dependency provenance. Run two real-image
checks and array/geometry/immutability checks before a large run.

### Wire the method into the shared runner

**Adding a name to the JSON is insufficient.** These sites must change together:

| Location | Required change |
|---|---|
| `mutual/configs/acdc_train400.json` | Add a stable branch ID such as `reflection_ai`, its config path, and the seven-branch protocol. |
| `mutual/acdc_train400.py`: `BRANCHES`, `TITLES`, `IMPLEMENTATIONS` | Add the method/title and hash its adapter and any imported source that affects output. |
| `prepare_run()` | Load and fingerprint the AI config, source and checkpoint. Preserve the fixed 400-frame selection. |
| `prepare_images()` | Change the current final Exposure-slot `else` to an explicit `elif branch == 'exposure_slot'`; add an explicit `reflection_ai` path and reject unknown IDs. Otherwise the new branch would accidentally call Exposure-slot. |
| Model lifetime | Instantiate the learned model once, record its identity, and release its GPU memory before SAM. Preserve the existing RGB/shape/finite/immutability checks and atomic saves. |
| `preflight()` and notebook counts | Replace six/9,600 hard-coded reporting with branch-count-derived values; update the final notebook `images * 6 * 4` assertion. Seven-branch smoke coverage is 2 × 7 × 4 = 56. |
| `render_figures()` | Extend hard-coded labels/heatmap rows. GT + seven methods fills all eight panels; move the current panel-7 legend outside the grid. |
| Tests and exports | Exercise all seven branches, partial-run rejection, deterministic class overlap, native masks and zero-new-call replay. Never relabel historical six-branch results as seven-branch results. |

Keep SAM checkpoint/revision, four prompts, candidate floor 0.01, score threshold
0.50, binary mask threshold 0.50, FP32/eager and no extra NMS unchanged for ACDC.
Use the existing pooled semantic scorer. Self-collected tree support is a
separate five-prompt task; do not change the global four-class baseline in place.

### Cache transfer and run ownership

The existing importer only supports the completed train20 cache. It does **not**
yet migrate the interrupted six-branch train400 run into a seven-branch run.
Adding a method or changing protected code changes the run signature. Do not edit
saved signatures/hashes to force a resume. Preserve the old run and create a new
versioned run; implement explicit compatible-artifact import if reusing it.

To transfer raw results, share the required run directories through Drive with
checksums, including branch PNGs, NPZ masks and summary/provenance files. This
GitHub push does not upload that archive. Cache checks must verify each frame,
branch configuration/implementation, model/processor, environment, device and
file hash. The current cache contract rejects MPS-to-CUDA reuse: run a consistent
CUDA comparison unless a separately validated cross-backend protocol is adopted.
If raw caches are absent, the handoff runner starts without them; damaged local
caches remain errors. The portability fixes also change the runner hash compared
with Yun-Tong's paused snapshot, so direct old-run resume is deliberately rejected.

Agree on one owner of the final run after integration; do not launch duplicate
full jobs on both machines. Return compact CSV/JSON/figures and code via Git,
and raw prediction artifacts via Drive. Report the full400 training result only
after exact seven-branch coverage; evaluate the held-aside night/val set only
after methods/settings are fixed.
