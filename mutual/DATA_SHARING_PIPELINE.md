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
**Update (2026-11-30):** Gary integrated XReflection RDNet and completed the fresh
seven-branch ACDC train400 run (11,200 predictions). Results are in
`mutual/results/acdc_train400/`; see Issue #2. The section below records the
original integration handoff and partial-run evidence. The next runnable task is
[self-collected57, section 7](#7-run-the-self-collected57-five-class-benchmark).
`RUN_PIPELINE=False` remains the shared default.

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


## 7. Run the self-collected57 five-class benchmark

**Owner: Gary. Implementation ready; real model execution pending.** Use
[04_self_collected57_benchmark.ipynb](04_self_collected57_benchmark.ipynb).
The runner is [self_collected57.py](self_collected57.py); its experiment and SAM
task configs are in `mutual/configs/self_collected57*.json`. The existing ACDC
runner, four-class baseline and completed train400 result files are unchanged.

### Inputs and environment

Use the same CUDA environment/checkpoints that completed Gary's train400 run.
From the repository root:

```bash
git pull --ff-only
source .venv/bin/activate
uv pip install --python .venv/bin/python --no-deps -r requirements-exposure-slot.txt -r requirements-reflection-ai.txt
python scripts/setup_exposure_slot.py
python scripts/setup_reflection_ai.py
export SAM3_DEVICE=cuda
export SAM3_MODEL_DIR="$PWD/models/sam3"
jupyter lab mutual/04_self_collected57_benchmark.ipynb
```

Use the actual environment activation and model directory if they differ. Setup
scripts verify/reuse existing assets; a missing RDNet checkpoint is a large
separate download. No model or dataset download occurs inside this notebook.

Download the unchanged [self_collected57_v1.zip](https://drive.google.com/file/d/1kWxLyeO0ofshBCZj-BhNFgM9hCiT9Etl/view)
from Issue #1 and extract so these paths exist:

```text
data/external/self_collected57_v1/dataset.json
data/external/self_collected57_v1/annotations.coco.json
data/external/self_collected57_v1/images/*.png
```

The ZIP SHA-256 is in
[`self_collected57_v1.release.json`](../data/road_v1/releases/self_collected57_v1.release.json).
The notebook pins the package's checksums file, verifies all contents, annotation
and membership hashes, then checks native dimensions and scene assignments.
Keep the package immutable; generated GT and predictions go outside it. The
excluded `video02_candidates__000000.png` is still excluded.

### Smoke, replay, then full57

1. Run the notebook with its default `RUN_PIPELINE=False`. It verifies the real
   57 images / 524 polygons and derives five-class GT on CPU, with no model calls.
2. Set `RUN_PIPELINE=True`, `SMOKE_TEST=True`, `FORCE_NEW_RUN=False`, then Run All.
   This uses the first filename-sorted road image and helicopter image:
   **14 prepared inputs / 70 predictions**, including 14 tree queries.
3. Run All again unchanged. Completed inputs and prompt predictions must be
   reused within that same run, with **zero new SAM calls**. Inspect both example
   figures, the tree masks, overlap-ignore audit and separate group tables.
4. Set only `SMOKE_TEST=False`, keeping `RUN_PIPELINE=True`, and Run All for
   **57 × 7 = 399 inputs; 57 × 7 × 5 = 1,995 predictions**, including 399 tree
   queries. Smoke and full outputs are separate; the full run starts fresh.
5. If interrupted, rerun unchanged with `FORCE_NEW_RUN=False`. Resume verifies
   input/GT/mask hashes, code, settings, model/processor, packages and device.
   Preserve an old run if anything changes and use a new versioned run; never
   rewrite signatures. No ACDC or old four-prompt prediction cache is imported.

The real GPU smoke, backend checks and full inference remain Gary's execution
tasks. Local automated checks use explicitly synthetic model outputs; they are
not experimental accuracy measurements. The shared notebook remains disabled
until the run owner enables it.

### Scores and interpretation

Every method uses **car, building, traffic light, sign, tree**, with the same
frozen SAM checkpoint, FP32/eager, candidate floor 0.01, accepted score 0.50,
mask threshold 0.50 and no added NMS. The separate task configuration adds tree;
it does not change the historical four-class baseline.

- Primary tables: **road_windshield / development (41)** and
  **helicopter_demo / demo (16)**, each pooled independently. The all57 combined
  table is supplementary; also report per-clip results for the six videos.
- Union same-class GT polygons. Unique foreground car/traffic-light/sign wins
  over building/tree. Other cross-class GT conflicts become ignore=255.
  Unannotated valid pixels stay other/background. No prediction enters GT conversion.
- Merge accepted instance masks by highest confidence at cross-class overlaps;
  later equal scores win in fixed five-prompt/saved-instance order. Compute
  per-class TP/(TP+FP+FN) after summing confusion counts, then target-class mIoU.
  Zero union is N/A; false positives on absent classes give IoU 0. Do not average
  image-level mIoUs or use instance counts as accuracy.
- Scores use the literal supplied polygon coverage, including visible-region
  traffic-light polygons. Independent annotation review remains pending. These
  previously inspected development/demo images are not a newly held-out test.
- ACDC val stays a separate four-class evaluation; vegetation is not tree. Fix
  the method settings before that final run.

### Return artifacts and completion

Full exports go to `mutual/results/self_collected57/`:
`summary.csv`, `per_class.csv`, `per_image.csv`, `ground_truth_support.csv`,
`metrics.json`, `selection.json`, `gt_conversion.json`, `provenance.json`,
`figures.json`, and aggregate / first-frame-per-clip comparison figures.
The full export requires exact coverage, including tree for every frame/method.
Smoke exports remain under ignored `outputs/mutual/self_collected57_smoke/`.

Commit compact results and figures, and reply to the assigned issue with smoke
and replay outcomes, full coverage, road/demo mIoU and per-class changes versus
Original. Share the complete versioned raw run (`summary.json`, inputs, masks,
GT maps, semantic maps/receipts, progress log and metrics) through Drive with a
checksum manifest. Do not commit raw NPZs, checkpoints, datasets or
`latest_run.json`. Preserve Gary's completed ACDC run and Yun-Tong's interrupted
run. The new entry point does not launch either of those jobs.

## 8. Verified self57 handoff and frozen ACDC night/val106

Gary completed the seven-method self57 run at `ea470a4`: 399 inputs and 1,995
five-prompt predictions. The December 3 CPU audit downloaded the
[raw TAR](https://drive.google.com/file/d/15M10ppgS5uu57Hn34skah7MqfUsi0o0X/view),
verified its SHA-256 and all 3,257 files, and independently rebuilt all 399
semantic maps from raw masks. Every map, image score and pooled/clip score agrees
with the archived results. See `results/self_collected57/archive_verification.json`
and `raw_mask_audit.json`. This verification makes zero model calls.

The scoring reference remains Gary's archived GT. Rebuilding the same polygons
locally with the same source hashes and Pillow 11.3.0 differs by one boundary pixel
in `video06_candidates__000008` and two in `video06_candidates__000010`.
The cause is not established; no labels or scores were changed. PNG byte hashes
also differ across the two systems, including images with identical pixel maps.
The audit records both byte and pixel differences. Keep archived targets with the
run; do not silently replace them with a local regeneration. RDNet weights/source
are absent on the auditing Mac, so this is a pixel-output audit, not an independent
rerun of GPU inference.

All 57 GT overlays were inspected at overview scale, with six native-pixel crops
from the smallest/largest traffic-light annotations. This is not independent
human sign-off on all 524 polygons. `annotation_review.json` identifies review
items: coarse tree/building boundaries and overlaps, small light polygons that
cover lit/visible regions versus larger housing polygons, and sparse helicopter
class support. Original annotations/review statuses remain unchanged. Any later
correction needs a new release/hash and a separately labeled rescore of every
method using the saved raw masks.

The six comparison figures now reserve separate white rows for titles; no title
overlays a dark image. Notebook 04 contains these refreshed display outputs,
while its inference logs remain Gary's original run. Regenerate the audit/figures:

```bash
python -m mutual.self_collected57_report \
  --run outputs/mutual/self_collected57/20261130T193628_234140Z
```

Raw run files and executed inference-source hashes are unchanged. The standalone
report module writes only derived audit receipts and public comparison figures.
For a figure-only repeat after a successful audit, add `--render-only`.

### Gary: run the final ACDC val experiment

Use [05_acdc_val106_benchmark.ipynb](05_acdc_val106_benchmark.ipynb) on the same
CUDA environment and model assets as the completed development experiments.
Pull this handoff before opening the notebook. Data must be at:

```text
data/external/acdc/rgb_anon/night/val/<sequence>/*_rgb_anon.png
data/external/acdc/gt/night/val/<sequence>/*_gt_labelTrainIds.png
```

The committed manifest pins **106** RGB/GT pairs: GOPR0351 **56**, GOPR0356 **50**.
It verifies every hash and disjoint frame IDs/RGB bytes from train400. Sequence
names also occur in train, so describe this as the **official validation split**,
not a test of entirely unseen videos. ACDC test is not used.

The protocol fixes the same seven methods and four SAM prompts as train400:
`car / building / traffic light / sign`. There is **no tree prompt** and no mapping
of vegetation to tree. Model/source/config hashes, FP32/eager execution, score
0.50, mask threshold 0.50 and candidate floor 0.01 are frozen before val inference.
Do not adjust them based on smoke or full-val results. All seven methods must be
reported, even if enhancement reduces accuracy.

1. Run the notebook with its defaults (`RUN_PIPELINE=False`, `SMOKE_TEST=True`)
   to verify the protocol and all 106 RGB/GT pairs on CPU.
2. Set `RUN_PIPELINE=True`, keep `SMOKE_TEST=True`, `FORCE_NEW_RUN=False` and
   `DEVICE="cuda"`. Two fixed val frames produce **14 inputs / 56 predictions**.
   This is an implementation check, not a tuning opportunity.
3. Replay the completed smoke with unchanged controls. Confirm **zero new SAM
   calls**, matching scores and intact source/input/output hashes.
4. Change only `SMOKE_TEST=False` and run all stages. Full coverage is
   **742 inputs / 2,968 predictions**. After interruption, keep the same controls
   and rerun to resume. Do not edit protected files or rewrite signatures.
5. Commit the executed notebook and compact `mutual/results/acdc_val106/`
   JSON/CSV/figures, reset the execution controls to their safe defaults while
   preserving outputs, and exclude machine-local `latest_run.json`.
6. Upload the raw run TAR, its SHA-256 and per-file manifest to the shared Drive.
   Return the links, exact code commit, CUDA/package environment, elapsed time,
   2,968 fresh predictions and replay verification in the handoff issue.

No train20/train400/self57 predictions are imported. Smoke/full output namespaces
are separate, with strict same-run resume. No GPU inference has been performed
for val in this handoff; synthetic tests and CPU data checks are recorded in
`results/acdc_val106/implementation_checks.json`.

### Final report tables

Keep four scopes separate: ACDC train400 (development, four classes), ACDC val106
(official validation, four classes), self-collected road41 (development, five
classes), and helicopter16 (demonstration with sparse GT). All57 is supplementary.
Pool confusion counts before calculating per-class IoU and mIoU, and include
class support, delta versus Original, per-sequence/clip results and runtime.
Do not average image mIoUs or compare unlike class scopes as the same benchmark.

Current road41 results are Original **46.65%** and Li–Brown 0.5 **46.90%** (about
**+0.25 percentage points**). That small observed difference has no uncertainty
analysis and should not be presented as a proven general improvement. Helicopter
Original building IoU is **50.25%**; its pooled target-class mIoU is **12.56%**
with four nonzero-union classes. Traffic light is N/A, while car/tree have no GT
but do have false-positive predictions; those IoUs remain zero. Do not discard
those classes after seeing the results. Self57 GT remains provisional.

## Combined exposure and reflection extension (December 4, 2026)

Handout #6 asks for a combined-artifact result on overall system performance.
Notebook [06_combined_pipeline_benchmark.ipynb](06_combined_pipeline_benchmark.ipynb)
adds two ordered compositions to the three fixed references Original, Exposure B,
and Li–Brown 0.5. The component-selection rule ranks the completed train400
exposure alternatives (A/B/Exposure-slot) and reflection alternatives
(Li–Brown 0.5/1.0/RDNet) separately. It selects B (67.2655% mIoU) and Li–Brown 0.5
(65.2417%), even though the latter does not beat Original on train.

This protocol was added **after** reviewing the original single-method val results.
Report that timing explicitly. It is a fixed post-hoc extension, not a fresh
blind validation experiment. Report both orders without changing settings or
selecting a winner from one favorable validation image.

### Computation and data contract

- `exposure_then_reflection`: estimate reflection on the actual output of B.
- `reflection_then_exposure`: apply B to the partial-strength reflection output.
- Round to RGB uint8 between stages, matching each standalone PNG interface.
  Save both the intermediate and final native-size images; no resize or GT input.
- Reuse the exact archived self57 target PNGs from the previous completed run.
  Do not rasterize polygons again or change the provisional annotation policy.
- Use four prompts for ACDC, five including tree for self57; keep road41 and
  helicopter16 separate. No vegetation-to-tree mapping in ACDC.
- Only the two new conditions trigger inference. The three reference scores
  come from pinned JSON files, not imported prediction caches. Matching SAM
  provenance, processor, CUDA GPU, package versions, and preparation environment
  are checked before combining results. Incompatible hardware/settings must not
  be bypassed; they require a separate experiment with fresh references.

### Gary's execution steps

1. Keep the same environment and SAM checkpoint used for val106/self57. No new
   learned-preprocessor assets are required. Ensure ACDC RGB/GT and the verified
   `data/external/self_collected57_v1/` release are available. Preserve the original
   `outputs/mutual/self_collected57/20261130T193628_234140Z/summary.json` and
   `targets/` for exact GT copying. Their hashes are pinned in the new protocol.
2. Open Notebook 06. Use `RUN_PREPROCESS=True`, `RUN_INFERENCE=True`,
   `SMOKE_TEST=True`, `FORCE_NEW_RUN=False`. The smoke checks use two fixed frames
   per dataset: **8 new RGB inputs / 36 class queries** in total.
3. Replay unchanged. Confirm **zero new SAM queries**, unchanged predictions and
   matching scores. Do not use smoke images or scores for tuning.
4. Change only `SMOKE_TEST=False`. Run All for **326 new inputs / 1,418 queries**:
   val106 contributes 212 inputs/848 queries; self57 contributes 114/570.
   After interruption, keep the same controls to resume. Do not edit protected
   source/config files mid-run or copy a Mac preparation cache onto Linux.
5. Keep full compact outputs under `mutual/results/combined/<dataset>/`, including
   pooled five-condition tables, per-class scores, per-sequence/clip results,
   target support and paired single-image diagnostics. `matched_per_image.csv`
   is for single-image explanation; never average it to obtain pooled mIoU.
6. Preserve raw runs under `outputs/mutual/combined/full/<dataset>/<timestamp>/`
   for the existing archive/hash/Drive handoff. Reset notebook controls to
   `RUN_INFERENCE=False`, `SMOKE_TEST=True`, `FORCE_NEW_RUN=False`, preserving
   outputs before sharing. The notebook does not push or upload automatically.

The fixed coexistence illustration is `video02_candidates__000001`: its original
image shows a blue screen-like reflection on the left, bright windows, and a dark
facade. It was chosen by frame order and inspected before composed SAM results.
This visual evidence does not label all self57/ACDC images as dual-artifact cases.
Use the shared full-dataset scores plus this paired qualitative example, and
state that ACDC lacks verified reflection-severity labels. A harmful composition
is still a valid result and belongs in both the final report and presentation.

Local validation is recorded in
[`results/combined/implementation_checks.json`](results/combined/implementation_checks.json):
33 tests passed; all seven notebook code cells executed without errors; four real
smoke frames produced eight final inputs and eight intermediate PNGs; preparation
replay skipped recomputation and preserved input/GT hashes. No real SAM query has
run for this extension. macOS NumPy matrix-product warnings were retained, with
zero difference from independent scalar luma accumulation. The four self57
intermediate images were also pixel-identical to their archived standalone B/R
inputs. CUDA smoke, full inference and composed semantic scores remain pending.
