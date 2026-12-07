# Self-collected dataset (road_v1)

**Final dataset: 57 annotated images.**

| | |
|---|---|
| Road windshield (development) | 41 images from 5 clips (`video02`–`video06`) |
| Helicopter (demo) | 16 images (`video01`) |
| Annotations | 524 COCO polygons: car, building, traffic light, sign, tree |
| Membership | [`active_dataset.json`](active_dataset.json): images, hashes and the exclusion decision |
| Download | [Google Drive ZIP](https://drive.google.com/file/d/1kWxLyeO0ofshBCZj-BhNFgM9hCiT9Etl/view?usp=drivesdk); receipt and checksums in [`releases/`](releases/README.md) |

**Setup:**

1. Extract the ZIP to `data/external/self_collected57_v1/`.
2. Verify it with `python3 data/external/self_collected57_v1/dataset_package.py verify`.
3. Follow the [data sharing pipeline](../../mutual/DATA_SHARING_PIPELINE.md).

`video02_candidates__000000.png` was excluded because it was missing from the CVAT export. The original 58-image package (`text/batch_001/`) is kept as an archive.

## How the dataset was built

The data was built in seven steps:

1. **Candidate frames.** All six full-length videos were sampled at 1 fps, giving 413 candidate PNGs at 720×1280. Per-video counts are 217 / 5 / 54 / 82 / 31 / 24 for videos 01–06; see [extraction.json](extraction.json).
   - The colour conversion is the fixed HDR → SDR Hable pipeline: HLG/BT.2020 sources, Dolby Vision base layer only, 1000-nit peak assumption.
   - Sources and their hashes are in [source.json](source.json).
2. **Session registry.** Each clip was registered in [`data/splits/sessions.json`](../splits/README.md). The helicopter clip is a demo; the road clips form one development session.
3. **Manual selection.** Both team members picked frames covering different lighting, reflections, object sizes and classes, and avoided near-duplicate neighbours. Frames were not chosen by SAM success. See [COLLABORATIVE_SELECTION.md](COLLABORATIVE_SELECTION.md).
4. **Freezing.** `python -m evaluation.shared_selection freeze` packaged the selection into a fixed CVAT image task (`text/batch_001/`), recording the source, hash and selector of every frame.
5. **Annotation.** CVAT instance polygons were drawn on the Original frames, following the [annotation protocol](../../evaluation/ANNOTATION_PROTOCOL.md) with tree added as a fifth class. They were exported as COCO 1.0 instances.
6. **Checks.** The annotations were validated with `python -m evaluation.pilot inspect`, then converted into five-class semantic targets (see [evaluation/README.md](../../evaluation/README.md)).
7. **Release.** `scripts/dataset_package.py` built the portable ZIP with a standalone verifier.

Every preprocessing condition uses the same images and the same GT.

## Local layout (not tracked)

```text
data/road_v1/
  linked/          # optional symlinks to local copies of the Drive frames, tracking clips and raw videos
  raw/             # original videos
  prepared/        # 1 fps candidate frames with manifest.json, one folder per clip
  text/batch_001/      # original 58-image CVAT package (archive)
  text/batch_001_57/   # active 57-image, five-class batch
  annotations/     # CVAT exports and annotations.coco.json
  processed/       # preprocessed images
  tracking/        # continuous clips (video tracking was not pursued)
```

Link local copies of downloaded data with:

```bash
python scripts/link_road_data.py link frames '/path/to/downloaded/frames'
python scripts/link_road_data.py status
```

The link tool refuses to overwrite existing paths.
