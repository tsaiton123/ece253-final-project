# Nighttime Road Object Segmentation through Windshields

**Exposure Adjustment and Reflection Removal for SAM 3** · ECE 253 Final Project, Fall 2026

Team Helicopter: Yun-Tong Tsai · Gary Weng

## Overview

Video recorded through a car windshield at night has two artifacts that hurt object recognition:

- **Exposure:** dark regions lose detail, while street lights and windows saturate.
- **Reflections:** the dashboard and in-car screens reflect onto the glass.

We test whether classical or learned preprocessing reduces these artifacts enough to improve a **frozen** segmentation model.

The pipeline:

1. Preprocess each frame.
2. Run SAM 3 (`facebook/sam3`, revision `3c879f39`) with one text prompt per class.
3. Merge the masks into a semantic map.
4. Score with **pooled mIoU**: confusion counts are summed over all images before computing per-class IoU.

SAM 3, its prompts and its thresholds are identical for every condition; only the preprocessing changes.

| Artifact | Methods | Code |
|---|---|---|
| Exposure | **A:** global gamma + highlight compression<br>**B:** local base/detail tone mapping with a self-guided filter<br>**Exposure-slot:** pretrained learned enhancer (MSEC level 2) | [`yun_tong/exposure/`](yun_tong/exposure/README.md) |
| Reflection | **Li–Brown** (CVPR 2014): relative-smoothness layer separation, at strengths 0.5 and 1.0<br>**RDNet:** pretrained single-image reflection-removal network (XReflection) | [`gary/reflection/`](gary/reflection/README.md) |
| Both | Best exposure and best reflection method, composed in both orders | [`mutual/combined.py`](mutual/combined.py) |

## Datasets

| Dataset | Role | Images | Classes |
|---|---|---:|---|
| ACDC night, train | Method selection | 400 | car, building, traffic light, sign |
| ACDC night, val | Final evaluation (untouched until the methods were frozen) | 106 | same 4 |
| Self-collected | Windshield footage (development/demo) | 57 (41 road + 16 helicopter) | same 4 + tree |

- **ACDC** is not redistributed here; see [data/external/acdc/](data/external/acdc/README.md).
- **Self-collected data:** 57 frames from 6 videos, annotated with 524 COCO polygons. The labels are provisional.
  - Download: [Google Drive ZIP](https://drive.google.com/file/d/1kWxLyeO0ofshBCZj-BhNFgM9hCiT9Etl/view?usp=drivesdk).
  - Checksums and release notes: [data/road_v1/releases/](data/road_v1/releases/README.md).

## Results

All values are pooled mIoU (%). Δ is the change versus Original, in percentage points.

### Single methods (7 conditions)

| Condition | ACDC train400 | ACDC val106 | Self-collected road (41) |
|---|---:|---:|---:|
| Original | 66.20 | 62.48 | 46.65 |
| Exposure A (global) | +0.72 | +0.99 | −0.82 |
| **Exposure B (local)** | **+1.06** | **+0.99** | −0.94 |
| Exposure-slot | +0.29 | −1.35 | −1.57 |
| Li–Brown 0.5 | −0.96 | −1.08 | +0.25 |
| Li–Brown 1.0 | −4.65 | −6.48 | −3.10 |
| RDNet | −4.56 | −2.76 | −2.39 |

### Reflection parameter sweep

The sweep covered 241 settings, tuned on the self-collected road frames. Leave-one-clip-out means each setting is chosen on 4 clips and scored on the held-out 5th clip.

| Tuned setting | Self-collected best (in-sample) | Leave-one-clip-out | ACDC val106 |
|---|---:|---:|---:|
| Li–Brown (λ = 1000, strength 0.75) | +4.40 | −2.43 | −0.69 |
| RDNet (scale 0.875, strength 0.5) | +3.40 | +1.90 | −0.02 |

### Combined artifacts (both orders)

| Pipeline | ACDC val106 | Self-collected road | Self-collected helicopter |
|---|---:|---:|---:|
| Original (mIoU) | 62.48 | 46.65 | 12.56 |
| **Exposure B only** | **+0.99** | −0.94 | −0.17 |
| B → Li–Brown 0.5 | −0.19 | −0.05 | +0.04 |
| Li–Brown 0.5 → B | −0.03 | +0.11 | −0.31 |
| B → tuned RDNet | +0.21 | +0.23 | −0.02 |
| tuned RDNet → B | +0.27 | +0.66 | +0.05 |

### Conclusions

- **Exposure:** local exposure correction (B) gives a small, consistent gain on ACDC night (+1.06 train, +0.99 val). It does not transfer to our windshield clips.
- **Reflection:**
  - Reflection removal hurts segmentation at its default settings.
  - Tuning removes the damage (RDNet −0.02 on val) but never helps.
  - In-sample tuning gains on 41 images were selection bias.
- **Combined:** no combination in either order beats exposure correction alone.

Per-class IoU, per-sequence and per-clip scores, and figures are in [`mutual/results/`](mutual/README.md). The report is [`latex/final_report.tex`](latex/README.md).

## Repository layout

| Path | Contents |
|---|---|
| [`mutual/`](mutual/README.md) | **Shared benchmarks.** Notebooks 01–06, runners, frozen configs, result tables and figures |
| [`yun_tong/`](yun_tong/README.md) | Exposure methods (A, B, Exposure-slot) and exposure experiments |
| [`gary/`](gary/README.md) | Reflection methods (Li–Brown, RDNet) and reflection experiments |
| [`sam3_baseline/`](sam3_baseline/) | Frozen SAM 3 wrapper: model download, frame preparation and per-frame inference CLI |
| [`evaluation/`](evaluation/README.md) | Annotation checks, semantic IoU and mask AP scoring, data selection tools |
| [`data/`](data/README.md) | Sample frames, the annotated pilot, dataset manifests and release receipts |
| [`notebooks/`](notebooks/README.md) | Early SAM 3 feature demos (text, visual prompts, automatic masks, video tracking) |
| [`results/`](results/) | Outputs of the early demos and the five-image exposure pilots |
| [`latex/`](latex/README.md) | Proposal and final report sources |
| [`scripts/`](scripts/) | Setup, export and repository-check utilities |
| [`tests/`](tests/) | Unit tests (synthetic fixtures; not research data) |

## Setup

The project needs **Python 3.12** and FFmpeg/ffprobe for video preparation.

```bash
git clone https://github.com/tsaiton123/ece253-final-project.git
cd ece253-final-project
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[inference,notebooks]'
source .venv/bin/activate
```

SAM 3 weights are gated. Request access on the [model page](https://huggingface.co/facebook/sam3), then:

```bash
hf auth login
python -m sam3_baseline download-model --model-dir models/sam3
python -m sam3_baseline doctor --model-dir models/sam3
python -m ipykernel install --prefix .venv --name sam3-demos --display-name 'Python (SAM 3 demos)'
```

The learned methods need extra assets. Each script downloads the official checkpoint and checks its pinned hash:

```bash
uv pip install --python .venv/bin/python -r requirements-exposure-slot.txt -r requirements-reflection-ai.txt
python scripts/setup_exposure_slot.py
python scripts/setup_reflection_ai.py
```

Run the `mutual/` notebooks with the **Python (SAM 3 demos)** kernel.

- **Without a GPU:** every benchmark notebook defaults to replaying or displaying the saved results, with no model calls.
- **To rerun inference:** set `RUN_INFERENCE=True` (notebook 06) or `RUN_PIPELINE=True` (notebooks 03–05). See [mutual/README.md](mutual/README.md).
- **Hardware used:**
  - Benchmarks: an RTX 4070 SUPER (CUDA).
  - Early demos and pilots: an Apple M4 Pro (MPS).

## Tests

```bash
python -m unittest discover -s tests
python scripts/check_repository.py
```

## Not included in this repository

The following are kept out of Git:

- SAM 3 and other model weights.
- The original MOV recordings and the ACDC images.
- Raw inference runs under `outputs/`: full-resolution inputs, per-prompt masks and caches.

Each benchmark exports compact, hash-verified tables, figures and provenance records to `mutual/results/`. The raw runs for the final benchmarks are archived on Google Drive with per-file SHA-256 manifests.

## References

- [SAM 3](https://github.com/facebookresearch/sam3) and its [model card](https://huggingface.co/facebook/sam3)
- [ACDC dataset](https://acdc.vision.ee.ethz.ch/)
- Li and Brown, "Single Image Layer Separation using Relative Smoothness," CVPR 2014
- [Exposure-slot](https://github.com/kdhRick2222/Exposure-slot)
- [XReflection / RDNet](https://github.com/hainuo-wang/XReflection)
- He, Sun and Tang, [Guided Image Filtering](https://people.csail.mit.edu/kaiming/eccv10/index.html), ECCV 2010
