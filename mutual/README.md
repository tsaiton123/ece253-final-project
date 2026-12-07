# Shared benchmarks

This folder holds the experiments that compare both team members' methods under one frozen protocol:

- the same images, GT mapping and SAM 3 checkpoint;
- the same prompts and thresholds (candidate score 0.01, mask 0.5, display 0.5).

Exposure methods live in [`yun_tong/exposure/`](../yun_tong/exposure/README.md) and reflection methods in [`gary/reflection/`](../gary/reflection/README.md).

## Metric

The metric is **pooled semantic mIoU** over the project classes. The full rules are in the [evaluation plan](../evaluation/semantic_evaluation_plan.json).

- **Merging masks:**
  - Accepted masks of the same class are unioned.
  - Where two classes overlap, each pixel goes to the instance with the highest confidence.
- **Pooling:** confusion counts are pooled over every image before IoU is computed, so small images do not dominate.
- **ACDC classes:** labelTrainIds are mapped to car, building, traffic light and traffic sign. ID 255 is ignored.
  - The SAM prompt `sign` is broader than ACDC's traffic-sign class.
  - ACDC vegetation is not scored as tree.
- **Self-collected classes:** the polygons are converted to five-class semantic targets, adding tree.
  - A foreground class (car, traffic light or sign) overrides building and tree.
  - Pixels where two foreground classes overlap are ignored, as are building/tree overlaps with no foreground class.
  - These labels are provisional.

The scores are not instance AP and not the official ACDC 19-class benchmark.

## Notebooks

The notebooks run in order. Each one is committed with its executed outputs.

| # | Notebook | Data | Conditions | Status |
|---|---|---|---|---|
| 01 | [Midterm two-image inference](01_midterm_two_image_inference.ipynb) | 1 self-collected + 1 ACDC image | Original, A, B, Li–Brown 0.5 / 1.0 | Qualitative figures for the midterm |
| 02 | [ACDC train pilot](02_acdc_train_benchmark.ipynb) | ACDC night/train, 20 images | 5 conditions | Complete: [results](results/acdc_train20/README.md) |
| 03 | [ACDC train400](03_acdc_train400_benchmark.ipynb) | ACDC night/train, 400 images | 7 conditions | Complete: used for method selection |
| 04 | [Self-collected 57](04_self_collected57_benchmark.ipynb) | 41 road + 16 helicopter | 7 conditions, 5 classes | Complete and audited |
| 05 | [ACDC val106](05_acdc_val106_benchmark.ipynb) | ACDC night/val, 106 images | 7 conditions | Complete: final held-out evaluation |
| 06 | [Combined pipeline](06_combined_pipeline_benchmark.ipynb) | val106 + self-collected 57 | B → LB 0.5 and LB 0.5 → B | Complete |

The 7 conditions are:

- Original
- Exposure A (global) and Exposure B (local)
- Li–Brown at strengths 0.5 and 1.0
- Exposure-slot
- RDNet

Exposure-slot and RDNet use their official pretrained checkpoints, frozen.

### Rerunning

Use the **Python (SAM 3 demos)** kernel.

- **Default (no GPU needed):** notebooks run their CPU checks and display the saved results; they do not call SAM.
- **To rerun inference:** set `RUN_PIPELINE=True` (03–05) or `RUN_INFERENCE=True` (06).
  1. Run the smoke test (`SMOKE_TEST=True`).
  2. Replay it to confirm zero new model calls.
  3. Run full coverage with `SMOKE_TEST=False`.
- **Caching:** runs are resumable. Every cached input, mask and confusion matrix is hash-verified before reuse.
- Step-by-step setup and run instructions are in [DATA_SHARING_PIPELINE.md](DATA_SHARING_PIPELINE.md).

## Results

All values are pooled mIoU (%). Changes are in percentage points versus Original.

### ACDC night: train400 (selection) and val106 (final)

| Condition | train400 | Δ | val106 | Δ |
|---|---:|---:|---:|---:|
| Original | 66.20 | 0.00 | 62.48 | 0.00 |
| Exposure A | 66.92 | +0.72 | 63.47 | +0.99 |
| Exposure B | **67.27** | **+1.06** | **63.47** | **+0.99** |
| Li–Brown 0.5 | 65.24 | −0.96 | 61.39 | −1.08 |
| Li–Brown 1.0 | 61.55 | −4.65 | 56.00 | −6.48 |
| Exposure-slot | 66.49 | +0.29 | 61.12 | −1.35 |
| RDNet | 61.64 | −4.56 | 59.72 | −2.76 |

- Methods were selected on train400 only.
- val106 was opened once, after the methods were frozen.
- Per-class and per-sequence results are in [`results/acdc_train400/`](results/acdc_train400/) and [`results/acdc_val106/`](results/acdc_val106/).

### Self-collected (five classes)

| Condition | Road (41) | Δ | Helicopter (16) | Δ |
|---|---:|---:|---:|---:|
| Original | 46.65 | 0.00 | 12.56 | 0.00 |
| Exposure A | 45.83 | −0.82 | 12.43 | −0.13 |
| Exposure B | 45.71 | −0.94 | 12.39 | −0.17 |
| Li–Brown 0.5 | 46.90 | +0.25 | 11.96 | −0.60 |
| Li–Brown 1.0 | 43.55 | −3.10 | 10.57 | −2.00 |
| Exposure-slot | 45.08 | −1.57 | 12.13 | −0.44 |
| RDNet | 44.26 | −2.39 | 12.49 | −0.07 |

- Road frames are the development set. Helicopter frames are a demo and are reported separately.
- A pooled all-57 table is in [`results/self_collected57/summary.csv`](results/self_collected57/summary.csv) as a supplement.
- Per-clip figures are in [`results/self_collected57/figures/`](results/self_collected57/figures/).

### Reflection parameter sweep

[`reflection_tuning.py`](reflection_tuning.py) searched **241 settings** on the 41 self-collected road frames. The grids are in [`configs/reflection_tuning.json`](configs/reflection_tuning.json).

- **Li–Brown:** λ, threshold, iterations, strength and luma gain.
- **RDNet:** inference scale, strength and luma gain.

The honest estimate is leave-one-clip-out: choose the best setting on 4 of the 5 road clips, score the held-out clip, and pool. The selected settings were then confirmed on ACDC val106.

| Setting | Self-collected best (in-sample) | Leave-one-clip-out | ACDC val106 |
|---|---:|---:|---:|
| Li–Brown (λ = 1000, thr 0.1, 1 iteration, strength 0.75) | +4.40 | −2.43 | −0.69 |
| RDNet (scale 0.875, strength 0.5) | +3.40 | +1.90 | −0.02 |

The in-sample Li–Brown gain is selection bias on 41 images. Tuned RDNet is harmless but not helpful.

The SAM feature-reuse shortcut used for speed was checked pixel-identical to the official runs. Results are in [`results/reflection_tuning/`](results/reflection_tuning/).

### Combined exposure and reflection

[Notebook 06](06_combined_pipeline_benchmark.ipynb) composes the best train400 exposure method (B) with the best train400 reflection method (Li–Brown 0.5) in both orders.

- Each stage is re-estimated on the previous stage's output.
- The image is rounded to uint8 between stages.

A separate set of compositions uses the tuned reflection settings. Those self-collected numbers are in-sample.

| Pipeline | ACDC val106 Δ | Road Δ | Helicopter Δ |
|---|---:|---:|---:|
| Exposure B only | **+0.99** | −0.94 | −0.17 |
| B → Li–Brown 0.5 | −0.19 | −0.05 | +0.04 |
| Li–Brown 0.5 → B | −0.03 | +0.11 | −0.31 |
| B → tuned Li–Brown | +0.25 | +3.38 | — |
| tuned Li–Brown → B | −0.50 | +2.72 | — |
| B → tuned RDNet | +0.21 | +0.23 | — |
| tuned RDNet → B | +0.27 | +0.66 | — |

No composition beats Exposure B alone on ACDC val106. Results are in [`results/combined/`](results/combined/) and [`results/reflection_tuning/compose_summary.json`](results/reflection_tuning/compose_summary.json).

## Files

| Path | Contents |
|---|---|
| `acdc_benchmark.py`, `acdc_train400.py`, `acdc_val.py` | ACDC runners (train20 pilot, train400, val106) |
| `self_collected57.py`, `self_collected57_report.py` | Self-collected runner, plus a figure refresh from saved runs |
| `combined.py` | Two-order composition runner (notebook 06) |
| `reflection_tuning.py` | Reflection parameter sweep, leave-one-clip-out, ACDC confirmation and tuned compositions |
| `report_inference.py`, `evaluate_figure_metrics.py` | Notebook 01 inference, figures and single-image metrics |
| `configs/` | Frozen settings and image/GT selections with hashes |
| `results/` | Exported score tables (`summary.csv`, `per_image.csv`, `metrics.json`), GT support, figures and validation records |
| `figures/` | Midterm report figures from notebook 01 |
| [`DATA_SHARING_PIPELINE.md`](DATA_SHARING_PIPELINE.md) | Dataset packaging, transfer and verification, plus step-by-step run instructions |

### Earlier partial analysis (train400, 53 frames)

[`results/acdc_train400_partial/`](results/acdc_train400_partial/) is an analysis of an interrupted train400 run. It covers the 53 frames, all from sequence GOPR0351, that had all six conditions available at that point.

It is kept only as a historical record. The complete train400 table above supersedes it.

## Notes and limitations

- **Labels:** self-collected labels are provisional; independent annotation review was not completed.
- **No reflection-severity labels:** ACDC was filmed in front of the windshield, so reflection-removal results there measure downstream impact, not reflection removal.
- **Single model:** all results use one segmentation model, with frozen prompts and thresholds.
- **Small differences:** gains below about 1 pp are small; no significance test was run.
- **Not in Git:** raw runs (inputs, masks, caches) are kept under `outputs/` and archived on Drive with SHA-256 manifests.
