# Exposure correction (Yun-Tong)

This folder holds the exposure-correction methods and Yun-Tong's individual exposure experiments.

- **Shared code:** the shared data, `sam3_baseline/`, `evaluation/` and LaTeX stay at the repository root.
- **Shared benchmarks:** they are in [`mutual/`](../mutual/README.md).

## Methods

| Method | Code | Summary |
|---|---|---|
| **A: global** | [`exposure/classical.py`](exposure/README.md) | Global gamma curve with highlight compression |
| **B: local** | [`exposure/classical.py`](exposure/README.md) | Self-guided filter splits luma into base and detail; only the base is tone-mapped, then the detail is added back |
| **Exposure-slot** | [`exposure/slot.py`](exposure/README.md#frozen-exposure-slot) | Official pretrained MSEC level-2 model, frozen |

## Notebooks

The notebooks are listed in the order they were developed. Notebooks 05–07 work on the five-frame road pilot in [`data/pilots/road_pilot_001/`](../data/README.md).

| Notebook | What it does | Results |
|---|---|---|
| [05 Dataset review](notebooks/05_dataset_review.ipynb) | CPU only: the five pilot frames, 46 annotation polygons, format checks and review status | — |
| [05b Prompt sanity check](notebooks/05b_prompt_sanity_check.ipynb) | 20 real SAM 3 runs: 4 prompts × 5 frames. Counts, scores and per-object overlays; no GT scoring | [road_prompt_check](../results/road_prompt_check/README.md) |
| [06 Classical exposure](notebooks/06_classical_exposure.ipynb) | Original / gamma-only / A / B with fixed settings, plus SAM 3 inference (80 runs). Sections 8–11 add a CPU preview of the full proposal parameter grid | [classical_exposure](../results/classical_exposure/README.md), [classical_exposure_grid](../results/classical_exposure_grid/README.md) |
| [07 Local filter sensitivity](notebooks/07_local_filter_sensitivity.ipynb) | CPU: guided-filter radius × regularization (9 settings) at a fixed tone curve | [local_filter_sensitivity](../results/local_filter_sensitivity/README.md) |
| [08 Exposure-slot demo](notebooks/08_exposure_slot_demo.ipynb) | The frozen Exposure-slot model with SAM 3 on two images (one self-collected, one ACDC), with per-class IoU | [exposure_slot_demo](results/exposure_slot_demo/README.md) |

The dataset-level comparison of A, B and Exposure-slot is in the shared train400, val106 and self-collected benchmarks.

### Rerun switches

| Notebook | Switch | Effect |
|---|---|---|
| 05 | — | Needs no model weights or GPU |
| 05b | `RUN_INFERENCE=False` | Loads the saved results instead of running SAM 3 |
| 06 | `RUN_SAM3=False` | Reruns only the CPU exposure step and reads the saved SAM 3 predictions |
| 07 | `RUN_CPU=False` | Loads the saved results |
| 08 | `RUN_INFERENCE`, `RUN_SAM3`, `RUN_METRICS` | Each defaults to replaying saved data |

Start Jupyter from the repository root with `jupyter lab yun_tong/notebooks` and use the **Python (SAM 3 demos)** kernel.

## Files

| Path | Contents |
|---|---|
| `exposure/classical.py` | Methods A and B |
| `exposure/slot.py` | Frozen Exposure-slot adapter |
| `exposure/pilot.py` | Notebook 06 runner: reproducible outputs, fixed SAM 3 inference and Original-cache checks |
| `classical_grid.py` | Notebook 06 full parameter grid (CPU) |
| `local_sensitivity.py` | Notebook 07 runner |
| `slot_demo.py`, `slot_sam_demo.py`, `slot_semantic_demo.py` | Notebook 08: enhancement, SAM 3 inference, and semantic GT conversion with scoring |
| `configs/classical_pilot.json` | Fixed four-condition settings for notebook 06 (not tuned for accuracy) |
| `configs/exposure_plan.json` | Parameter grid planned in the proposal |
| `configs/local_sensitivity.json` | Notebook 07 grid |
| `configs/pilot.json`, `configs/initial_batch.json` | Pilot selection rules and frame choices |
| `configs/exposure_slot_*.json` | Notebook 08 inputs and asset hashes |
| `results/exposure_slot_demo/` | Notebook 08 exports |
