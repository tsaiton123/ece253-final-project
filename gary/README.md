# Reflection removal (Gary)

This folder holds the reflection-removal methods and Gary's individual reflection experiments.

- **Shared code:** the shared data, `sam3_baseline/`, `evaluation/` and LaTeX stay at the repository root.
- **Shared benchmarks:** they are in [`mutual/`](../mutual/README.md), including the [parameter sweep](../mutual/README.md#reflection-parameter-sweep).

## Methods

| Method | File | Summary |
|---|---|---|
| **Li–Brown** (CVPR 2014) | [`reflection/li_brown.py`](reflection/README.md) | Classical relative-smoothness layer separation. A NumPy port of the authors' released MATLAB code (`septRelSmo.m`) |
| **RDNet** | [`reflection/ai.py`](reflection/ai.py) | Pretrained XReflection RDNet (commit `38512e1e`, `rdnet-26.4849.ckpt`), frozen inference |

Both methods expose a strength blend `out = (1 − s)·I + s·E`, where `E` is the method's estimate of the background (transmission) layer.

RDNet details:

- The input is reflect-padded to a multiple of 32 and cropped back after inference.
- The parameter sweep adds an optional inference scale. The image is downscaled (area), passed through RDNet, and the residual is upsampled (bilinear) and added to the input.

Setup for RDNet:

```bash
uv pip install --python .venv/bin/python -r requirements-reflection-ai.txt
python scripts/setup_reflection_ai.py   # downloads the source and checkpoint, checks pinned SHA-256
```

## Files

| Path | Contents |
|---|---|
| `reflection/li_brown.py` | Li–Brown separation; see [reflection/README.md](reflection/README.md) |
| `reflection/ai.py` | `ReflectionAI` adapter for RDNet |
| `reflection/pilot.py` | Runner for notebook 01; reuses `yun_tong/exposure/pilot.py` for SAM 3 inference |
| `configs/li_brown.json` | Default Li–Brown parameters |
| `configs/li_brown_pilot.json` | Fixed three-condition pilot: Original, strength 0.5 and strength 1.0, with the authors' demo parameters |
| `configs/reflection_ai.json` | Pinned RDNet source files and checkpoint hashes |
| `notebooks/01_li_brown_reflection.ipynb` | Five-image Li–Brown pilot |

Tests: `tests/test_li_brown.py`, `tests/test_li_brown_pilot.py`, `tests/test_reflection_ai.py` and `tests/authors_reference.py`. They use synthetic fixtures, not research data.

## Notebook 01: five-image Li–Brown pilot

[Notebook 01](notebooks/01_li_brown_reflection.ipynb) runs Li–Brown at strengths 0.5 and 1.0 on the five development frames.

- **Saved outputs:** they come from a CPU-only run (`RUN_SAM3=False`), so the notebook shows no SAM 3 results.
- **To run SAM 3:**
  1. Set `RUN_SAM3=True` on a machine with the weights.
  2. Optionally set `SAM3_DEVICE` (default `cuda`).
  3. Export the run with `python scripts/export_li_brown_pilot.py <run-dir>`.

The dataset-level Li–Brown and RDNet results are in the shared benchmarks.

**Correction:** an earlier port followed the paper's text and over-smoothed the image. It was replaced by the current port, which follows the authors' code, and the earlier SAM 3 results were discarded.
