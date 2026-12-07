# Exposure methods

| File | Contents |
|---|---|
| [`classical.py`](classical.py) | Method A (global gamma and highlight curve) and method B (self-guided base/detail), as defined in the proposal |
| [`slot.py`](slot.py) | Adapter for the frozen official Exposure-slot model |
| [`pilot.py`](pilot.py) | Reproducible outputs, fixed SAM 3 inference and Original-cache checks for [notebook 06](../notebooks/06_classical_exposure.ipynb) |

## Classical A/B API

```python
from yun_tong.exposure import ExposureConfig, enhance

# image: H×W×3 RGB float32 in [0, 1], display-encoded BT.709
config = ExposureConfig(method="local", gamma=0.85, highlight_strength=1.0)
enhanced = enhance(image, config)
```

**Input and output:**

- The input is never modified. The output keeps the same size, RGB float32 and range `[0, 1]`.
- Nothing is cropped, resized, de-reflected or sharpened.
- uint8 input and arrays containing NaN are rejected, to avoid silently changing the input scale.
- Before SAM 3, outputs are rounded to RGB uint8 PNG. This quantization step is recorded.

### Formulas

- **Luma:** `Y = 0.2126 R + 0.7152 G + 0.0722 B` on display-encoded RGB. This is an approximate luma, not linear luminance.
- **Method A:** `z = Y**gamma`, `u = max((z − k) / (1 − k), 0)`, then `S(z) = z − a·(1 − k)·u²·(1 − u)`.
- **Method B:**
  1. A self-guided filter produces the base `B`.
  2. The base is tone-mapped: `B' = S(B**gamma)`.
  3. Luma is rebuilt: `Y' = (Y + eps)·(B' + eps) / (B + eps) − eps`.
- **Applying the new luma:** RGB is multiplied by `Y'/Y`.
  - Where `Y ≤ 1e-6`, the original RGB is kept, to avoid amplifying division noise.
  - Each channel is then clipped.
  - `enhance_with_diagnostics` also returns the fraction of clipped pixels and of near-black guarded pixels.
- **Filter settings:** B defaults to radius 16 and regularization 0.001. The filter uses float64 integral images for normalized box means over truncated windows, with no OpenCV or SciPy dependency.

The guided filter follows [He, Sun and Tang, Guided Image Filtering](https://people.csail.mit.edu/kaiming/eccv10/index.html). This is an independent NumPy implementation, verified against a separate per-window reference. The proposal formulas are in [main.tex](../../latex/main.tex).

### Limitations

- The highlight curve keeps the 0 and 1 endpoints, so it cannot recover detail that is already saturated.
- Brightening dark regions can make noise more visible.
- RGB clipping can shift colours.
- Lower brightness or more model detections is not by itself an improvement in quality.

## Frozen Exposure-slot

**Loading:**

- The adapter verifies the pinned source and checkpoint SHA-256 hashes.
- It imports the unmodified official two-level architecture and strictly loads `MSEC_level2.pth`.
- It runs in evaluation mode with gradients disabled, under `torch.inference_mode()`.
- Missing or changed assets raise an error; there is no fallback to random weights.

**Inference:**

- Inputs are RGB float32 in `[0, 1]`, without ImageNet normalization.
- Reflect-padding to a multiple of 4, followed by cropping, preserves the original grid. There is no resizing or tiling.
- The second argument of the official inference call is an auxiliary placeholder, not a clean-image target.
- The output is clamped to `[0, 1]`.

```python
from yun_tong.exposure.slot import ExposureSlot

model = ExposureSlot(repo_root, device="auto")
enhanced, diagnostics = model.enhance(image_rgb_float32)
```

**Setup:** from the repository root, run `python scripts/setup_exposure_slot.py`. Add only `requirements-exposure-slot.txt` to the existing inference environment. No training or fine-tuning was performed.

## Tests

The tests cover:

- integral means against direct window sums;
- the guided filter against an independent reference;
- identity, endpoint and monotonicity properties;
- near-black and saturated patches;
- the full parameter grid;
- input immutability and invalid inputs.

Notebook 06 also checks 10 identity cases on real frames: the float error and output PNG pixels.
