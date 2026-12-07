# Li–Brown relative-smoothness reflection removal

`li_brown.py` is a NumPy reimplementation of Li and Brown, "Single Image Layer Separation using Relative Smoothness" (CVPR 2014). It follows the authors' **released MATLAB demo** (`septRelSmo.m`, `demo.m`), not only the paper text.

The two differ in a few key places:

| Item | Paper | Authors' code (used here) |
|---|---|---|
| Threshold (Eq. 7) | keep gradient if $g^2 > 1/\beta$ | keep if $\sum_c \lvert g\rvert \ge 1/\beta$ over the three channels |
| Parameters | $\beta_0 = 10$ or 20, doubled each round | `thr = 0.05`; $\beta = 20, 40, 80$; `lam = 50`; 3 iterations |
| Offset (Eq. 9) | squared hinge | loop adding pixel values; may not converge when the upper bound is $I$ |

**Offset step:**

- The default is the paper's Eq. 9, solved with Newton's method (`offset="eq9"`).
- The authors' loop is available as `offset="released"`. It did not converge within 500 iterations on some channels of three of the five development frames, so it is not the default.
- On the authors' example image, the two variants differ by about 0.03 on average (0–1 scale).

```python
from gary.reflection import enhance, separate
out = enhance(image_rgb_float32, {"strength": 1.0})        # float32 in [0, 1]
background, reflection, info = separate(image_rgb_float32)  # info["iteration_trace"]: per-round threshold, kept fraction, convergence flag
```

## Notes

- **Brightness:** the model is $I = L_B + L_R * h$ with $L_R \ge 0$, so the estimated background is **never brighter than the input**. The authors' demo multiplies it by 2 for display. This implementation does not rescale brightness by default; the parameter sweep adds an optional luma-matching gain.
- **Strength:** `out = (1 − s)·I + s·L_B` (proposal Eq. 3). With `s = 0` the input is returned unchanged and the solver is skipped.
- **What the method removes:** only smooth, defocused components.
  - Sharp reflections are not removed.
  - Genuinely smooth bright regions, such as headlight-lit road surface and glow around signals, can be removed as if they were reflections.

## Verification

- **Against the authors' code:** the output was compared pixel by pixel with a **line-by-line NumPy transcription** of the authors' `septRelSmo.m` (`tests/authors_reference.py`). The maximum difference is below 2e-6. MATLAB/Octave itself was not run.
- **Other unit tests:** they use synthetic fixtures to check the code; they are not research results.
- **Citation:** the authors ask that their CVPR 2014 paper be cited when using or adapting their code.
- **Runtime:** CPU only (NumPy FFT), about 1.5–1.8 s per 720×1280 frame.
