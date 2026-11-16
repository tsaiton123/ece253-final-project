"""Li & Brown (CVPR 2014) relative-smoothness reflection separation.

Follows the authors' released MATLAB demo (``septRelSmo.m``), not only the paper
text. The two differ in details that matter a lot for the result:

  * Eq. 7 of the paper thresholds the squared gradient against 1/beta; the
    released code thresholds the *absolute gradient summed over the colour
    channels* against 1/beta, so all three channels keep or drop an edge
    together. With the paper's rule on [0, 1] images almost every gradient is
    zeroed and the output is over-smoothed.
  * the demo uses lambda = 50, three iterations, and beta_i = 2^(i-1) / thr with
    thr = 0.05 (beta = 20, 40, 80).
  * the global-offset step (paper Eq. 9) in the released code is a fixed-point loop
    that sums pixel *values* outside [lb, ub] instead of the excess over the
    bound. With the bound ub = I used here it can fail to converge: on three of
    the five development frames some channel-iterations hit the 500-iteration
    cap. ``offset="released"`` reproduces that loop and reports whether it
    converged; the default ``offset="eq9"`` solves the objective the paper
    states (squared hinge on the bounds) with a Newton iteration instead.
  * the bounds are 0 <= L_B <= I, input in [0, 1] (``im2double``).

The model is I = L_B + L_R * h with L_R >= 0, so the estimated background is never
brighter than the input; the authors display ``LB*2`` in their demo for that
reason. This module does not rescale brightness.

This is a NumPy re-implementation written for this project from the paper and the
released demo; if you reuse it, cite Li and Brown (CVPR 2014) as their readme asks.
It is validated against a line-by-line transcription of ``septRelSmo.m`` in
``tests/test_li_brown.py``, not against MATLAB itself (no MATLAB/Octave was
available).
"""
from __future__ import annotations

import numpy as np

DEFAULT_CONFIG = {
    "lam": 50.0,         # demo.m: smoothness weight on the smoother layer
    "thr": 0.05,         # beta_i = 2**(i-1) / thr
    "iterations": 3,     # septRelSmo.m runs three half-quadratic iterations
    "eps": 1e-16,        # denominator stabiliser
    "strength": 1.0,     # 1 = full removal, 0 = unchanged input (proposal Eq. 3 adaptation)
    "pad": 0,            # reflect-pad pixels around the frame; 0 = circular boundary as released
    "offset": "eq9",     # "eq9" (paper's stated objective) or "released" (authors' loop, may not converge)
}


def _check_image(image):
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected an H x W x 3 RGB array")
    if not np.isfinite(image).all() or image.min() < 0.0 or image.max() > 1.0:
        raise ValueError("expected finite RGB values in [0, 1]")


def _check_config(cfg):
    if not float(cfg["lam"]) > 0 or not float(cfg["thr"]) > 0:
        raise ValueError("lam and thr must be positive")
    if int(cfg["iterations"]) < 1:
        raise ValueError("iterations must be at least 1")
    if int(cfg["pad"]) < 0:
        raise ValueError("pad must be non-negative")
    if not 0.0 <= float(cfg["strength"]) <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    if cfg["offset"] not in {"eq9", "released"}:
        raise ValueError('offset must be "eq9" or "released"')


def _shift_released(channel, lower, upper):
    """Authors' offset loop. Returns (shifted, iterations, converged)."""
    t = channel
    for count in range(1, 501):
        dt = (t[t < lower].sum() + t[t > upper].sum()) * 2.0 / t.size
        t = t - dt
        if abs(dt) < 1.0 / t.size:
            return t, count, True
    return t, 500, False


def _shift_eq9(channel, lower, upper):
    """Minimise sum m_i (L_i+t-lb_i)^2 + sum n_i (L_i+t-ub_i)^2 over a global t (paper Eq. 9)."""
    t = 0.0
    for count in range(1, 201):
        y = channel + t
        low, high = y < lower, y > upper
        violating = int(low.sum() + high.sum())
        if violating == 0:
            return y, count, True
        step = ((y - lower)[low].sum() + (y - upper)[high].sum()) / violating
        t -= step
        if abs(step) < 1e-9:
            return channel + t, count, True
    return channel + t, 200, False


def _solve(I, cfg):
    """Half-quadratic separation of one H x W x 3 float64 array in [0, 1]."""
    height, width, channels = I.shape
    fx = np.zeros((height, width)); fx[0, 0], fx[0, 1] = 1.0, -1.0
    fy = np.zeros((height, width)); fy[0, 0], fy[1, 0] = 1.0, -1.0
    lap = np.zeros((height, width)); lap[0, 0] = 4.0
    lap[0, 1] = lap[0, -1] = lap[1, 0] = lap[-1, 0] = -1.0
    otf_lap2 = (np.abs(np.fft.fft2(lap)) ** 2)[..., None]
    otf_grad2 = (np.abs(np.fft.fft2(fx)) ** 2 + np.abs(np.fft.fft2(fy)) ** 2)[..., None]
    lam, eps = float(cfg["lam"]), float(cfg["eps"])
    normin1 = otf_lap2 * np.fft.fft2(I, axes=(0, 1))
    lower, upper = np.zeros_like(I), I
    shift = _shift_eq9 if cfg["offset"] == "eq9" else _shift_released
    L = I.copy()
    trace = []
    for i in range(1, int(cfg["iterations"]) + 1):
        beta = 2.0 ** (i - 1) / float(cfg["thr"])
        gx = np.roll(L, -1, axis=1) - L                      # forward differences, circular
        gy = np.roll(L, -1, axis=0) - L
        keep_x = np.abs(gx).sum(axis=2, keepdims=True) >= 1.0 / beta
        keep_y = np.abs(gy).sum(axis=2, keepdims=True) >= 1.0 / beta
        gx, gy = gx * keep_x, gy * keep_y                    # joint colour threshold
        divergence = (np.roll(gx, 1, axis=1) - gx) + (np.roll(gy, 1, axis=0) - gy)
        numerator = lam * normin1 + beta * np.fft.fft2(divergence, axes=(0, 1))
        L = np.fft.ifft2(numerator / (lam * otf_lap2 + beta * otf_grad2 + eps), axes=(0, 1)).real
        loops, converged = [], True
        for c in range(channels):
            L[..., c], used, ok = shift(L[..., c], lower[..., c], upper[..., c])
            loops.append(used)
            converged = converged and ok
        L = np.clip(L, lower, upper)
        trace.append({"iteration": i, "beta": beta, "gradient_threshold": 1.0 / beta,
                      "kept_gradient_fraction": float((keep_x.mean() + keep_y.mean()) / 2),
                      "mean_background": float(L.mean()),
                      "offset_loop_iterations": loops, "offset_converged": converged})
    return L, trace


def separate(image, config=None):
    """Split an RGB frame in [0, 1] into (background L_B, reflection L_R, info)."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    _check_config(cfg)
    image = np.asarray(image)
    _check_image(image)
    pad = int(cfg["pad"])
    x = image.astype(np.float64)
    if pad:
        x = np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    background, trace = _solve(x, cfg)
    if pad:
        background = background[pad:-pad, pad:-pad]
    background = background.astype(np.float32)
    return background, image.astype(np.float32) - background, {"iteration_trace": trace, "config": cfg}


def blend(image, background, strength):
    """Residual-strength adaptation: out = (1-s)*I + s*L_B, clipped to [0, 1]."""
    s = float(strength)
    if not 0.0 <= s <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    out = (1.0 - s) * np.asarray(image, dtype=np.float32) + s * np.asarray(background, dtype=np.float32)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def enhance(image_rgb_float32, config=None):
    """Repository interface: same-size float32 RGB in [0, 1].

    ``strength`` blends the estimate with the input (see ``blend``). Strength 0
    returns the input without running the solver.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    _check_config(cfg)
    image = np.asarray(image_rgb_float32)
    if float(cfg["strength"]) == 0.0:
        _check_image(image)
        return image.astype(np.float32, copy=True)
    background, _, _ = separate(image, cfg)
    return blend(image, background, cfg["strength"])
