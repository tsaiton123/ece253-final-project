"""Li & Brown (CVPR 2014) relative-smoothness layer separation, reflection case.

Implements Eq. 11 / Algorithm 1 of "Single Image Layer Separation using
Relative Smoothness" for I = L_B + L_R * h with bounds 0 <= L_B <= I:

    min_LB  sum_i [ sum_{j=1,2} rho(F^j_i LB) + lam * (F^3_i LB - F^3_i I)^2 ]

with rho(x) = min(x^2 / k, 1), k = 1e-4, F^1/F^2 first-order derivative filters
and F^3 the Laplacian. The solver is the half-quadratic scheme of Eq. 6-9:
threshold update of g (Eq. 7), one FFT solve for L_B (Eq. 8, circular boundary)
and a global-offset normalization into [lb, ub] (Eq. 9), repeated with beta
multiplied by eta each iteration.

Choices made by this port, not stated in the paper (verify against the authors'
MATLAB demo before reporting results):
  * each RGB channel is separated independently;
  * the Eq. 9 offset is found with a damped Newton iteration instead of plain
    gradient descent;
  * optional reflect padding (``pad``) to reduce circular-boundary artefacts;
    the default 0 follows the paper.
"""
from __future__ import annotations

import numpy as np

RHO_K = 1e-4  # constant k in rho(x) = min(x^2 / k, 1)

DEFAULT_CONFIG = {
    "lam": 100.0,        # smoothness weight; paper Fig. 2 prefers 100 on a synthetic case
    "beta0": 10.0,       # paper: start at 10 or 20
    "eta": 2.0,          # beta growth per iteration
    "iterations": 5,     # paper: converges within 5 iterations
    "tau": 1e-16,        # stabiliser in the FFT denominator
    "strength": 1.0,     # 1 = full removal, 0 = unchanged input (proposal Eq. 3 adaptation)
    "pad": 0,            # reflect-pad pixels around the frame; 0 = paper behaviour
}


def _filters(shape):
    """FFTs of f1=[-1 1], f2=[-1 1]^T and the 4-neighbour Laplacian f3 on `shape`."""
    h, w = shape
    f1 = np.zeros(shape); f1[0, 0], f1[0, 1] = -1.0, 1.0
    f2 = np.zeros(shape); f2[0, 0], f2[1, 0] = -1.0, 1.0
    f3 = np.zeros(shape)
    f3[0, 0] = -4.0
    f3[0, 1] = f3[0, -1] = f3[1, 0] = f3[-1, 0] = 1.0
    return np.fft.fft2(f1), np.fft.fft2(f2), np.fft.fft2(f3)


def _normalize(x, lb, ub, max_iter=50):
    """Shift x by a global constant t that minimises Eq. 9, then clip."""
    t = 0.0
    for _ in range(max_iter):
        y = x + t
        low, high = y < lb, y > ub
        count = int(low.sum() + high.sum())
        if count == 0:
            break
        grad = float((y - lb)[low].sum() + (y - ub)[high].sum())
        step = grad / count
        t -= step
        if abs(step) < 1e-7:
            break
    return np.clip(x + t, lb, ub)


def _energy(L, I, lam, F1, F2, F3):
    FL = np.fft.fft2(L)
    rho = 0.0
    for F in (F1, F2):
        d = np.fft.ifft2(F * FL).real
        rho += np.minimum(d * d / RHO_K, 1.0).sum()
    lap = np.fft.ifft2(F3 * (FL - np.fft.fft2(I))).real
    return float(rho + lam * (lap * lap).sum())


def separate_channel(I, lam, beta0, eta, iterations, tau, lb=0.0, ub=None):
    """Return (L_B, energies) for one 2-D float64 channel."""
    ub = I if ub is None else ub
    F1, F2, F3 = _filters(I.shape)
    FI = np.fft.fft2(I)
    lap2 = (np.conj(F3) * F3).real
    grad2 = (np.conj(F1) * F1).real + (np.conj(F2) * F2).real
    num_fixed = lam * np.conj(F3) * F3 * FI
    L, beta, energies = I.copy(), float(beta0), []
    if beta >= 1.0 / RHO_K:
        raise ValueError("Eq. 7 requires beta < 1/k")
    for _ in range(int(iterations)):
        FL = np.fft.fft2(L)
        num = num_fixed.copy()
        for F in (F1, F2):
            g = np.fft.ifft2(F * FL).real
            g = np.where(g * g > 1.0 / beta, g, 0.0)          # Eq. 7
            num += beta * np.conj(F) * np.fft.fft2(g)
        den = beta * grad2 + lam * lap2 + tau
        L = np.fft.ifft2(num / den).real                      # Eq. 8
        L = _normalize(L, lb, ub)                             # Eq. 9
        energies.append(_energy(L, I, lam, F1, F2, F3))
        beta *= eta
    return L, energies


def _check_image(image):
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected an H x W x 3 RGB array")
    if not np.isfinite(image).all() or image.min() < 0.0 or image.max() > 1.0:
        raise ValueError("expected finite RGB values in [0, 1]")


def separate(image, config=None):
    """Split an RGB frame into (background L_B, reflection L_R, info)."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    image = np.asarray(image)
    _check_image(image)
    pad = int(cfg["pad"])
    x = image.astype(np.float64)
    if pad:
        x = np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    channels, energies = [], []
    for c in range(3):
        lb_c, e = separate_channel(x[..., c], cfg["lam"], cfg["beta0"], cfg["eta"],
                                   cfg["iterations"], cfg["tau"])
        channels.append(lb_c); energies.append(e)
    lb = np.stack(channels, axis=-1)
    if pad:
        lb = lb[pad:-pad, pad:-pad]
    lb = lb.astype(np.float32)
    return lb, (image.astype(np.float32) - lb), {"energy_per_channel": energies, "config": cfg}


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
    s = float(cfg["strength"])
    if not 0.0 <= s <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    image = np.asarray(image_rgb_float32)
    if s == 0.0:
        _check_image(image)
        return image.astype(np.float32, copy=True)
    background, _, _ = separate(image, cfg)
    return blend(image, background, s)
