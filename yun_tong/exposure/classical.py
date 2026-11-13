"""Proposal A/B on display-encoded BT.709 RGB, without geometric changes.

The self-guided filter follows He et al., ECCV 2010, equations 5, 6, 8.
This NumPy implementation uses float64 integral sums and truncated, normalized
windows at image boundaries. It does not require OpenCV or SciPy.
"""
from dataclasses import dataclass
import math

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


@dataclass(frozen=True)
class ExposureConfig:
    method: str = "global"
    gamma: float = 0.85
    highlight_strength: float = 1.0
    highlight_knee: float = 0.75
    guided_radius: int = 16
    guided_regularization: float = 0.001
    epsilon: float = 1e-6

    def __post_init__(self):
        if self.method not in {"global", "local"}:
            raise ValueError("method must be global or local")
        for name in ["gamma", "highlight_strength", "highlight_knee", "guided_regularization", "epsilon"]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
        if self.gamma <= 0 or not 0 <= self.highlight_strength <= 2 or not 0 < self.highlight_knee < 1:
            raise ValueError("Require gamma > 0, 0 <= highlight_strength <= 2, 0 < knee < 1")
        if not isinstance(self.guided_radius, int) or isinstance(self.guided_radius, bool) or self.guided_radius < 0:
            raise ValueError("guided_radius must be a nonnegative integer")
        if self.guided_regularization <= 0 or not 0 < self.epsilon < 1:
            raise ValueError("Require guided_regularization > 0 and 0 < epsilon < 1")


def _rgb(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.float32:
        raise ValueError("Input must be an RGB float32 NumPy array in [0,1]")
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
        raise ValueError("Input must have nonempty H x W x 3 shape")
    if not np.isfinite(image).all() or np.any(image < 0) or np.any(image > 1):
        raise ValueError("RGB values must be finite and within [0,1]")
    return image.astype(np.float64)


def luma(image):
    """Weighted display-encoded luma, not physical linear-light luminance."""
    return _rgb(image) @ LUMA


def box_mean(values, radius):
    """Mean of the actual image pixels within a clipped square window."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("box_mean needs a finite nonempty 2-D array")
    if not isinstance(radius, int) or isinstance(radius, bool) or radius < 0:
        raise ValueError("radius must be a nonnegative integer")
    h, w = x.shape
    y0, y1 = np.maximum(np.arange(h)-radius, 0), np.minimum(np.arange(h)+radius+1, h)
    x0, x1 = np.maximum(np.arange(w)-radius, 0), np.minimum(np.arange(w)+radius+1, w)
    integral = np.pad(x.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    total = (integral[y1[:, None], x1] - integral[y0[:, None], x1]
             - integral[y1[:, None], x0] + integral[y0[:, None], x0])
    return total / ((y1-y0)[:, None] * (x1-x0))


def guided_base(y, radius=16, regularization=0.001):
    """Self-guided grayscale filter (guidance = input = encoded luma)."""
    if isinstance(regularization, bool) or not math.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be positive and finite")
    y = np.asarray(y, dtype=np.float64)
    mean = box_mean(y, radius)
    variance = np.maximum(box_mean(y*y, radius)-mean*mean, 0)
    slope = variance / (variance+regularization)
    intercept = mean-slope*mean
    return np.clip(box_mean(slope, radius)*y + box_mean(intercept, radius), 0, 1)


def tone_curve(y, gamma=0.85, highlight_strength=1.0, highlight_knee=0.75):
    """S(Y**gamma); preserves 0/1, and does not recover clipped detail."""
    ExposureConfig(gamma=gamma, highlight_strength=highlight_strength, highlight_knee=highlight_knee)
    y = np.asarray(y, dtype=np.float64)
    if not np.isfinite(y).all() or np.any(y < 0) or np.any(y > 1):
        raise ValueError("Tone-curve inputs must be finite and in [0,1]")
    z = np.power(y, gamma)
    u = np.maximum((z-highlight_knee)/(1-highlight_knee), 0)
    return z-highlight_strength*(1-highlight_knee)*u*u*(1-u)


def enhance_with_diagnostics(image_rgb_float32, config):
    config = ExposureConfig(**config) if isinstance(config, dict) else config
    if not isinstance(config, ExposureConfig):
        raise ValueError("config must be ExposureConfig or its field dictionary")
    rgb = _rgb(image_rgb_float32)
    y = rgb @ LUMA
    base = y if config.method == "global" else guided_base(y, config.guided_radius, config.guided_regularization)
    adjusted = tone_curve(base, config.gamma, config.highlight_strength, config.highlight_knee)
    if config.method == "global":
        target = adjusted
    else:
        target = (y+config.epsilon)*(adjusted+config.epsilon)/(base+config.epsilon)-config.epsilon
    # Leave nearly black RGB unchanged rather than amplifying division noise.
    gain = np.ones_like(y)
    np.divide(target, y, out=gain, where=y > config.epsilon)
    raw = rgb*gain[..., None]
    result = np.clip(raw, 0, 1).astype(np.float32)
    stats = {
        "preclip_above_one_pixel_fraction": float(np.any(raw > 1, axis=2).mean()),
        "preclip_below_zero_pixel_fraction": float(np.any(raw < 0, axis=2).mean()),
        "near_black_guard_pixel_fraction": float((y <= config.epsilon).mean()),
    }
    return result, stats


def enhance(image_rgb_float32, config):
    """Shared A/B API: same-size RGB float32 in [0,1]; input never modified."""
    return enhance_with_diagnostics(image_rgb_float32, config)[0]
