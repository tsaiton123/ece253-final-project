from __future__ import annotations

import unittest

import numpy as np
from gary.reflection import DEFAULT_CONFIG, enhance, separate


def rectangles(rng, count, size=128, low=0.05, high=0.55):
    image = np.full((size, size, 3), 0.25)
    for _ in range(count):
        y, x = rng.integers(0, size - 24, 2)
        a, b = rng.integers(12, 40, 2)
        image[y:y + a, x:x + b] = rng.uniform(low, high, 3)
    return image


def gaussian_blur(channel, sigma):
    """Circular Gaussian blur via FFT, so the tests need only numpy."""
    fy = np.fft.fftfreq(channel.shape[0])[:, None]
    fx = np.fft.fftfreq(channel.shape[1])[None, :]
    transfer = np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))
    return np.fft.ifft2(np.fft.fft2(channel) * transfer).real


def psnr(a, b):
    return 10 * np.log10(1.0 / np.mean((a - b) ** 2))


class LiBrownTests(unittest.TestCase):
    """Software tests on synthetic fixtures; they are not research results."""

    def setUp(self):
        rng = np.random.default_rng(1)
        self.background = rectangles(rng, 18)
        reflection = rectangles(rng, 8, low=0.0, high=1.0)
        blurred = 0.45 * np.stack([gaussian_blur(reflection[..., c], 5) for c in range(3)], -1)
        self.mixed = np.clip(self.background + blurred, 0, 1).astype(np.float32)

    def test_interface_shape_dtype_range(self):
        out = enhance(self.mixed)
        self.assertEqual(out.shape, self.mixed.shape)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(0.0 <= out.min() and out.max() <= 1.0)

    def test_background_respects_bounds_0_to_input(self):
        background, reflection, _ = separate(self.mixed)
        self.assertGreaterEqual(float(background.min()), -1e-6)
        self.assertTrue(np.all(background <= self.mixed + 1e-6))
        np.testing.assert_allclose(background + reflection, self.mixed, atol=1e-5)

    def test_improves_idealised_sharp_background_case(self):
        background, _, _ = separate(self.mixed, {"lam": 100.0})
        self.assertGreater(psnr(self.background, background) - psnr(self.background, self.mixed), 1.0)

    def test_zero_strength_returns_input(self):
        np.testing.assert_allclose(enhance(self.mixed, {"strength": 0.0}), self.mixed, atol=1e-6)

    def test_reflect_padding_keeps_size(self):
        self.assertEqual(enhance(self.mixed, {"pad": 8}).shape, self.mixed.shape)

    def test_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            enhance(self.mixed[..., 0])
        with self.assertRaises(ValueError):
            enhance(self.mixed * 2.0)
        with self.assertRaises(ValueError):
            enhance(self.mixed, {"strength": 1.5})
        with self.assertRaises(ValueError):
            separate(self.mixed, {"beta0": 1e5})

    def test_defaults_are_documented_values(self):
        self.assertEqual(DEFAULT_CONFIG["lam"], 100.0)
        self.assertEqual(DEFAULT_CONFIG["iterations"], 5)


if __name__ == "__main__":
    unittest.main()
