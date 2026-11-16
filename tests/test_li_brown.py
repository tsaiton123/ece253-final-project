from __future__ import annotations

import unittest

import numpy as np

from gary.reflection import DEFAULT_CONFIG, blend, enhance, separate
try:
    from authors_reference import septrelsmo
except ImportError:  # run as `python -m unittest tests.test_li_brown`
    from tests.authors_reference import septrelsmo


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

    def test_released_mode_matches_transcription_of_authors_matlab(self):
        for seed in (0, 1):
            rng = np.random.default_rng(seed)
            image = np.clip(rng.uniform(0, 1, (40, 56, 3)) * 0.6
                            + gaussian_blur(rng.uniform(0, 1, (40, 56)), 3)[..., None] * 0.4, 0, 1)
            image32 = image.astype(np.float32)
            reference_input = image32.astype(np.float64)        # same input values as the module sees
            expected, _ = septrelsmo(reference_input, 50.0, np.zeros_like(reference_input), reference_input)
            got, reflection, _ = separate(image32, {"offset": "released"})
            np.testing.assert_allclose(got, expected, atol=2e-6)
            np.testing.assert_allclose(got + reflection, image32, atol=2e-6)

    def test_released_mode_other_parameters_match_the_transcription(self):
        rng = np.random.default_rng(5)
        image32 = rng.uniform(0, 1, (32, 40, 3)).astype(np.float32)
        x = image32.astype(np.float64)
        expected, _ = septrelsmo(x, 100.0, np.zeros_like(x), x, thr=0.1, iterations=4)
        got, _, _ = separate(image32, {"lam": 100.0, "thr": 0.1, "iterations": 4, "offset": "released"})
        np.testing.assert_allclose(got, expected, atol=2e-6)

    def test_released_offset_loop_can_fail_to_converge_but_eq9_does_not(self):
        rng = np.random.default_rng(0)
        noisy = np.clip(rng.uniform(0, 1, (40, 56, 3)) * 0.6
                        + gaussian_blur(rng.uniform(0, 1, (40, 56)), 3)[..., None] * 0.4, 0, 1).astype(np.float32)
        _, _, released = separate(noisy, {"offset": "released"})
        _, _, eq9 = separate(noisy)
        self.assertFalse(all(t["offset_converged"] for t in released["iteration_trace"]))
        self.assertTrue(all(t["offset_converged"] for t in eq9["iteration_trace"]))

    def test_both_offset_modes_respect_the_bounds(self):
        for mode in ("eq9", "released"):
            background, reflection, _ = separate(self.mixed, {"offset": mode})
            self.assertGreaterEqual(float(background.min()), -1e-6, mode)
            self.assertTrue(np.all(background <= self.mixed + 1e-6), mode)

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
        background, _, _ = separate(self.mixed)
        self.assertGreater(psnr(self.background, background) - psnr(self.background, self.mixed), 1.0)

    def test_trace_records_the_released_beta_schedule(self):
        _, _, info = separate(self.mixed)
        trace = info["iteration_trace"]
        self.assertEqual([round(t["beta"]) for t in trace], [20, 40, 80])
        self.assertEqual([round(t["gradient_threshold"], 4) for t in trace], [0.05, 0.025, 0.0125])

    def test_zero_strength_returns_input_without_solving(self):
        np.testing.assert_array_equal(enhance(self.mixed, {"strength": 0.0}), self.mixed)

    def test_reflect_padding_keeps_size(self):
        self.assertEqual(enhance(self.mixed, {"pad": 8}).shape, self.mixed.shape)

    def test_blend_is_linear_in_strength(self):
        background, _, _ = separate(self.mixed)
        half = blend(self.mixed, background, 0.5)
        np.testing.assert_allclose(half, 0.5 * self.mixed + 0.5 * background, atol=1e-6)

    def test_rejects_invalid_input(self):
        for bad in (lambda: enhance(self.mixed[..., 0]), lambda: enhance(self.mixed * 2.0),
                    lambda: enhance(self.mixed, {"strength": 1.5}),
                    lambda: separate(self.mixed, {"thr": 0.0}),
                    lambda: separate(self.mixed, {"iterations": 0}),
                    lambda: separate(self.mixed, {"lam": -1.0}),
                    lambda: separate(self.mixed, {"offset": "other"})):
            with self.assertRaises(ValueError):
                bad()

    def test_defaults_are_the_released_demo_values(self):
        self.assertEqual((DEFAULT_CONFIG["lam"], DEFAULT_CONFIG["thr"], DEFAULT_CONFIG["iterations"]), (50.0, 0.05, 3))
        self.assertEqual(DEFAULT_CONFIG["offset"], "eq9")


if __name__ == "__main__":
    unittest.main()
