"""Adapter contract checks; the notebook separately validates the real checkpoint."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from sam3_baseline.common import sha256
from yun_tong.exposure.slot import ExposureSlot, check_assets
from yun_tong.slot_demo import checked_png


class RecordingModel:
    def __call__(self, x, auxiliary, inference):
        assert inference is True
        assert not torch.is_grad_enabled()
        assert x is auxiliary
        self.seen = x.clone()
        return x + .05, None, torch.tensor(0.)


class ExposureSlotAdapterTests(unittest.TestCase):
    def adapter(self):
        # Isolate the image adapter; this is not a substitute for a checkpoint.
        adapter = ExposureSlot.__new__(ExposureSlot)
        adapter.device = "cpu"
        adapter.model = RecordingModel()
        return adapter

    def test_odd_dimensions_preserve_rgb_scale_grid_and_input(self):
        rgb = np.random.default_rng(253).random((7, 9, 3), dtype=np.float32)
        rgb[0, 0] = [1., 0., .5]
        before = rgb.copy()
        adapter = self.adapter()
        output, stats = adapter.enhance(rgb)
        self.assertEqual(tuple(adapter.model.seen.shape), (1, 3, 8, 12))
        np.testing.assert_array_equal(adapter.model.seen[0, :, :7, :9].permute(1, 2, 0).numpy(), rgb)
        np.testing.assert_array_equal(adapter.model.seen[0, :, 7, 9].numpy(), rgb[5, 7])
        np.testing.assert_array_equal(output, np.clip(rgb + .05, 0, 1))
        np.testing.assert_array_equal(rgb, before)
        self.assertEqual(stats["padding_lrtb"], [0, 3, 0, 1])
        self.assertFalse(stats["resized"])
        self.assertFalse(stats["tiled"])

    def test_invalid_inputs_fail_before_model_call(self):
        invalid = [np.zeros((4, 4, 3), dtype=np.uint8), np.zeros((4, 4), dtype=np.float32),
                   np.zeros((3, 7, 3), dtype=np.float32), np.full((4, 4, 3), np.nan, dtype=np.float32),
                   np.full((4, 4, 3), 1.1, dtype=np.float32)]
        for rgb in invalid:
            adapter = self.adapter()
            with self.assertRaises(ValueError):
                adapter.enhance(rgb)
            self.assertFalse(hasattr(adapter.model, "seen"))

    def test_missing_or_changed_weights_never_allow_random_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            (source / "model.py").write_text("# test source\n")
            weight = root / "checkpoint.pth"
            weight.write_bytes(b"test checkpoint bytes")
            config = {"source": {"directory": "source", "files": {
                "model.py": {"sha256": sha256(source / "model.py")}}},
                "checkpoint": {"relative_path": "checkpoint.pth", "sha256": sha256(weight)}}
            self.assertEqual(check_assets(root, config), (source, weight))
            weight.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "random weights are never used"):
                check_assets(root, config)
            weight.unlink()
            with self.assertRaises(ValueError):
                check_assets(root, config)

    def test_png_encoding_retains_geometry_and_project_rounding(self):
        rgb = np.array([[[0., .5, 1.], [.1, .2, .3]]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            encoded = checked_png(rgb, Path(tmp) / "output.png", rgb.shape)
            np.testing.assert_array_equal(encoded, np.array([[[0, 128, 255], [26, 51, 76]]], dtype=np.uint8))
            with self.assertRaises(ValueError):
                checked_png(rgb, Path(tmp) / "wrong.png", (2, 1, 3))


if __name__ == "__main__":
    unittest.main()
