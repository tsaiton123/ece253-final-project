"""ReflectionAI adapter contract checks; the real checkpoint is exercised by the demo script."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

from sam3_baseline.common import read_json
from gary.reflection.ai import (CONFIG, ReflectionAI, check_assets, generator_weights,
                                pad_to_multiple, source_model_class)

ROOT = Path(__file__).resolve().parents[1]


class RecordingModel:
    """Mimics RDNet's (cls_out, [img_out...]) return with 6 channels: clean + reflection."""
    def __call__(self, x):
        assert not torch.is_grad_enabled()
        self.seen = x.clone()
        clean = x + .05
        return [], [torch.zeros(1), torch.cat([clean, x * 0 + .2], dim=1)]


class ReflectionAIAdapterTests(unittest.TestCase):
    def adapter(self):
        adapter = ReflectionAI.__new__(ReflectionAI)
        adapter.device = "cpu"
        adapter.model = RecordingModel()
        return adapter

    def test_native_grid_scale_and_input_preserved(self):
        rgb = np.random.default_rng(253).random((37, 45, 3), dtype=np.float32)
        rgb[0, 0] = [1., 0., .5]
        before = rgb.copy()
        adapter = self.adapter()
        output, stats = adapter.enhance(rgb)
        self.assertEqual(tuple(adapter.model.seen.shape), (1, 3, 64, 64))
        np.testing.assert_array_equal(adapter.model.seen[0, :, :37, :45].permute(1, 2, 0).numpy(), rgb)
        np.testing.assert_array_equal(output, np.clip(rgb + .05, 0, 1))
        np.testing.assert_array_equal(rgb, before)
        self.assertEqual(output.dtype, np.float32)
        self.assertEqual(output.shape, rgb.shape)
        self.assertEqual(stats["padding_lrtb"], [0, 19, 0, 27])
        self.assertFalse(stats["resized"])
        self.assertAlmostEqual(stats["reflection_layer_mean"], .2, places=6)

    def test_rejects_invalid_inputs(self):
        adapter = self.adapter()
        for bad in (np.zeros((8, 8, 3), np.float64), np.zeros((8, 8), np.float32),
                    np.full((8, 8, 3), 1.5, np.float32), np.full((8, 8, 3), np.nan, np.float32)):
            with self.assertRaises(ValueError):
                adapter.enhance(bad)

    def test_pad_to_multiple_of_32(self):
        padded, padding = pad_to_multiple(torch.zeros(1, 3, 1080, 1920))
        self.assertEqual(tuple(padded.shape[-2:]), (1088, 1920))
        self.assertEqual(padding, (0, 0, 0, 8))
        with self.assertRaises(ValueError):
            pad_to_multiple(torch.zeros(1, 3, 5, 5))

    def test_generator_weights_strip_lightning_prefix(self):
        payload = {"state_dict": {"net_g.a": 1, "net_g.b.c": 2, "ema.x": 3}, "epoch": 4}
        self.assertEqual(generator_weights(payload), ({"a": 1, "b.c": 2}, "net_g"))
        self.assertEqual(generator_weights({"params": {"a": 1}}), ({"a": 1}, "plain"))

    def test_missing_checkpoints_rejected(self):
        config = read_json(ROOT / CONFIG)
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(ValueError):
                check_assets(empty, config)


@unittest.skipUnless((ROOT / read_json(ROOT / CONFIG)["source"]["directory"]).is_dir(),
                     "Pinned XReflection source not fetched; run scripts/setup_reflection_ai.py --skip-checkpoints")
class PinnedSourceTests(unittest.TestCase):
    def test_upstream_rdnet_imports_without_leaking_package(self):
        config = read_json(ROOT / CONFIG)
        source, _ = check_assets(ROOT, config, checkpoints=False)
        rdnet = source_model_class(source)
        self.assertEqual(rdnet.__name__, "RDNet")
        self.assertFalse([k for k in sys.modules if k == "xreflection" or k.startswith("xreflection.")])


if __name__ == "__main__":
    unittest.main()
