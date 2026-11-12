"""Offline regression tests. Synthetic masks here are not SAM 3 predictions."""
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from sam3_baseline.cli import parser
from sam3_baseline.common import BaselineError, command, read_json, write_json
from sam3_baseline.media import color_filter, inspect_video, load_frames, prepare
from sam3_baseline.model import check_model_files, normalized_arrays, postprocess_chunks, validate_config
from sam3_baseline.pipeline import render, run
from sam3_baseline.results import load_predictions, overlay, save_predictions

ROOT = Path(__file__).resolve().parents[1]


class ColorPolicyTests(unittest.TestCase):
    def setUp(self):
        self.hlg = {"color_primaries": "bt2020", "color_transfer": "arib-std-b67",
                    "color_space": "bt2020nc", "color_range": "tv", "dolby_vision": None}

    def test_hdr_requires_explicit_conversion(self):
        with self.assertRaisesRegex(BaselineError, "explicit"):
            color_filter(self.hlg, "strict", 1000)
        filters, group, settings = color_filter(self.hlg, "hdr-to-sdr", 1000)
        self.assertEqual(group, "hdr_derived")
        self.assertIn("peak=10", filters)
        self.assertEqual(settings["source_peak_nits_assumption"], 1000)

    def test_hdr_cannot_be_relabelled_sdr(self):
        with self.assertRaisesRegex(BaselineError, "override"):
            color_filter(self.hlg, "assume-bt709-limited", 1000)

    def test_unsupported_dolby_vision_rejected(self):
        self.hlg["dolby_vision"] = {"dv_profile": 5, "dv_bl_signal_compatibility_id": 0}
        with self.assertRaisesRegex(BaselineError, "Dolby"):
            color_filter(self.hlg, "hdr-to-sdr", 1000)

    def test_compatible_dolby_vision_recorded(self):
        self.hlg["dolby_vision"] = {"dv_profile": 8, "dv_bl_signal_compatibility_id": 4, "el_present_flag": 0}
        _, _, settings = color_filter(self.hlg, "hdr-to-sdr", 1000)
        self.assertIn("base-layer", settings["dolby_vision_handling"])

    def test_unknown_color_does_not_silently_guess(self):
        with self.assertRaisesRegex(BaselineError, "unknown"):
            color_filter({}, "strict", 1000)
        _, group, _ = color_filter({}, "assume-bt709-limited", 1000)
        self.assertEqual(group, "native_sdr")


class PredictionTests(unittest.TestCase):
    def test_empty_and_overlapping_masks_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "masks.npz"
            self.assertEqual(save_predictions(path, [], 12, 18), [])
            with np.load(path) as data:
                self.assertEqual(data["masks"].shape, (0, 12, 18))
                self.assertEqual(data["boxes_xyxy"].shape, (0, 4))
            masks = [np.zeros((12, 18), dtype=bool) for _ in range(2)]
            masks[0][2:7, 3:10] = True
            masks[1][4:9, 6:13] = True
            predictions = [{"mask": mask, "score": 0.2 + 0.6 * i, "category_id": 1 if i == 0 else 4,
                            "prompt": "car" if i == 0 else "sign", "box_xyxy": [0, 0, 15, 10]} for i, mask in enumerate(masks)]
            rows = save_predictions(path, predictions, 12, 18)
            loaded = load_predictions(path, ["car", "building", "traffic light", "sign"])
            self.assertEqual((loaded[1]["category_id"], loaded[1]["prompt"]), (4, "sign"))
            self.assertEqual(len(rows), 2)
            for original, restored in zip(predictions, loaded):
                np.testing.assert_array_equal(original["mask"], restored["mask"])
            self.assertTrue(np.any(loaded[0]["mask"] & loaded[1]["mask"]))
            source = Image.new("RGB", (18, 12), "red")
            before = np.array(source)
            preview = overlay(source, loaded, 0.5, "TEST ONLY")
            np.testing.assert_array_equal(before, np.array(source))
            self.assertEqual(preview.size, source.size)
            self.assertEqual(len(load_predictions(path, ["car", "building", "traffic light", "sign"])), 2)

    def test_config_preserves_low_score_candidates(self):
        config = read_json(ROOT / "configs/baseline.json")
        validate_config(config)
        config["candidate_threshold"] = 0.8
        with self.assertRaisesRegex(BaselineError, "Display"):
            validate_config(config)

    def test_missing_checkpoint_has_no_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(BaselineError, "no substitute"):
                check_model_files(Path(tmp))

    def test_previous_three_class_baselines_require_explicit_migration(self):
        config = read_json(ROOT / "configs/baseline.json")
        for middle in ["person", "building"]:
            with self.subTest(middle=middle):
                config["prompts"] = ["car", middle, "traffic light"]
                with self.assertRaisesRegex(BaselineError, "prompts"):
                    validate_config(config)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"), "inference packages not installed")
    def test_real_hf_postprocessor_coordinate_grid_and_empty_predictions(self):
        import torch
        from transformers import Sam3ImageProcessor
        processor = Sam3ImageProcessor()
        output = SimpleNamespace(pred_logits=torch.tensor([[10.0, -10.0]]),
                                 presence_logits=torch.tensor([[10.0]]),
                                 pred_boxes=torch.tensor([[[.25, .25, .75, .75], [0, 0, 1, 1]]]),
                                 pred_masks=torch.ones((1, 2, 4, 4)))
        result = processor.post_process_instance_segmentation(output, threshold=0.01, mask_threshold=0.5, target_sizes=[(12, 20)])[0]
        masks, boxes, scores = normalized_arrays(result, 12, 20)
        self.assertEqual(masks.shape, (1, 12, 20))
        np.testing.assert_allclose(boxes[0], [5, 3, 15, 9])
        self.assertGreater(scores[0], 0.99)
        empty = processor.post_process_instance_segmentation(output, threshold=1.0, target_sizes=[(12, 20)])[0]
        masks, boxes, scores = normalized_arrays(empty, 12, 20)
        self.assertEqual(masks.shape, (0, 12, 20))
        self.assertEqual(boxes.shape, (0, 4))

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"), "inference packages not installed")
    def test_chunked_postprocessing_matches_full_results(self):
        import torch
        from transformers import Sam3ImageProcessor
        torch.manual_seed(253)
        processor = Sam3ImageProcessor()
        outputs = SimpleNamespace(
            pred_logits=torch.linspace(-8, 8, 37).reshape(1, 37),
            presence_logits=torch.tensor([[1.5]]),
            pred_boxes=torch.rand(1, 37, 4), pred_masks=torch.randn(1, 37, 4, 5),
        )
        config = read_json(ROOT / "configs/baseline.json")
        expected = normalized_arrays(processor.post_process_instance_segmentation(
            outputs, threshold=config["candidate_threshold"], mask_threshold=config["mask_threshold"], target_sizes=[(17, 29)],
        )[0], 17, 29)
        chunks = list(postprocess_chunks(processor, outputs, 17, 29, config))
        for index in range(3):
            np.testing.assert_array_equal(np.concatenate([chunk[index] for chunk in chunks]), expected[index])


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg not installed")
class VideoPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.video = self.root / "source.mp4"
        command(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "lavfi",
                 "-i", "color=c=red:s=96x64:r=2:d=2",
                 "-vf", "scale=in_color_matrix=bt601:out_color_matrix=bt709,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv", str(self.video)])
        self.prepared = self.root / "prepared"
        args = parser().parse_args(["prepare", "--input", str(self.video), "--output", str(self.prepared), "--duration", "2"])
        prepare(args)

    def test_prepare_preserves_color_sampling_and_detects_mutation(self):
        manifest = load_frames(self.prepared)
        self.assertEqual(manifest["frame_count"], 2)
        self.assertEqual([r["source_sample_time_seconds"] for r in manifest["frames"]], [0, 1])
        frame = self.prepared / manifest["frames"][0]["file"]
        with Image.open(frame) as im:
            pixel = np.array(im)[32, 48]
        self.assertGreater(pixel[0], 240)
        self.assertLess(max(pixel[1:]), 10)
        preview = inspect_video(self.prepared / "original_preview.mp4")
        self.assertEqual(preview["nb_frames"], "2")
        self.assertAlmostEqual(preview["duration"], 2)
        self.assertEqual(preview["color_transfer"], "bt709")
        self.assertFalse(preview["has_audio"])
        frame.write_bytes(b"changed")
        with self.assertRaisesRegex(BaselineError, "changed"):
            load_frames(self.prepared)

    def args(self, name):
        return parser().parse_args(["run", "--prepared", str(self.prepared), "--output", str(self.root / name), "--config", str(ROOT / "configs/baseline.json"), "--model-dir", str(self.root / "missing-model")])

    def test_checkpoint_failure_recorded_and_existing_output_not_overwritten(self):
        args = self.args("failed")
        with self.assertRaisesRegex(BaselineError, "verified SAM 3"):
            run(args)
        summary = read_json(args.output / "summary.json")
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["completed_frames"], 0)
        self.assertFalse((args.output / "segmentation.mp4").exists())
        with self.assertRaisesRegex(BaselineError, "already exists"):
            run(args)

    def test_pipeline_serialization_render_and_partial_failure_with_test_stub(self):
        class TestOnlySegmenter:
            device = "cpu"
            details = {"backend": "TEST STUB: not SAM 3"}
            calls = 0
            def __init__(self, *args): pass
            def synchronize(self): pass
            def predict(self, image):
                self.calls += 1
                if self.calls == 2: return []  # First saved frame is an actual empty result.
                mask = np.zeros((image.height, image.width), dtype=bool)
                mask[30:40, 20:40] = True
                return [{"mask": mask, "category_id": 1, "prompt": "car", "score": .2, "box_xyxy": [20, 30, 40, 40]}]
        args = self.args("test_stub_only")
        with patch("sam3_baseline.pipeline.Sam3Segmenter", TestOnlySegmenter):
            run(args)
        summary = read_json(args.output / "summary.json")
        self.assertEqual(summary["completed_frames"], 2)
        self.assertIsNone(summary["accuracy"])
        self.assertEqual(summary["displayed_instances_across_frames"]["car"], 0)
        records = [json.loads(line) for line in (args.output / "predictions.jsonl").read_text().splitlines()]
        self.assertEqual(len(records[0]["instances"]), 0)
        self.assertEqual(len(records[1]["instances"]), 1)  # Low-score candidate is retained.
        render_args = parser().parse_args(["render", "--run-dir", str(args.output), "--output", str(self.root / "render"), "--threshold", "0.1"])
        render(render_args)
        self.assertEqual(read_json(render_args.output / "render.json")["frames"], 2)
        class FailingSegmenter(TestOnlySegmenter):
            def predict(self, image):
                self.calls += 1
                if self.calls >= 3: raise RuntimeError("test-only simulated inference failure")
                return []
        failure = self.args("partial")
        with patch("sam3_baseline.pipeline.Sam3Segmenter", FailingSegmenter):
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                run(failure)
        self.assertEqual(read_json(failure.output / "status.json")["completed_frames"], 1)
        self.assertEqual(read_json(failure.output / "summary.json")["status"], "failed")
        self.assertFalse((failure.output / "segmentation.mp4").exists())
        class InterruptedSegmenter(TestOnlySegmenter):
            def predict(self, image):
                self.calls += 1
                if self.calls >= 3: raise KeyboardInterrupt()
                return []
        interrupted = self.args("interrupted")
        with patch("sam3_baseline.pipeline.Sam3Segmenter", InterruptedSegmenter):
            with self.assertRaises(KeyboardInterrupt):
                run(interrupted)
        self.assertEqual(read_json(interrupted.output / "status.json")["status"], "interrupted")
        self.assertEqual(read_json(interrupted.output / "summary.json")["completed_frames"], 1)


if __name__ == "__main__":
    unittest.main()
