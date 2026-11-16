from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image

from gary.reflection import blend, separate
from gary.reflection.pilot import CONFIG_PATH, prepare_experiment
from sam3_baseline.common import read_json, sha256, write_json

REPO = Path(__file__).resolve().parents[1]


class PilotFixture(unittest.TestCase):
    """Synthetic 32x48 fixture: tests the software path, not research data."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "configs").mkdir()
        shutil.copyfile(REPO / "configs/baseline.json", self.root / "configs/baseline.json")
        (self.root / "gary/configs").mkdir(parents=True)
        settings = read_json(REPO / CONFIG_PATH)
        settings["separation_timing"] = {"warmup_per_image": 0, "measured_repetitions": 1}
        write_json(self.root / CONFIG_PATH, settings)
        baseline = read_json(self.root / "configs/baseline.json")
        batch = self.root / settings["batch"]
        (batch / "images").mkdir(parents=True)
        rng = np.random.default_rng(3)
        pixels = np.clip(rng.uniform(0.05, 0.6, (48, 32, 3)), 0, 1)
        pixels[10:30, 8:24] += 0.2
        pixels = np.clip(pixels, 0, 1)
        path = batch / "images/frame__000000.png"
        Image.fromarray(np.rint(pixels * 255).astype(np.uint8)).save(path)
        write_json(batch / "task.json", {
            "split": "development", "input_group": "hdr_derived",
            "categories": [{"id": i, "name": p} for i, p in enumerate(baseline["prompts"], 1)],
            "images": [{"file_name": path.name, "sha256": sha256(path), "width": 32, "height": 48}]})
        write_json(batch / "review.json", {"schema_version": 1, "images": []})
        annotations = self.root / "data/annotations/road_pilot_001"
        annotations.mkdir(parents=True)
        write_json(annotations / "annotations.coco.json", {"images": [], "annotations": [], "categories": []})
        write_json(annotations / "annotation_notes.json", {"annotations": []})
        self.source = path


class PrepareExperimentTests(PilotFixture):
    def test_cpu_stage_builds_a_compatible_record(self):
        output, record = prepare_experiment(self.root, self.root / "run")
        self.assertEqual(record["status"], "images_ready")
        self.assertEqual([r["branch"] for r in record["images"]], ["original", "lb_half", "lb_full"])
        self.assertEqual(sha256(output / "inputs/original__frame__000000.png"), sha256(self.source))
        self.assertTrue(all(x["uint8_pixels_exact"] for x in record["sanity"]["identity"]))
        self.assertTrue(record["sanity"]["all_outputs_finite_bounded_same_grid"])
        self.assertIsNone(record["measured_accuracy"])
        self.assertFalse(record["ground_truth_modified"])
        # Fields that yun_tong.exposure.pilot.run_predictions reads from the record.
        for key in ["baseline_config", "task_sha256", "environment", "input_images", "experiment",
                    "images", "pairs", "inference_pairs_executed", "cached_pairs_reused"]:
            self.assertIn(key, record)
        for row in record["images"]:
            self.assertTrue((output / row["input_file"]).is_file())
            self.assertEqual(sha256(output / row["input_file"]), row["input_sha256"])
        self.assertTrue((output / "reflection_layers/frame__000000.npy").is_file())

    def test_branch_images_follow_the_blend_definition(self):
        output, record = prepare_experiment(self.root, self.root / "run")
        with Image.open(self.source) as im:
            original = np.asarray(im.convert("RGB")).astype(np.float32) / 255
        background, _, _ = separate(original, record["experiment"]["li_brown"])
        for branch, strength in [("lb_half", 0.5), ("lb_full", 1.0)]:
            with Image.open(output / f"inputs/{branch}__frame__000000.png") as im:
                got = np.asarray(im).astype(np.int16)
            expected = np.rint(blend(original, background, strength) * 255).astype(np.int16)
            self.assertLessEqual(int(np.abs(got - expected).max()), 1)

    def test_refuses_existing_output_and_wrong_split(self):
        (self.root / "taken").mkdir()
        with self.assertRaises(FileExistsError):
            prepare_experiment(self.root, self.root / "taken")
        task_path = self.root / "data/pilots/road_pilot_001/task.json"
        task = json.loads(task_path.read_text())
        task["split"] = "test"
        write_json(task_path, task)
        with self.assertRaises(ValueError):
            prepare_experiment(self.root, self.root / "other")


if __name__ == "__main__":
    unittest.main()
