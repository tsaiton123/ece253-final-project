"""Data/figure safeguards; synthetic fixtures are never inference outputs."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from sam3_baseline.common import sha256, write_json
from sam3_baseline.results import COLORS
from yun_tong.slot_sam_demo import SAM_EXPORT, ground_truth, load_saved_sam, overlay, verify_run


class SlotSamDemoTests(unittest.TestCase):
    def test_gt_uses_exact_frame_and_filters_tree_without_modifying_annotations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "gt.json"
            coco = {"images": [{"id": 23, "file_name": "chosen.png", "width": 10, "height": 8}],
                    "categories": [{"id": i, "name": name} for i, name in enumerate(
                        ["car", "building", "traffic light", "sign", "tree"], 1)],
                    "annotations": [{"image_id": image_id, "category_id": category, "segmentation": [[1, 1, 4, 1, 4, 4]]}
                                    for image_id, category in [(23, 2), (23, 5), (24, 1)]]}
            write_json(path, coco)
            digest = sha256(path)
            settings = {"ground_truth": {"self_collected": {"kind": "human_instance_polygons", "file": "gt.json",
                "sha256": digest, "image_name": "chosen.png", "image_id": 23,
                "displayed_classes": ["car", "building", "traffic light", "sign"]}}}
            frame = {"id": "self_collected", "width": 10, "height": 8}
            masks = ground_truth(root, frame, settings)
            self.assertEqual([p["category_id"] for p in masks], [2])
            self.assertEqual(masks[0]["mask"].shape, (8, 10))
            self.assertTrue(masks[0]["mask"][2, 2])
            self.assertEqual(sha256(path), digest)
            settings["ground_truth"]["self_collected"]["image_id"] = 24
            with self.assertRaisesRegex(ValueError, "identity"):
                ground_truth(root, frame, settings)

    def test_acdc_mapping_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(np.full((8, 10), 13, dtype=np.uint8)).save(root / "train.png")
            Image.fromarray(np.full((8, 10), 11, dtype=np.uint8)).save(root / "labels.png")
            settings = {"ground_truth": {"acdc": {"kind": "semantic_labels", "file": "train.png",
                "sha256": sha256(root / "train.png"), "label_ids_file": "labels.png",
                "label_ids_sha256": sha256(root / "labels.png"), "train_ids": {"1": 13}, "label_ids": {"1": 26}}}}
            with self.assertRaisesRegex(ValueError, "mapping mismatch"):
                ground_truth(root, {"id": "acdc", "width": 10, "height": 8}, settings)

    def test_saved_predictions_cannot_be_shown_for_changed_enhancement_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export = root / SAM_EXPORT
            export.mkdir(parents=True)
            write_json(export / "summary.json", {"status": "complete", "sam3_prompt_calls": 32,
                "inputs": [{"frame_id": "acdc", "branch": "exposure_slot", "output_sha256": "old"}], "figures": []})
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_saved_sam(root, {"rows": [{"frame_id": "acdc", "branch": "exposure_slot", "output_sha256": "new"}]})

    def test_duplicate_pair_coverage_is_rejected(self):
        record = {"frames": [{"id": "self_collected"}, {"id": "acdc"}],
                  "baseline": {"prompts": ["car", "building", "traffic light", "sign"]},
                  "pairs": [{"frame_id": "acdc", "branch": "original", "prompt": "car"}] * 32,
                  "sam3_prompt_calls": 32}
        with self.assertRaisesRegex(ValueError, "coverage"):
            verify_run(Path("."), Path("."), record)

    def test_overlay_preserves_input_and_confidence_overlap_order(self):
        source = Image.new("RGB", (10, 8), (100, 100, 100))
        before = np.asarray(source).copy()
        mask = np.ones((8, 10), dtype=bool)
        items = [{"category_id": 2, "score": .9, "mask": mask}, {"category_id": 1, "score": .6, "mask": mask}]
        result = np.asarray(overlay(source, items))
        expected = np.rint(.62*before[3, 3] + .38*np.array(COLORS[2])).astype(np.uint8)
        np.testing.assert_array_equal(result[3, 3], expected)
        np.testing.assert_array_equal(np.asarray(source), before)


if __name__ == "__main__":
    unittest.main()
