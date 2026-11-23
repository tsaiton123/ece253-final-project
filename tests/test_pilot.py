from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from PIL import Image

from evaluation.pilot import CATEGORIES, PilotError, check_annotation_structure, check_annotations, load_registry, prepare_batch, write_json
from sam3_baseline.common import sha256
from sam3_baseline.categories import LABEL_SCHEMA, TREE_LABEL_SCHEMA, TREE_CATEGORIES


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "data/splits").mkdir(parents=True)
        self.prepared = self.root / "data/prepared/clip"
        (self.prepared / "frames").mkdir(parents=True)
        frames = []
        for i in range(2):
            p = self.prepared / "frames" / f"{i:06d}.png"
            Image.new("RGB", (16, 16), (40+i, 80, 120)).save(p)
            frames.append({"file": f"frames/{p.name}", "frame_index": i, "width": 16, "height": 16,
                           "sha256": sha256(p), "source_sample_time_seconds": float(i)})
        write_json(self.prepared / "manifest.json", {"schema_version": 1, "frame_count": 2,
                   "source_id": "synthetic_test_fixture", "source_sha256": "a"*64, "frames": frames})
        self.entries = [{"clip_id": "clip_01", "session_id": "session_01", "split": "development",
                         "scene_type": "road_windshield", "prepared_dir": "data/prepared/clip"}]
        self.registry()
        self.batch = self.root / "batch"

    def registry(self):
        write_json(self.root / "data/splits/sessions.json", {"schema_version": 1, "clips": self.entries})

    def batch_and_coco(self, empty=True):
        task = prepare_batch(self.root, ["clip_01"], self.batch, count=2)
        coco = {"images": [{k: row[k] for k in ["id", "file_name", "width", "height"]} for row in task["images"]],
                "categories": CATEGORIES, "annotations": []}
        if not empty:
            coco["annotations"] = [{"id": 9, "image_id": 1, "category_id": 1, "iscrowd": 0,
                                    "segmentation": [[2, 2, 10, 2, 10, 10, 2, 10]], "bbox": [2, 2, 8, 8], "area": 64}]
        write_json(self.batch / "annotations.coco.json", coco)
        return task, coco

    def reviewed(self, task, has_instance=False):
        write_json(self.batch / "review.json", {"schema_version": 1, "images": [
            {"file_name": row["file_name"], "status": "annotated" if has_instance and i == 0 else "empty",
             "reviewed_by": "test_reviewer", "notes": "Synthetic test only"}
            for i, row in enumerate(task["images"])]})

    def check(self):
        return check_annotations(self.batch, self.batch / "annotations.coco.json")

    def test_batch_is_pending_and_preserves_pixels(self):
        task = prepare_batch(self.root, ["clip_01"], self.batch, count=2)
        self.assertFalse(task["contains_ground_truth"])
        self.assertFalse((self.batch / "annotations.coco.json").exists())
        with zipfile.ZipFile(self.batch / "images.zip") as archive:
            self.assertEqual(set(archive.namelist()), {r["file_name"] for r in task["images"]})
        self.assertTrue(all(r["status"] == "pending" for r in json.loads((self.batch / "review.json").read_text())["images"]))
        with self.assertRaises(FileExistsError):
            prepare_batch(self.root, ["clip_01"], self.batch, count=2)

    def test_demo_requires_explicit_opt_in_and_stays_practice(self):
        self.entries[0].update(scene_type="helicopter_demo", split="demo")
        self.registry()
        with self.assertRaises(PilotError):
            prepare_batch(self.root, ["clip_01"], self.batch, count=1)
        task = prepare_batch(self.root, ["clip_01"], self.batch, count=1, allow_demo=True)
        self.assertEqual(task["kind"], "format_practice")

    def test_test_split_is_not_used_for_pilot(self):
        self.entries[0]["split"] = "test"
        self.registry()
        with self.assertRaises(PilotError):
            prepare_batch(self.root, ["clip_01"], self.batch, count=1)

    def test_session_split_and_source_alias_leakage_are_rejected(self):
        self.entries.append({**self.entries[0], "clip_id": "clip_02", "split": "test"})
        self.registry()
        with self.assertRaises(PilotError):
            load_registry(self.root)
        self.entries[1].update(split="development", session_id="different_session")
        self.registry()
        with self.assertRaises(PilotError):
            load_registry(self.root)

    def test_pending_empty_annotations_are_not_ground_truth(self):
        self.batch_and_coco()
        with self.assertRaisesRegex(PilotError, "review incomplete"):
            self.check()

    def test_structure_inspection_does_not_approve_pending_review(self):
        self.batch_and_coco(empty=False)
        before = (self.batch / "review.json").read_bytes()
        result = check_annotation_structure(self.batch, self.batch / "annotations.coco.json")
        self.assertEqual(result["status"], "polygon_format_passed_review_required")
        self.assertFalse(result["human_review_checked"])
        self.assertIsNone(result["metrics"])
        self.assertEqual(result["instances"], 1)
        self.assertEqual((self.batch / "review.json").read_bytes(), before)
        with self.assertRaisesRegex(PilotError, "review incomplete"):
            self.check()

    def test_structure_inspection_rejects_rotated_box_without_mask(self):
        _, coco = self.batch_and_coco(empty=False)
        coco["annotations"][0].update(segmentation=[], attributes={"rotation": 314.8})
        write_json(self.batch / "annotations.coco.json", coco)
        with self.assertRaisesRegex(PilotError, "Annotation 9.*polygon masks"):
            check_annotation_structure(self.batch, self.batch / "annotations.coco.json")

    def test_registry_cannot_relabel_prepared_split_or_input_group(self):
        path = self.prepared / "manifest.json"
        original = json.loads(path.read_text())
        for change in [{"split": "test"}, {"input_group": "hdr_derived"}]:
            with self.subTest(change=change):
                self.entries[0]["input_group"] = "native_sdr"
                self.registry()
                write_json(path, {**original, "input_group": "native_sdr", **change})
                with self.assertRaises(PilotError):
                    load_registry(self.root)

    def test_explicit_reviewed_negatives_are_valid(self):
        task, coco = self.batch_and_coco()
        self.reviewed(task)
        result = self.check()
        self.assertEqual(result["instances"], 0)
        self.assertIsNone(result["metrics"])
        self.assertFalse(result["scoring_implemented"])
        del coco["annotations"]
        write_json(self.batch / "annotations.coco.json", coco)
        with self.assertRaisesRegex(PilotError, "must contain"):
            self.check()

    def test_polygon_review_and_empty_frame(self):
        task, _ = self.batch_and_coco(empty=False)
        self.reviewed(task, has_instance=True)
        result = self.check()
        self.assertEqual(result["category_counts"], {"car": 1, "building": 0, "traffic light": 0, "sign": 0})
        self.assertEqual(result["reviewed_images"], 2)

    def test_box_only_and_rle_are_explicitly_rejected(self):
        task, coco = self.batch_and_coco(empty=False)
        self.reviewed(task, has_instance=True)
        for segmentation in [[], {"size": [16, 16], "counts": "example"}]:
            with self.subTest(segmentation=segmentation):
                coco["annotations"][0]["segmentation"] = segmentation
                write_json(self.batch / "annotations.coco.json", coco)
                with self.assertRaises(PilotError):
                    self.check()

    def test_building_export_accepted_but_person_export_not_relabelled(self):
        task, coco = self.batch_and_coco(empty=False)
        self.reviewed(task, has_instance=True)
        coco["annotations"][0]["category_id"] = 2
        write_json(self.batch / "annotations.coco.json", coco)
        self.assertEqual(self.check()["category_counts"]["building"], 1)
        # An old category ID alone must not be interpreted as a building.
        coco["categories"] = [{"id": 1, "name": "car"}, {"id": 2, "name": "person"},
                              {"id": 3, "name": "traffic light"}, {"id": 4, "name": "sign"}]
        write_json(self.batch / "annotations.coco.json", coco)
        with self.assertRaisesRegex(PilotError, "categories"):
            self.check()
        task.pop("label_schema")
        write_json(self.batch / "task.json", task)
        with self.assertRaisesRegex(PilotError, "old/different"):
            self.check()

    def test_sign_export_and_incomplete_three_class_export(self):
        task, coco = self.batch_and_coco(empty=False)
        self.reviewed(task, has_instance=True)
        # CVAT's category IDs need not match the pipeline's numeric IDs.
        coco["categories"] = [{**row, "id": 17 if row["name"] == "sign" else row["id"]}
                              for row in CATEGORIES]
        coco["annotations"][0]["category_id"] = 17
        write_json(self.batch / "annotations.coco.json", coco)
        self.assertEqual(self.check()["category_counts"]["sign"], 1)
        coco["categories"] = [row for row in coco["categories"] if row["name"] != "sign"]
        coco["annotations"][0]["category_id"] = 1
        write_json(self.batch / "annotations.coco.json", coco)
        with self.assertRaisesRegex(PilotError, "categories"):
            self.check()

    def test_wrong_shape_grid_or_nonfinite_polygon_is_rejected(self):
        task, coco = self.batch_and_coco(empty=False)
        self.reviewed(task, has_instance=True)
        for polygon in [[2, 2, 30, 2, 30, 10], [1, 1, 1, 1, 1, 1], [2, 2, float("nan"), 3, 4, 5]]:
            with self.subTest(polygon=polygon):
                coco["annotations"][0]["segmentation"] = [polygon]
                write_json(self.batch / "annotations.coco.json", coco)
                with self.assertRaises(PilotError):
                    self.check()

    def test_tree_requires_explicit_batch_schema_and_complete_category_set(self):
        task, coco = self.batch_and_coco(empty=False)
        coco["categories"] = TREE_CATEGORIES
        coco["annotations"][0]["category_id"] = 5
        write_json(self.batch / "annotations.coco.json", coco)
        with self.assertRaisesRegex(PilotError, "categories"):
            check_annotation_structure(self.batch, self.batch / "annotations.coco.json")
        task.update(label_schema=TREE_LABEL_SCHEMA, categories=TREE_CATEGORIES)
        write_json(self.batch / "task.json", task)
        result = check_annotation_structure(self.batch, self.batch / "annotations.coco.json")
        self.assertEqual(result["category_counts"]["tree"], 1)
        self.assertFalse(result["human_review_checked"])
        with self.assertRaisesRegex(PilotError, "review incomplete"):
            self.check()
        self.reviewed(task, has_instance=True)
        self.assertEqual(self.check()["reviewed_images"], 2)
        coco["categories"] = CATEGORIES
        coco["annotations"][0]["category_id"] = 1
        write_json(self.batch / "annotations.coco.json", coco)
        with self.assertRaisesRegex(PilotError, "categories"):
            self.check()
        self.assertEqual(len(CATEGORIES), 4)
        self.assertEqual(LABEL_SCHEMA, "road_car_building_traffic_light_sign_v3")

    def test_review_disagreement_and_prediction_scores_are_rejected(self):
        task, coco = self.batch_and_coco(empty=False)
        self.reviewed(task, has_instance=False)
        with self.assertRaises(PilotError):
            self.check()
        self.reviewed(task, has_instance=True)
        coco["annotations"][0]["score"] = 0.99
        write_json(self.batch / "annotations.coco.json", coco)
        with self.assertRaises(PilotError):
            self.check()

    def test_image_mutation_and_missing_export_images_are_rejected(self):
        task, coco = self.batch_and_coco()
        self.reviewed(task)
        coco["images"].pop()
        write_json(self.batch / "annotations.coco.json", coco)
        with self.assertRaises(PilotError):
            self.check()
        Image.new("RGB", (16, 16), "red").save(self.batch / "images" / task["images"][0]["file_name"])
        with self.assertRaises(PilotError):
            self.check()


if __name__ == "__main__":
    unittest.main()
