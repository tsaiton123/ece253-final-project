import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation import mask_ap as M


def box(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


class MaskAPTest(unittest.TestCase):
    def setUp(self):
        self.gt = box(40, 40, 5, 25, 5, 25)

    def run_ap(self, preds, gt, ignore=None, mode="ignore"):
        pm = np.stack([p for p, _ in preds]) if preds else np.zeros((0, 40, 40), bool)
        ps = np.array([s for _, s in preds])
        gi = np.array(ignore if ignore is not None else [False] * len(gt))
        return M.evaluate({("a", 1): (pm, ps)}, {("a", 1): (np.stack(gt), gi)}, [1], mode)[1]

    def test_perfect_and_empty(self):
        self.assertAlmostEqual(self.run_ap([(self.gt, .9)], [self.gt])["AP"], 1.0)
        self.assertEqual(self.run_ap([], [self.gt])["AP"], 0.0)

    def test_no_gt_is_na_not_zero(self):
        r = M.evaluate({("a", 1): (np.stack([self.gt]), np.array([.9]))}, {}, [1])
        self.assertIsNone(r[1]["AP"])
        self.assertIsNone(r["mean"]["AP"])

    def test_false_positive_ranked_first_halves_precision(self):
        far = box(40, 40, 30, 38, 30, 38)
        r = self.run_ap([(far, .9), (self.gt, .5)], [self.gt])
        self.assertAlmostEqual(r["AP50"], 0.5, places=2)

    def test_iou_threshold_sweep(self):
        shifted = box(40, 40, 5, 25, 7, 27)  # IoU = 18/22 = 0.818
        r = self.run_ap([(shifted, .9)], [self.gt])
        self.assertAlmostEqual(r["AP50"], 1.0)
        self.assertAlmostEqual(r["AP75"], 1.0)
        self.assertLess(r["AP"], 1.0)
        self.assertGreater(r["AP"], 0.5)

    def test_ignore_reference_is_neither_tp_nor_fp(self):
        emitter = box(40, 40, 10, 14, 10, 14)
        housing = box(40, 40, 8, 20, 8, 16)  # covers the emitter, larger than it
        regular = box(40, 40, 28, 38, 28, 38)
        both = [self.gt, emitter]
        kw = dict(ignore=[False, True])
        # prediction on the emitter ranked above the true hit
        gt_set = [regular, emitter]
        preds = [(housing, .95), (regular, .9)]
        self.assertAlmostEqual(self.run_ap(preds, gt_set, ignore=[False, True], mode="ignore")["AP"], 1.0)
        self.assertLess(self.run_ap(preds, gt_set, ignore=[False, True], mode="drop")["AP50"], 1.0)
        # strict treats the emitter as full GT: housing no longer matches at 0.5 IoU, so one GT is missed
        self.assertLess(self.run_ap(preds, gt_set, ignore=[False, True], mode="strict")["AP50"], 1.0)

    def test_ignore_only_class_is_na(self):
        emitter = box(40, 40, 10, 14, 10, 14)
        r = self.run_ap([(emitter, .9)], [emitter], ignore=[True])
        self.assertIsNone(r["AP"])
        self.assertEqual(r["n_ignored_refs"], 1)

    def test_polygon_rasterization(self):
        mask = M.polygons_to_mask([[2, 2, 12, 2, 12, 12, 2, 12]], 20, 20)
        self.assertTrue(abs(int(mask.sum()) - 100) <= 44)
        union = M.polygons_to_mask([[0, 0, 4, 0, 4, 4, 0, 4], [10, 10, 14, 10, 14, 14, 10, 14]], 20, 20)
        self.assertTrue(union[2, 2] and union[12, 12] and not union[7, 7])
        with self.assertRaises(ValueError):
            M.polygons_to_mask([[0, 0, 1, 1]], 5, 5)

    def test_gt_loader_binds_notes_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            coco = {"images": [{"id": 1, "file_name": "f.png", "height": 20, "width": 20}],
                    "categories": [{"id": 1, "name": "car"}],
                    "annotations": [{"id": 7, "image_id": 1, "category_id": 1, "iscrowd": 0,
                                     "segmentation": [[2, 2, 10, 2, 10, 10, 2, 10]]}]}
            (tmp / "a.json").write_text(json.dumps(coco))
            notes = {"annotation_sha256": M.sha256(tmp / "a.json"),
                     "annotations": [{"annotation_id": 7, "full_housing_iou_eligible": False}]}
            (tmp / "n.json").write_text(json.dumps(notes))
            gt, sizes, names, report = M.load_ground_truth(tmp / "a.json", tmp / "n.json", ["car"])
            self.assertTrue(gt[("f.png", 1)][1][0])
            self.assertEqual(report["partial_references"], [7])
            notes["annotation_sha256"] = "0" * 64
            (tmp / "n.json").write_text(json.dumps(notes))
            with self.assertRaises(ValueError):
                M.load_ground_truth(tmp / "a.json", tmp / "n.json", ["car"])
            with self.assertRaises(ValueError):
                M.load_ground_truth(tmp / "a.json", None, ["building"])


if __name__ == "__main__":
    unittest.main()


class RunEvaluationTest(unittest.TestCase):
    def test_evaluate_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "masks").mkdir()
            coco = {"images": [{"id": 1, "file_name": "f.png", "height": 30, "width": 30}],
                    "categories": [{"id": i, "name": n} for i, n in enumerate(["car", "building", "traffic light", "sign"], 1)],
                    "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
                                     "segmentation": [[5, 5, 20, 5, 20, 20, 5, 20]]}]}
            (tmp / "a.json").write_text(json.dumps(coco))
            good = M.polygons_to_mask(coco["annotations"][0]["segmentation"], 30, 30)
            pairs = []
            for branch, mask in [("original", good), ("lb_full", np.zeros_like(good))]:
                for cid in range(1, 5):
                    name = f"masks/{branch}_{cid}.npz"
                    on = cid == 1
                    np.savez_compressed(tmp / name, masks=mask[None] if on else np.zeros((0, 30, 30), bool),
                                        scores=np.array([.9], np.float32) if on else np.zeros(0, np.float32),
                                        boxes_xyxy=np.zeros((int(on), 4), np.float32),
                                        category_ids=np.array([cid], np.int32) if on else np.zeros(0, np.int32))
                    pairs.append({"branch": branch, "file_name": "f.png", "category_id": cid, "mask_file": name})
            (tmp / "summary.json").write_text(json.dumps({"status": "complete", "pairs": pairs,
                "baseline_config": {"prompts": ["car", "building", "traffic light", "sign"]}}))
            results, report = M.evaluate_run(tmp, tmp / "a.json")
            self.assertAlmostEqual(results["original"]["ignore"]["car"]["AP"], 1.0)
            self.assertEqual(results["lb_full"]["ignore"]["car"]["AP"], 0.0)
            self.assertIsNone(results["original"]["ignore"]["sign"]["AP"])
            rows = M.table_rows(results)
            drop = [r for r in rows if r["branch"] == "lb_full" and r["class"] == "car" and r["mode"] == "ignore"][0]
            self.assertAlmostEqual(drop["delta_AP_vs_original"], -1.0)
