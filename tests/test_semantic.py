"""Synthetic semantic evaluation contracts, independent of model predictions."""
import unittest
import numpy as np

from evaluation.semantic import (resolve_polygon_unions, project_labels, merge_predictions,
                                 confusion_counts, scores_from_confusion)

NAMES = {1: "car", 2: "building", 3: "traffic light", 4: "sign"}


class SemanticEvaluationTests(unittest.TestCase):
    def test_gt_foreground_preserved_and_unresolved_conflicts_ignored(self):
        unions = {c: np.zeros((1, 6), bool) for c in range(1, 6)}
        unions[2][0, [0, 1, 2]] = True
        unions[5][0, [1, 2, 3]] = True
        unions[4][0, [0, 2]] = True
        unions[3][0, 2] = True
        labels, audit = resolve_polygon_unions(unions)
        np.testing.assert_array_equal(labels, [[4, 255, 255, 5, 0, 0]])
        self.assertEqual(audit["ignored_pixels"], 2)
        self.assertEqual(audit["resolved_foreground_over_background_pixels"], 1)
        reversed_labels, _ = resolve_polygon_unions(dict(reversed(list(unions.items()))))
        np.testing.assert_array_equal(labels, reversed_labels)

    def test_tree_is_valid_other_when_projecting_to_four_classes(self):
        labels = np.array([[1, 2, 3, 4, 5, 0, 255]], np.uint8)
        target, valid = project_labels(labels, {c: c for c in NAMES}, range(6))
        np.testing.assert_array_equal(target, [[1, 2, 3, 4, 0, 0, 0]])
        np.testing.assert_array_equal(valid, [[True, True, True, True, True, True, False]])
        prediction = target.copy(); prediction[0, 4] = 2
        result = scores_from_confusion(confusion_counts(prediction, target, valid, 4), NAMES)
        self.assertEqual(result["per_class"]["building"]["FP"], 1)

    def test_contained_same_class_duplicate_does_not_change_regions(self):
        pred = np.zeros((2, 3), np.uint8)
        best = np.full(pred.shape, -np.inf, np.float32)
        large = np.ones((1, 2, 3), bool)
        small = np.zeros_like(large); small[0, 0, 0] = True
        merge_predictions(pred, best, large, np.array([.8]), 3)
        before = pred.copy()
        merge_predictions(pred, best, small, np.array([.6]), 3)
        np.testing.assert_array_equal(pred, before)

    def test_cross_class_highest_covering_score_and_fixed_tie(self):
        pred = np.zeros((1, 3), np.uint8)
        best = np.full(pred.shape, -np.inf, np.float32)
        merge_predictions(pred, best, np.array([[[True, True, False]], [[False, False, True]]]), np.array([.6, .9]), 1)
        merge_predictions(pred, best, np.ones((1, 1, 3), bool), np.array([.6]), 2)
        merge_predictions(pred, best, np.ones((1, 1, 3), bool), np.array([.49]), 4)
        np.testing.assert_array_equal(pred, [[2, 2, 1]])

    def test_dashboard_false_positive_gets_zero_iou_not_na(self):
        target = np.array([[2, 2, 0, 0]], np.uint8)
        prediction = np.array([[2, 0, 1, 1]], np.uint8)
        result = scores_from_confusion(confusion_counts(prediction, target, np.ones(target.shape, bool), 4), NAMES)
        self.assertEqual(result["per_class"]["car"]["IoU"], 0)
        self.assertEqual(result["per_class"]["car"]["FP"], 2)
        self.assertIsNone(result["per_class"]["traffic light"]["IoU"])
        self.assertEqual(result["mIoU"], .25)

    def test_void_pixels_excluded_and_pooled_counts_not_image_means(self):
        target = np.array([[1, 1, 0]], np.uint8)
        prediction = np.array([[1, 0, 4]], np.uint8)
        valid = np.array([[True, True, False]])
        result = scores_from_confusion(confusion_counts(prediction, target, valid, 4), NAMES)
        self.assertEqual(result["mIoU"], .5)
        self.assertIsNone(result["per_class"]["sign"]["IoU"])
        a = np.zeros((5, 5), np.int64); b = a.copy()
        a[1, 1] = 1; b[1, 0] = 99
        self.assertEqual(scores_from_confusion(a+b, NAMES)["mIoU"], .01)

    def test_bad_labels_and_nonfinite_confidence_rejected(self):
        with self.assertRaises(ValueError):
            project_labels(np.array([[20]], np.uint8), {13: 1}, range(19))
        with self.assertRaises(ValueError):
            merge_predictions(np.zeros((1, 1), np.uint8), np.zeros((1, 1)),
                              np.ones((1, 1, 1), bool), np.array([np.nan]), 1)


if __name__ == "__main__":
    unittest.main()
