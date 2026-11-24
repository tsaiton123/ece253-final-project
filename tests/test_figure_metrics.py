import unittest

import numpy as np

from mutual.evaluate_figure_metrics import semantic_scores


class SemanticFigureMetricTest(unittest.TestCase):
    def test_false_positive_on_other_and_missed_target_are_counted(self):
        target = np.array([[1, 1], [2, 0]])
        prediction = np.array([[1, 0], [2, 1]])
        result = semantic_scores(prediction, target, np.ones((2, 2), bool))
        self.assertAlmostEqual(result['per_class']['car']['IoU'], 1 / 3)
        self.assertEqual(result['per_class']['building']['IoU'], 1)
        self.assertAlmostEqual(result['mIoU'], 2 / 3)
        self.assertEqual(result['classes_with_union'], 2)

    def test_ignored_pixel_does_not_count_as_false_positive(self):
        target = np.array([[1, 1], [2, 0]])
        prediction = np.array([[1, 0], [2, 1]])
        valid = np.array([[True, True], [True, False]])
        result = semantic_scores(prediction, target, valid)
        self.assertEqual(result['per_class']['car']['FP'], 0)
        self.assertEqual(result['per_class']['car']['FN'], 1)
        self.assertAlmostEqual(result['mIoU'], .75)

    def test_absent_ground_truth_with_prediction_is_zero_not_na(self):
        target = np.array([[1, 1], [2, 0]])
        prediction = np.array([[1, 0], [2, 3]])
        result = semantic_scores(prediction, target, np.ones((2, 2), bool))
        self.assertEqual(result['per_class']['traffic light']['IoU'], 0)
        self.assertIsNone(result['per_class']['sign']['IoU'])
        self.assertEqual(result['classes_with_union'], 3)
        self.assertAlmostEqual(result['mIoU'], .5)

    def test_all_unclaimed_predictions_miss_ground_truth(self):
        target = np.array([[1, 1], [2, 0]])
        result = semantic_scores(np.zeros_like(target), target, np.ones((2, 2), bool))
        self.assertEqual(result['mIoU'], 0)
        self.assertEqual(result['per_class']['car']['FN'], 2)
        self.assertEqual(result['per_class']['building']['FN'], 1)


if __name__ == '__main__':
    unittest.main()
