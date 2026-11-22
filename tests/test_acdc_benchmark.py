"""Synthetic checks for batch sampling, semantic scoring and cache integrity."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mutual.acdc_benchmark import (confusion_counts, merge_instances, project_target,
    scores_from_confusion, select_train_rows, verify_outputs)
from sam3_baseline.common import sha256


class AcdcBenchmarkTests(unittest.TestCase):
    def test_sampling_is_train_only_reproducible_and_spans_temporal_quartiles(self):
        rows = [{'id': f'{s}_{i:03d}', 'sequence': s, 'split': split}
                for s in ('a', 'b') for split in ('train', 'val') for i in range(16)]
        chosen = select_train_rows(rows)
        self.assertEqual(chosen, select_train_rows(list(reversed(rows))))
        self.assertTrue(all(r['split'] == 'train' for r in chosen))
        self.assertEqual(len({r['id'] for r in chosen}), 8)
        for s in ('a', 'b'):
            self.assertEqual({int(r['id'].split('_')[1]) // 4 for r in chosen if r['sequence'] == s}, {0, 1, 2, 3})

    def test_mapping_keeps_other_labeled_pixels_and_ignores_only_255(self):
        labels = np.array([[13, 2, 6, 7, 0, 255]], np.uint8)
        target, valid = project_target(labels)
        np.testing.assert_array_equal(target, [[1, 2, 3, 4, 0, 0]])
        np.testing.assert_array_equal(valid, [[True, True, True, True, True, False]])
        pred = np.array([[0, 2, 3, 4, 1, 1]], np.uint8)
        scores = scores_from_confusion(confusion_counts(pred, target, valid))
        self.assertEqual(scores['per_class']['car'], {'IoU': 0., 'TP': 0, 'FP': 1, 'FN': 1, 'union': 2, 'GT_pixels': 1})
        self.assertEqual(scores['mIoU'], .75)

    def test_pooled_iou_is_not_mean_of_image_iou(self):
        first = np.zeros((5, 5), np.int64)
        second = first.copy()
        first[1, 1] = 1
        second[1, 0] = 99
        self.assertEqual(scores_from_confusion(first + second)['per_class']['car']['IoU'], .01)
        image_mean = (scores_from_confusion(first)['mIoU'] + scores_from_confusion(second)['mIoU']) / 2
        self.assertEqual(image_mean, .5)

    def test_absent_gt_with_predictions_counts_as_zero_not_na(self):
        counts = np.zeros((5, 5), np.int64)
        counts[0, 3] = 5
        scores = scores_from_confusion(counts)
        self.assertEqual(scores['per_class']['traffic light']['IoU'], 0)
        self.assertIsNone(scores['per_class']['car']['IoU'])
        self.assertEqual(scores['classes_with_union'], 1)

    def test_overlap_highest_score_threshold_and_deterministic_tie(self):
        pred = np.zeros((1, 3), np.uint8)
        best = np.full(pred.shape, -np.inf, np.float32)
        masks = np.array([[[True, True, True]], [[False, False, True]]])
        merge_instances(pred, best, masks, np.array([.6, .8], np.float32), 1)
        merge_instances(pred, best, np.ones((1, 1, 3), bool), np.array([.6], np.float32), 2)
        merge_instances(pred, best, np.ones((1, 1, 3), bool), np.array([.49], np.float32), 3)
        np.testing.assert_array_equal(pred, [[2, 2, 1]])

    def test_zero_candidates_preserve_unclaimed_pixels(self):
        pred = np.zeros((2, 3), np.uint8)
        merge_instances(pred, np.full(pred.shape, -np.inf, np.float32),
                        np.empty((0, 2, 3), bool), np.array([], np.float32), 1)
        self.assertFalse(pred.any())

    def test_changed_prediction_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'input').write_bytes(b'original')
            (p / 'prediction').write_bytes(b'predicted')
            row = {'frame': 'frame', 'branch': 'original', 'file': 'input', 'sha256': sha256(p / 'input')}
            pair = {'frame': 'frame', 'branch': 'original', 'category_id': 1,
                    'input_sha256': row['sha256'], 'mask_file': 'prediction', 'mask_sha256': sha256(p / 'prediction')}
            record = {'images': [row], 'pairs': [pair]}
            verify_outputs(p, record)
            (p / 'prediction').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Prediction changed'):
                verify_outputs(p, record)


if __name__ == '__main__':
    unittest.main()
