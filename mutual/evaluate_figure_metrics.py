"""Evaluate the saved two-image midterm run without new inference.

Self-collected polygons support provisional instance mask AP. ACDC's downloaded
semantic labels support a project-class mIoU, not instance AP. Neither result
is a dataset-level benchmark or a held-out test score.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation import mask_ap
from sam3_baseline.common import read_json, sha256, write_json

BRANCHES = ('original', 'a_global', 'b_local', 'lb_half', 'lb_full')
NAMES = {1: 'car', 2: 'building', 3: 'traffic light', 4: 'sign'}
TRAIN_IDS = {1: 13, 2: 2, 3: 6, 4: 7}


def semantic_scores(prediction, target, valid):
    """Five-way confusion matrix: other/unclaimed plus four project classes."""
    confusion = np.bincount((target[valid] * 5 + prediction[valid]).ravel(),
                            minlength=25).reshape(5, 5)
    classes = {}
    for category, name in NAMES.items():
        tp = int(confusion[category, category])
        fp = int(confusion[:, category].sum()) - tp
        fn = int(confusion[category, :].sum()) - tp
        # Independent Boolean-count check catches mapping/confusion mistakes.
        actual, predicted = target == category, prediction == category
        assert tp == int(np.count_nonzero(valid & actual & predicted))
        assert fp == int(np.count_nonzero(valid & ~actual & predicted))
        assert fn == int(np.count_nonzero(valid & actual & ~predicted))
        union = tp + fp + fn
        classes[name] = dict(IoU=tp / union if union else None,
                             TP=tp, FP=fp, FN=fn, union=union)
    included = [row['IoU'] for row in classes.values() if row['IoU'] is not None]
    return dict(per_class=classes, mIoU=float(np.mean(included)) if included else None,
                classes_with_union=len(included), confusion_matrix=confusion.tolist())


def evaluate_figures(root):
    root = Path(root)
    run = root / read_json(root / 'mutual/latest_run.json')['run_directory']
    record = read_json(run / 'summary.json')
    assert record['status'] == 'complete' and len(record['pairs']) == 40
    for file, expected in record['protected_sha256'].items():
        assert sha256(root / file) == expected, file
    for row in record['images']:
        assert sha256(run / row['file']) == row['sha256']
    for pair in record['pairs']:
        assert sha256(run / pair['mask_file']) == pair['mask_sha256']

    file_name = 'img6078_27s__000000.png'
    gt, _, _, gt_report = mask_ap.load_ground_truth(
        root / 'data/annotations/road_pilot_001/annotations.coco.json',
        root / 'data/annotations/road_pilot_001/annotation_notes.json',
        record['config']['prompts'])
    gt = {key: value for key, value in gt.items() if key[0] == file_name}
    assert {key[0] for key in gt} == {file_name}, 'Evaluate only the displayed frame'
    self_results = {}
    matrix_checks = 0
    original_iou = mask_ap.iou_matrix

    def checked_iou(predictions, references):
        nonlocal matrix_checks
        result = original_iou(predictions, references)
        exact_inter = np.array([[np.count_nonzero(p & g) for g in references]
                                for p in predictions], dtype=np.float64)
        pa = np.array([np.count_nonzero(p) for p in predictions], dtype=np.float64)
        ga = np.array([np.count_nonzero(g) for g in references], dtype=np.float64)
        union = pa[:, None] + ga[None, :] - exact_inter
        exact_iou = np.divide(exact_inter, union, out=np.zeros_like(union), where=union > 0)
        assert np.array_equal(result[1], exact_inter)
        assert np.array_equal(result[0], exact_iou)
        matrix_checks += 1
        return result

    mask_ap.iou_matrix = checked_iou
    try:
        for branch in BRANCHES:
            pred = {}
            for pair in record['pairs']:
                if pair['frame'] == 'self_collected' and pair['branch'] == branch:
                    with np.load(run / pair['mask_file'], allow_pickle=False) as data:
                        pred[(file_name, pair['category_id'])] = (data['masks'], data['scores'])
            self_results[branch] = {}
            for mode in mask_ap.MODES:
                raw = mask_ap.evaluate(pred, gt, sorted(NAMES), mode=mode)
                self_results[branch][mode] = {NAMES[c]: raw[c] for c in NAMES} | {'mean': raw['mean']}
            print('Self-collected', branch, self_results[branch]['ignore']['mean'], flush=True)
    finally:
        mask_ap.iou_matrix = original_iou

    gt_path = root / ('data/external/acdc/gt/night/train/GOPR0351/'
                     'GOPR0351_frame_000233_gt_labelTrainIds.png')
    labels = np.asarray(Image.open(gt_path))
    valid = labels != 255
    target = np.zeros(labels.shape, np.int64)
    for category, train_id in TRAIN_IDS.items():
        target[labels == train_id] = category
    acdc_results = {}
    threshold = record['config']['display_threshold']
    for branch in BRANCHES:
        prediction = np.zeros(labels.shape, np.int64)
        best_score = np.full(labels.shape, -np.inf, np.float32)
        for pair in record['pairs']:
            if pair['frame'] != 'acdc' or pair['branch'] != branch:
                continue
            with np.load(run / pair['mask_file'], allow_pickle=False) as data:
                for mask, score in zip(data['masks'], data['scores']):
                    if score >= threshold:
                        # Later equal-score instances win, matching the figure renderer.
                        choose = mask & (score >= best_score)
                        prediction[choose] = pair['category_id']
                        best_score[choose] = score
        acdc_results[branch] = semantic_scores(prediction, target, valid)
        print('ACDC', branch, acdc_results[branch]['mIoU'], flush=True)

    output = {
        'run_directory': str(run.relative_to(root)),
        'summary_sha256_at_evaluation': sha256(run / 'summary.json'),
        'source_ground_truth_and_prediction_hashes_verified': True,
        'new_model_calls': 0,
        'self_collected': {
            'image': file_name, 'metric': 'single-image mask mAP@[0.50:0.05:0.95]',
            'primary_partial_reference_mode': 'ignore',
            'candidate_score_floor': record['config']['candidate_threshold'],
            'max_detections_per_image_class': mask_ap.MAX_DETS,
            'recall_interpolation_points': len(mask_ap.RECALL_THRESHOLDS),
            'mean_classes': ['building', 'traffic light', 'sign'],
            'excluded_class': 'car: no ground-truth instance in this image',
            'annotation_review': 'pending; provisional result',
            'partial_reference_count': 2,
            'partial_reference_policy': 'Project-specific emitter containment ignore rule; not standard COCO crowd IoU',
            'ground_truth_report': gt_report,
            'results': self_results,
        },
        'acdc': {
            'image': 'GOPR0351_frame_000233_rgb_anon.png',
            'metric': 'single-image project-class semantic mIoU',
            'score_threshold': threshold, 'mask_threshold': record['config']['mask_threshold'],
            'overlap_policy': 'Highest instance score per pixel; later equal-score instance wins, as in the figures',
            'train_id_mapping': TRAIN_IDS,
            'mean_classes_for_this_image': ['car', 'building', 'sign'],
            'excluded_class': 'traffic light: no GT or displayed prediction in any branch (zero union)',
            'valid_pixel_policy': 'Exclude only labelTrainIds 255; other semantic classes remain in the domain and can contribute false positives',
            'unclaimed_pixel_policy': 'Unclaimed pixels count as false negatives when GT is a target class',
            'invalid_region_mask_policy': 'Do not exclude invIds=1 automatically; annotated semantic pixels remain evaluated',
            'sign_scope': 'GT is traffic sign; frozen SAM prompt is broader sign',
            'not_official_benchmark': 'One training image and a project-class subset; not the official ACDC 19-class score',
            'valid_pixels': int(valid.sum()), 'ignored_label_pixels': int((~valid).sum()),
            'results': acdc_results,
        },
        'verification': {'exact_integer_iou_matrix_crosschecks': matrix_checks,
                         'semantic_confusion_boolean_counts_agree': True},
        'sources': [
            'https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py',
            'https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/evaluation/evalPixelLevelSemanticLabeling.py',
            'https://acdc.vision.ee.ethz.ch/overview',
        ],
    }
    destination = root / 'mutual/metrics'
    destination.mkdir(exist_ok=True)
    write_json(destination / 'two_image_metrics.json', output)
    rows = []
    for frame, metric in [('self_collected', 'mask_mAP'), ('acdc', 'semantic_mIoU')]:
        def value(branch):
            return (self_results[branch]['ignore']['mean']['AP'] if frame == 'self_collected'
                    else acdc_results[branch]['mIoU'])
        for branch in BRANCHES:
            rows.append(dict(frame=frame, branch=branch, metric=metric, value=value(branch),
                             percent=value(branch) * 100,
                             delta_percentage_points=(value(branch) - value('original')) * 100))
    with (destination / 'two_image_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output


if __name__ == '__main__':
    evaluate_figures(Path(__file__).resolve().parents[1])
