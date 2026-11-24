"""Pixel-level evaluation with explicit polygon conflicts and instance merging."""
from itertools import combinations

import numpy as np

from evaluation.mask_ap import polygons_to_mask


def polygon_unions(annotations, height, width, category_ids):
    unions = {c: np.zeros((height, width), dtype=bool) for c in category_ids}
    instances = {c: 0 for c in category_ids}
    for annotation in annotations:
        category = annotation["category_id"]
        if category not in unions or annotation.get("iscrowd", 0):
            raise ValueError("Unexpected category/crowd annotation in semantic conversion")
        segments = annotation["segmentation"]
        if not isinstance(segments, list) or not segments:
            raise ValueError("This converter requires nonempty COCO polygons")
        if any(not np.isfinite(np.asarray(p, dtype=float)).all() for p in segments):
            raise ValueError("Polygon has nonfinite coordinates")
        unions[category] |= polygons_to_mask(segments, height, width)
        instances[category] += 1
    return unions, instances


def resolve_polygon_unions(unions, foreground=(1, 3, 4), background=(2, 5)):
    """Foreground beats building/tree; unresolved within-group conflicts are void.

    This explicit policy is independent of model outputs and annotation order.
    Tree remains a real GT class during resolution, even in a four-class run.
    """
    if set(unions) != set(foreground) | set(background) or set(foreground) & set(background):
        raise ValueError("Every GT class must occur in exactly one conflict group")
    shape = next(iter(unions.values())).shape
    if len(shape) != 2 or any(m.shape != shape or m.dtype != bool for m in unions.values()):
        raise ValueError("GT class unions must be boolean masks on one grid")
    fg_count = np.stack([unions[c] for c in foreground]).sum(0)
    bg_count = np.stack([unions[c] for c in background]).sum(0)
    all_count = fg_count + bg_count
    ignored_fg = fg_count > 1
    ignored_bg = (fg_count == 0) & (bg_count > 1)
    ignored = ignored_fg | ignored_bg
    labels = np.zeros(shape, dtype=np.uint8)
    for category in foreground:
        labels[(fg_count == 1) & unions[category]] = category
    for category in background:
        labels[(fg_count == 0) & (bg_count == 1) & unions[category]] = category
    labels[ignored] = 255
    audit = {
        "total_pixels": int(labels.size),
        "raw_cross_class_overlap_pixels": int((all_count > 1).sum()),
        "resolved_foreground_over_background_pixels": int(((fg_count == 1) & (bg_count > 0)).sum()),
        "ignored_foreground_conflict_pixels": int(ignored_fg.sum()),
        "ignored_background_conflict_pixels": int(ignored_bg.sum()),
        "ignored_pixels": int(ignored.sum()),
        "valid_pixels": int((~ignored).sum()),
        "pairwise_overlap_pixels": {f"{a}:{b}": int((unions[a] & unions[b]).sum())
                                    for a, b in combinations(sorted(unions), 2)},
        "per_class": {str(c): {"union_pixels": int(mask.sum()),
            "valid_target_pixels": int((labels == c).sum()),
            "ignored_union_pixels": int((mask & ignored).sum()),
            "overridden_by_foreground_pixels": int((mask & (fg_count == 1)).sum()) if c in background else 0}
            for c, mask in unions.items()},
    }
    return labels, audit


def project_labels(labels, mapping, allowed_source_ids):
    """Project a semantic taxonomy; unselected labeled classes stay valid 'other'."""
    if labels.ndim != 2 or not np.isin(labels, [*allowed_source_ids, 255]).all():
        raise ValueError("Unexpected semantic GT labels")
    target = np.zeros(labels.shape, dtype=np.uint8)
    for source_id, category in mapping.items():
        target[labels == source_id] = category
    return target, labels != 255


def merge_predictions(prediction, best_score, masks, scores, category, threshold=.5):
    """Highest accepted instance score per pixel; later equal scores win."""
    if best_score.dtype.kind != "f":
        raise ValueError("Confidence comparison buffer must use a floating dtype")
    # Compare/store with one precision so literal 0.6 does not lose a tie to
    # float32(0.6). Real SAM NPZ scores and comparison buffers are both float32.
    scores = np.asarray(scores, dtype=best_score.dtype)
    if masks.dtype != bool or masks.shape != (len(scores), *prediction.shape):
        raise ValueError("Prediction masks do not match the native grid")
    if best_score.shape != prediction.shape or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid confidence scores/grid")
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid score threshold")
    for mask, score in zip(masks, scores):
        if score >= threshold:
            selected = mask & (score >= best_score)
            prediction[selected] = category
            best_score[selected] = score


def confusion_counts(prediction, target, valid, num_classes):
    size = num_classes + 1
    if prediction.shape != target.shape or valid.shape != target.shape or valid.dtype != bool:
        raise ValueError("Prediction, target and valid masks must have matching grids")
    if not np.isin(prediction, range(size)).all() or not np.isin(target, range(size)).all():
        raise ValueError("Labels outside the declared evaluation class set")
    return np.bincount((target[valid].astype(np.int64) * size + prediction[valid]).ravel(),
                       minlength=size**2).reshape(size, size)


def scores_from_confusion(counts, names):
    if list(sorted(names)) != list(range(1, len(names)+1)):
        raise ValueError("Evaluation classes must be contiguous 1..N; zero is other")
    size = len(names) + 1
    counts = np.asarray(counts)
    if counts.shape != (size, size) or counts.dtype.kind not in "iu" or np.any(counts < 0):
        raise ValueError("Expected a nonnegative integer confusion matrix")
    per_class = {}
    for category, name in names.items():
        tp = int(counts[category, category])
        fp = int(counts[:, category].sum()) - tp
        fn = int(counts[category, :].sum()) - tp
        union = tp + fp + fn
        per_class[name] = {"IoU": tp / union if union else None, "TP": tp, "FP": fp, "FN": fn,
                           "union": union, "GT_pixels": tp + fn, "predicted_pixels": tp + fp}
    included = [name for name, row in per_class.items() if row["IoU"] is not None]
    return {"per_class": per_class, "mIoU": float(np.mean([per_class[n]["IoU"] for n in included])) if included else None,
            "classes_with_union": len(included), "mean_classes": included, "confusion_matrix": counts.tolist()}
