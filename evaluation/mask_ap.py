"""COCO-style mask AP for the road pilot (numpy + Pillow only).

Follows pycocotools' ``segm`` evaluation (IoU 0.50:0.05:0.95, 101-point recall
interpolation, per-image/per-class greedy matching by score, maxDets=100),
plus an explicit rule for partial-reference ground truth.

Partial references (annotation_notes.json, ``full_housing_iou_eligible=false``)
are small emitter-only polygons, not full masks. Three modes:

* ``ignore`` (default): the reference is an ignore region. A prediction that is
  not matched to a regular GT and covers >= t of the emitter area (t = the
  current IoU threshold) is neither TP nor FP. An ignore GT can absorb several
  predictions, like a COCO crowd region.
* ``strict``: treated as a normal full-mask GT (pessimistic for the model).
* ``drop``: removed, so predictions on it count as false positives.

Report all three for classes that contain partial references.
Classes with no regular GT in the evaluated frames are ``None`` (NA), never 0.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.951, 0.05), 2)
RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101)
MAX_DETS = 100
MODES = ("ignore", "strict", "drop")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def polygons_to_mask(segmentation, height, width):
    """Union of COCO polygons as a bool HxW mask."""
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for polygon in segmentation:
        if len(polygon) < 6 or len(polygon) % 2:
            raise ValueError("Polygon needs an even number of >= 6 coordinates")
        draw.polygon([float(v) for v in polygon], fill=1, outline=1)
    return np.asarray(canvas, dtype=bool)


def iou_matrix(pred_masks, gt_masks):
    """IoU and intersection (D x G) and areas for bool mask stacks.

    Pixel counts are exact in float32 (< 2**24); divide in float64 so IoUs that
    sit exactly on a threshold (e.g. 0.5) round the same way as pycocotools.
    """
    d = pred_masks.reshape(len(pred_masks), -1).astype(np.float32)
    g = gt_masks.reshape(len(gt_masks), -1).astype(np.float32)
    inter = (d @ g.T).astype(np.float64)
    da, ga = d.sum(1, dtype=np.float64), g.sum(1, dtype=np.float64)
    union = da[:, None] + ga[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return iou, inter, da, ga


def match_image(pred_masks, pred_scores, gt_masks, gt_ignore, thresholds=IOU_THRESHOLDS):
    """COCO evaluateImg for one image and one class.

    Returns (scores, dt_matched[T,D], dt_ignored[T,D], n_regular_gt).
    """
    order = np.argsort(-np.asarray(pred_scores), kind="stable")[:MAX_DETS]
    pred_masks = pred_masks[order]
    scores = np.asarray(pred_scores)[order]
    gt_ignore = np.asarray(gt_ignore, dtype=bool)
    gorder = np.argsort(gt_ignore, kind="stable")  # regular GT first, as COCO
    gt_masks, gt_ignore = gt_masks[gorder], gt_ignore[gorder]
    T, D, G = len(thresholds), len(scores), len(gt_masks)
    matched = np.zeros((T, D), bool)
    ignored = np.zeros((T, D), bool)
    if D and G:
        iou, inter, _, ga = iou_matrix(pred_masks, gt_masks)
        # Emitter-only references are matched by containment, not IoU.
        cover = np.divide(inter, ga[None, :], out=np.zeros_like(inter), where=ga[None, :] > 0)
        score_matrix = np.where(gt_ignore[None, :], cover, iou)
        for ti, t in enumerate(thresholds):
            taken = np.zeros(G, bool)
            for di in range(D):
                best, m = min(t, 1 - 1e-10), -1
                for gi in range(G):
                    if taken[gi] and not gt_ignore[gi]:
                        continue
                    if m > -1 and not gt_ignore[m] and gt_ignore[gi]:
                        break
                    if score_matrix[di, gi] < best:
                        continue
                    best, m = score_matrix[di, gi], gi
                if m == -1:
                    continue
                ignored[ti, di] = gt_ignore[m]
                matched[ti, di] = True
                if not gt_ignore[m]:
                    taken[m] = True
    return scores, matched, ignored, int((~gt_ignore).sum())


def average_precision(per_image, thresholds=IOU_THRESHOLDS):
    """Accumulate per-image matches into AP per IoU threshold (None when no regular GT)."""
    n_gt = sum(item[3] for item in per_image)
    if n_gt == 0:
        return None
    scores = np.concatenate([item[0] for item in per_image]) if per_image else np.empty(0)
    order = np.argsort(-scores, kind="mergesort")
    aps = []
    for ti in range(len(thresholds)):
        matched = np.concatenate([item[1][ti] for item in per_image])[order]
        ignored = np.concatenate([item[2][ti] for item in per_image])[order]
        keep = ~ignored
        tp = np.cumsum(matched[keep] & True).astype(float)
        fp = np.cumsum(~matched[keep]).astype(float)
        if len(tp) == 0:
            aps.append(0.0)
            continue
        recall = tp / n_gt
        precision = tp / (tp + fp + np.spacing(1))
        for i in range(len(precision) - 1, 0, -1):
            precision[i - 1] = max(precision[i - 1], precision[i])
        q = np.zeros(len(RECALL_THRESHOLDS))
        idx = np.searchsorted(recall, RECALL_THRESHOLDS, side="left")
        for ri, pi in enumerate(idx):
            if pi < len(precision):
                q[ri] = precision[pi]
        aps.append(float(q.mean()))
    return np.asarray(aps)


def summarize(ap_by_threshold):
    if ap_by_threshold is None:
        return {"AP": None, "AP50": None, "AP75": None}
    pick = lambda t: float(ap_by_threshold[int(np.argmin(abs(IOU_THRESHOLDS - t)))])
    return {"AP": float(ap_by_threshold.mean()), "AP50": pick(0.5), "AP75": pick(0.75)}


def evaluate(predictions, ground_truth, categories, mode="ignore"):
    """predictions[(image, cat)] = (masks, scores); ground_truth[(image, cat)] = (masks, ignore flags).

    Returns {category: {AP, AP50, AP75, n_gt, n_ignored_refs}, "mean": ...}.
    Classes with n_gt == 0 are NA and excluded from the mean.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    images = sorted({k[0] for k in list(predictions) + list(ground_truth)})
    result = {}
    for cat in categories:
        per_image, n_ignore, n_gt = [], 0, 0
        for image in images:
            gm, gi = ground_truth.get((image, cat), (np.zeros((0, 1, 1), bool), np.zeros(0, bool)))
            pm, ps = predictions.get((image, cat), (np.zeros((0, 1, 1), bool), np.zeros(0)))
            gi = np.asarray(gi, bool)
            if mode == "strict":
                gi = np.zeros_like(gi)
            elif mode == "drop":
                gm, gi = gm[~gi], gi[~gi]
            if len(pm) and len(gm) and pm.shape[1:] != gm.shape[1:]:
                raise ValueError("Prediction and ground-truth grids differ")
            if len(pm) == 0 and len(gm) == 0:
                continue
            if len(gm) == 0:
                gm = np.zeros((0,) + pm.shape[1:], bool)
            if len(pm) == 0:
                pm = np.zeros((0,) + gm.shape[1:], bool)
            n_ignore += int(gi.sum())
            n_gt += int((~gi).sum())
            per_image.append(match_image(pm, ps, gm, gi))
        row = summarize(average_precision(per_image))
        row.update(n_gt=n_gt, n_ignored_refs=n_ignore)
        result[cat] = row
    present = [r["AP"] for r in result.values() if r["AP"] is not None]
    result["mean"] = {"AP": float(np.mean(present)) if present else None,
                      "classes_with_gt": len(present)}
    return result


def load_ground_truth(annotations_path, notes_path=None, categories=None):
    """Return (gt dict keyed by (file_name, category_id), image sizes, category names, report)."""
    coco = json.loads(Path(annotations_path).read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}
    if categories is not None and [names[i] for i in sorted(names)] != list(categories):
        raise ValueError("Annotation categories do not match the SAM 3 prompt order")
    partial, notes_hash_ok = set(), None
    if notes_path is not None:
        notes = json.loads(Path(notes_path).read_text())
        notes_hash_ok = notes["annotation_sha256"] == sha256(annotations_path)
        if not notes_hash_ok:
            raise ValueError("annotation_notes.json is bound to a different annotation file hash")
        partial = {n["annotation_id"] for n in notes["annotations"]
                   if n.get("full_housing_iou_eligible") is False}
    images = {im["id"]: im for im in coco["images"]}
    grouped = {}
    for ann in coco["annotations"]:
        if ann.get("iscrowd"):
            raise ValueError("iscrowd annotations are not supported")
        im = images[ann["image_id"]]
        mask = polygons_to_mask(ann["segmentation"], im["height"], im["width"])
        grouped.setdefault((im["file_name"], ann["category_id"]), []).append((mask, ann["id"] in partial))
    gt = {k: (np.stack([m for m, _ in v]), np.array([i for _, i in v], bool)) for k, v in grouped.items()}
    return gt, {im["file_name"]: (im["height"], im["width"]) for im in images.values()}, names, \
        {"annotations": len(coco["annotations"]), "partial_references": sorted(partial),
         "annotation_sha256": sha256(annotations_path), "notes_hash_ok": notes_hash_ok}


def load_run_predictions(run_dir, score_floor=0.0):
    """Predictions per (branch, file_name, category_id) from a completed SAM 3 pilot run."""
    run_dir = Path(run_dir)
    record = json.loads((run_dir / "summary.json").read_text())
    if record["status"] != "complete":
        raise ValueError("Run is not complete")
    out = {}
    for pair in record["pairs"]:
        if pair.get("mask_file") is None:
            raise ValueError("Cached pairs carry no mask file here; rerun with REUSE_ORIGINAL=False")
        with np.load(run_dir / pair["mask_file"], allow_pickle=False) as data:
            keep = data["scores"] >= score_floor
            out[(pair["branch"], pair["file_name"], int(pair["category_id"]))] = (
                data["masks"][keep], data["scores"][keep])
    return out, record


def evaluate_run(run_dir, annotations_path, notes_path=None, modes=MODES):
    """AP for every branch of a pilot run. Returns {branch: {mode: result}}."""
    predictions, record = load_run_predictions(run_dir)
    prompts = record["baseline_config"]["prompts"]
    gt, sizes, names, report = load_ground_truth(annotations_path, notes_path, prompts)
    branches = sorted({k[0] for k in predictions})
    category_ids = sorted(names)
    results = {}
    for branch in branches:
        pred = {(f, c): v for (b, f, c), v in predictions.items() if b == branch}
        for (f, c), (m, _) in pred.items():
            if m.shape[1:] != sizes[f]:
                raise ValueError(f"Prediction grid {m.shape[1:]} != annotation size {sizes[f]} for {f}")
        results[branch] = {}
        for mode in modes:
            raw = evaluate(pred, gt, category_ids, mode)
            results[branch][mode] = {names[c]: raw[c] for c in category_ids} | {"mean": raw["mean"]}
    return results, report


def table_rows(results):
    """Flat rows (branch, mode, class, AP, AP50, AP75, n_gt, n_ignored_refs, delta vs original)."""
    rows = []
    for branch, by_mode in results.items():
        for mode, by_class in by_mode.items():
            for name, r in by_class.items():
                base = results.get("original", {}).get(mode, {}).get(name, {}).get("AP")
                ap = r.get("AP")
                rows.append({"branch": branch, "mode": mode, "class": name, "AP": ap,
                             "AP50": r.get("AP50"), "AP75": r.get("AP75"),
                             "n_gt": r.get("n_gt"), "n_ignored_refs": r.get("n_ignored_refs"),
                             "delta_AP_vs_original": None if ap is None or base is None else ap - base})
    return rows
