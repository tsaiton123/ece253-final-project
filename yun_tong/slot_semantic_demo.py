"""Semantic IoU for the two fixed notebook 08 images, using saved SAM masks."""
from collections import defaultdict
from datetime import datetime, timezone
import csv
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from evaluation.semantic import (polygon_unions, resolve_polygon_unions, project_labels,
                                 merge_predictions, confusion_counts, scores_from_confusion)
from sam3_baseline.common import environment, read_json, sha256, write_json
from sam3_baseline.results import COLORS
from yun_tong.slot_demo import EXPORT, load_saved
from yun_tong.slot_sam_demo import load_saved_sam

CONFIG = "yun_tong/configs/exposure_slot_semantic_demo.json"
SEMANTIC_EXPORT = EXPORT + "/semantic"
NAMES = {1: "car", 2: "building", 3: "traffic light", 4: "sign"}
TITLES = {"original": "Original", "a_global": "A: Global", "b_local": "B: Local", "exposure_slot": "Exposure-slot"}


def _csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _save_labels(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(values.astype(np.uint8)).save(path)
    with Image.open(path) as im:
        np.testing.assert_array_equal(np.asarray(im), values)


def _convert_self_dataset(root, run, settings):
    cfg = settings["self_collected"]
    coco, active, review = [read_json(root / cfg[name]) for name in ("annotations", "active_manifest", "review")]
    if sha256(root / cfg["annotations"]) != cfg["annotations_sha256"] or active["annotation_sha256"] != cfg["annotations_sha256"]:
        raise ValueError("Self-collected annotation provenance changed")
    if review["annotation_sha256"] != cfg["annotations_sha256"]:
        raise ValueError("Review belongs to different annotations")
    names = {c["id"]: c["name"] for c in coco["categories"]}
    if names != dict(enumerate(cfg["all_category_names"], 1)):
        raise ValueError("Unexpected self-collected categories")
    membership = {im["file_name"]: im for im in active["images"]}
    if set(membership) != {im["file_name"] for im in coco["images"]} or len(membership) != 57:
        raise ValueError("Use exactly the finalized 57-image dataset")
    reviews = {im["file_name"]: im for im in review["images"]}
    grouped = defaultdict(list)
    for annotation in coco["annotations"]:
        grouped[annotation["image_id"]].append(annotation)
    rows = []
    for frame in sorted(coco["images"], key=lambda im: im["file_name"]):
        unions, instances = polygon_unions(grouped[frame["id"]], frame["height"], frame["width"], names)
        labels, audit = resolve_polygon_unions(unions, cfg["foreground_classes"], cfg["background_classes"])
        destination = run / "targets/self_collected57" / frame["file_name"]
        _save_labels(destination, labels)
        row = {"image_id": frame["id"], "file_name": frame["file_name"],
               "width": frame["width"], "height": frame["height"],
               "source_image_sha256": membership[frame["file_name"]]["sha256"],
               "split": membership[frame["file_name"]]["split"],
               "scene_type": membership[frame["file_name"]]["scene_type"],
               "review_status": reviews[frame["file_name"]]["status"],
               "semantic_gt_file": destination.relative_to(run).as_posix(), "sha256": sha256(destination),
               "instances_per_class": instances, **audit}
        rows.append(row)
    totals = {k: sum(row[k] for row in rows) for k in ("total_pixels", "raw_cross_class_overlap_pixels",
        "resolved_foreground_over_background_pixels", "ignored_foreground_conflict_pixels",
        "ignored_background_conflict_pixels", "ignored_pixels", "valid_pixels")}
    conversion = {"status": "converted_provisional", "images": 57, "categories": names,
        "ignore_value": 255, "background_value": 0, "policy": cfg["gt_overlap_policy"],
        "annotation_sha256": cfg["annotations_sha256"], "review_sha256": sha256(root / cfg["review"]),
        "review_modified": False, "model_predictions_used_for_conversion": False,
        "totals": totals, "rows": rows}
    write_json(run / "gt_conversion.json", conversion)
    flat = []
    for row in rows:
        flat.append({k: row[k] for k in ("file_name", "split", "scene_type", "review_status", *totals.keys())})
    _csv(run / "gt_conversion.csv", flat)
    return conversion


def _overlay(rgb, labels, valid, include_tree=False):
    colors = {**COLORS, **({5: (172, 112, 240)} if include_tree else {})}
    out = np.asarray(rgb).astype(np.float32)
    for category, color in colors.items():
        mask = (labels == category) & valid
        out[mask] = .6 * out[mask] + .4 * np.array(color)
    yy, xx = np.indices(labels.shape)
    shade = np.where(((xx // 6 + yy // 6) % 2) == 0, 90, 175)
    out[~valid] = shade[~valid, None]
    return np.rint(out).clip(0, 255).astype(np.uint8)


def _render(root, run, record, sam):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = []
    for frame in sam["frames"]:
        fid = frame["id"]
        info = record["datasets"][fid]
        with Image.open(run / info["target_file"]) as im:
            encoded_target = np.asarray(im)
        valid = encoded_target != 255
        target = np.where(valid, encoded_target, 0)
        source = root / sam["enhancement_source_run"]
        original_row = next(row for row in sam["inputs"] if row["frame_id"] == fid and row["branch"] == "original")
        with Image.open(source / original_row["output_file"]) as im:
            original = np.asarray(im)
        portrait = frame["height"] > frame["width"]
        fig, axes = plt.subplots(1 if portrait else 2, 5 if portrait else 3,
                                 figsize=(17, 7.6) if portrait else (16, 9.6))
        axes = axes.ravel()
        axes[0].imshow(_overlay(original, target, valid)); axes[0].set_title("Semantic GT\nGray hatch = ignored", fontsize=11)
        for index, branch in enumerate(record["settings"]["branches"], 1):
            result = info["results"][branch]
            with Image.open(run / result["prediction_file"]) as im:
                prediction = np.asarray(im)
            row = next(row for row in sam["inputs"] if row["frame_id"] == fid and row["branch"] == branch)
            with Image.open(source / row["output_file"]) as im:
                rgb = np.asarray(im)
            axes[index].imshow(_overlay(rgb, prediction, valid))
            axes[index].set_title(f"{TITLES[branch]} + SAM 3\nmIoU {result['mIoU']*100:.2f}% ({result['classes_with_union']} classes)", fontsize=11)
        for ax in axes:
            ax.set_axis_off()
        if not portrait:
            axes[5].text(.04, .65, "One ACDC training image\nFour project classes\nTraffic light: N/A (zero union)\nOther labeled pixels remain valid\nNot the official 19-class benchmark", transform=axes[5].transAxes,
                         fontsize=12, linespacing=1.8, color="#536573")
        scope = "Provisional polygon-derived GT; four-class demo" if portrait else "Four-class subset; one train example"
        fig.suptitle(frame["title"] + " | Semantic IoU", fontsize=17, fontweight="bold", y=.98)
        fig.text(.5, .925, scope + " | score / mask thresholds 0.50 | no new inference", ha="center", fontsize=11)
        footer = ("No car GT: IoU is N/A without predictions, but 0 with false-positive pixels; mean class counts therefore differ." if portrait else
                  "IoU measures semantic regions after confidence-based overlap resolution; no instance matching or mask AP.")
        fig.text(.5, .035, footer, ha="center", fontsize=10, color="#536573")
        fig.text(.5, .011, "Class colors: car = cyan | building = amber | traffic light = pink | sign = green", ha="center", fontsize=10, color="#536573")
        fig.subplots_adjust(left=.015, right=.985, top=.86, bottom=.085, wspace=.04, hspace=.22)
        destination = run / "figures" / f"{fid}_semantic_comparison.png"
        fig.savefig(destination, dpi=140, facecolor="white"); plt.close(fig)
        with Image.open(destination) as im:
            preview = im.convert("RGB"); preview.thumbnail((1800, 1300), Image.Resampling.LANCZOS)
            preview.save(destination.with_suffix(".jpg"), quality=90, subsampling=0)
        figures.append({"frame_id": fid, **{ext: destination.with_suffix('.'+ext).relative_to(run).as_posix() for ext in ("png", "jpg")},
                        **{ext+"_sha256": sha256(destination.with_suffix('.'+ext)) for ext in ("png", "jpg")}})
    return figures


def evaluate_semantic_demo(root, enhancement=None, sam=None):
    """Convert all 57 GT images; score only the two images with saved predictions."""
    from mutual.acdc_benchmark import (merge_instances as reference_merge,
        confusion_counts as reference_confusion, scores_from_confusion as reference_scores)
    root = Path(root).resolve()
    enhancement = enhancement or load_saved(root)
    sam = sam or load_saved_sam(root, enhancement)
    settings = read_json(root / CONFIG)
    if sam["status"] != "complete" or sam["baseline"]["prompts"] != settings["prompts"]:
        raise ValueError("Use the completed four-class SAM demo")
    if sam["baseline"]["mask_threshold"] != settings["binary_mask_threshold"]:
        raise ValueError("Saved binary masks use a different threshold; rerun inference for that change")
    if settings["branches"] != list(TITLES):
        raise ValueError("Unexpected branch set")
    pairs = {(p["frame_id"], p["branch"], p["category_id"]): p for p in sam["pairs"]}
    expected = {(f["id"], b, c) for f in sam["frames"] for b in settings["branches"] for c in NAMES}
    if set(pairs) != expected or len(sam["pairs"]) != 32:
        raise ValueError("Require all 32 unique prediction files")
    protected = {**sam["protected_sha256"], CONFIG: sha256(root / CONFIG)}
    for field in ("active_manifest", "review"):
        path = settings["self_collected"][field]; protected[path] = sha256(root / path)
    for path, digest in protected.items():
        if sha256(root / path) != digest:
            raise ValueError(f"Source/config/GT changed: {path}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run = root / "outputs/yun_tong/exposure_slot_semantic" / stamp
    for folder in ("targets", "predictions", "figures"):
        (run / folder).mkdir(parents=True)
    record = {"status": "running", "run_id": stamp, "source_run": run.relative_to(root).as_posix(),
              "sam_source_run": sam["source_run"], "sam_run_id": sam["run_id"],
              "sam_summary_sha256": sha256(root / sam["source_run"] / "summary.json"),
              "settings": settings, "settings_sha256": sha256(root / CONFIG), "environment": environment(),
              "new_model_calls": 0, "datasets": {}, "figures": [], "summary_rows": [], "per_class_rows": [],
              "protected_sha256": protected, "prediction_sha256": {},
              "implementation_sha256": {p: sha256(root / p) for p in ("evaluation/semantic.py", "evaluation/mask_ap.py",
                    "yun_tong/slot_semantic_demo.py", "mutual/acdc_benchmark.py")},
              "verification": {"existing_merger_pixel_matches": 0, "independent_confusion_checks": 0}}
    write_json(run / "summary.json", record)
    try:
        conversion = _convert_self_dataset(root, run, settings)
        record["gt_conversion"] = {k: v for k, v in conversion.items() if k != "rows"}
        for frame in sam["frames"]:
            fid = frame["id"]
            if fid == "self_collected":
                meta = sam["settings"]["ground_truth"][fid]
                audit = next(row for row in conversion["rows"] if row["file_name"] == meta["image_name"])
                if audit["source_image_sha256"] != frame["sha256"]:
                    raise ValueError("Self-collected frame differs from the frozen package")
                with Image.open(run / audit["semantic_gt_file"]) as im:
                    full = np.asarray(im)
                target, valid = project_labels(full, {c: c for c in NAMES}, range(6))
                info = {"scope": "One development frame; provisional literal-polygon evaluation; independent review pending",
                        "gt_conversion_audit": audit, "original_annotations_modified": False,
                        "reference_scope": settings["self_collected"]["reference_scope"]}
            else:
                meta = sam["settings"]["ground_truth"][fid]
                with Image.open(root / meta["file"]) as im:
                    full = np.asarray(im)
                with Image.open(root / meta["label_ids_file"]) as im:
                    label_ids = np.asarray(im)
                for category, train_id in meta["train_ids"].items():
                    np.testing.assert_array_equal(full == train_id, label_ids == meta["label_ids"][category])
                target, valid = project_labels(full, {int(k): v for k, v in settings["acdc"]["train_id_mapping"].items()}, range(19))
                info = {"scope": "One ACDC night/train frame; project classes only; not official benchmark",
                        "reference_scope": settings["acdc"]["reference_scope"]}
            if target.shape != (frame["height"], frame["width"]):
                raise ValueError("Semantic GT differs from the native image grid")
            target_file = run / "targets" / f"{fid}_four_class_gt.png"
            _save_labels(target_file, np.where(valid, target, 255).astype(np.uint8))
            info.update(target_file=target_file.relative_to(run).as_posix(), target_sha256=sha256(target_file),
                        valid_pixels=int(valid.sum()), ignored_pixels=int((~valid).sum()),
                        GT_pixels={name: int((valid & (target == c)).sum()) for c, name in NAMES.items()}, results={})
            record["datasets"][fid] = info
            for branch in settings["branches"]:
                prediction = np.zeros(target.shape, np.uint8)
                reference = prediction.copy()
                best = np.full(target.shape, -np.inf, np.float32)
                reference_best = best.copy()
                accepted = {}
                for category in NAMES:
                    pair = pairs[(fid, branch, category)]
                    path = root / sam["source_run"] / pair["mask_file"]
                    if sha256(path) != pair["mask_sha256"]:
                        raise ValueError("Raw prediction file changed")
                    record["prediction_sha256"][path.relative_to(root).as_posix()] = pair["mask_sha256"]
                    with np.load(path, allow_pickle=False) as data:
                        scores = data["scores"]
                        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                            raise ValueError("Invalid raw confidence scores")
                        if not np.all(data["category_ids"] == category):
                            raise ValueError("Mask class metadata differs from prompt")
                        masks = data["masks"]
                        if masks.shape != (pair["candidate_count"], *target.shape) or masks.dtype != bool:
                            raise ValueError("Raw masks differ from the native grid")
                        keep = scores >= settings["accepted_instance_score_threshold"]
                        selected, selected_scores = masks[keep], scores[keep]
                        del masks
                    accepted[NAMES[category]] = int(keep.sum())
                    merge_predictions(prediction, best, selected, selected_scores, category,
                                      settings["accepted_instance_score_threshold"])
                    reference_merge(reference, reference_best, selected, selected_scores, category,
                                    settings["accepted_instance_score_threshold"])
                    del selected, selected_scores
                np.testing.assert_array_equal(prediction, reference)
                record["verification"]["existing_merger_pixel_matches"] += 1
                counts = confusion_counts(prediction, target, valid, len(NAMES))
                np.testing.assert_array_equal(counts, reference_confusion(prediction, target, valid))
                result = scores_from_confusion(counts, NAMES)
                old = reference_scores(counts)
                assert result["mIoU"] == old["mIoU"]
                for category, name in NAMES.items():
                    row = result["per_class"][name]
                    truth, predicted = target == category, prediction == category
                    assert row["TP"] == int((valid & truth & predicted).sum())
                    assert row["FP"] == int((valid & ~truth & predicted).sum())
                    assert row["FN"] == int((valid & truth & ~predicted).sum())
                    assert row["IoU"] == old["per_class"][name]["IoU"]
                record["verification"]["independent_confusion_checks"] += 1
                destination = run / "predictions" / f"{fid}__{branch}.png"
                _save_labels(destination, prediction)
                result.update(prediction_file=destination.relative_to(run).as_posix(), prediction_sha256=sha256(destination),
                              accepted_masks_diagnostic=accepted)
                info["results"][branch] = result
                baseline = info["results"]["original"]["mIoU"]
                record["summary_rows"].append({"dataset": fid, "images": 1, "branch": branch,
                    "mIoU_percent": result["mIoU"]*100, "delta_vs_original_pp": (result["mIoU"]-baseline)*100,
                    "classes_with_union": result["classes_with_union"],
                    **{name+"_IoU_percent": row["IoU"]*100 if row["IoU"] is not None else None for name, row in result["per_class"].items()},
                    "valid_pixels": info["valid_pixels"], "ignored_pixels": info["ignored_pixels"]})
                for name, row in result["per_class"].items():
                    record["per_class_rows"].append({"dataset": fid, "branch": branch, "class": name, **row})
                print(f"{fid} / {branch}: mIoU {result['mIoU']*100:.2f}% | {result['classes_with_union']} classes", flush=True)
                write_json(run / "summary.json", record)
        for path, digest in protected.items():
            if sha256(root / path) != digest:
                raise ValueError(f"Protected source was modified: {path}")
        record["figures"] = _render(root, run, record, sam)
        record["status"] = "complete"
        record["verification"].update(protected_files_unchanged=True, converted_gt_images=57, scored_images=2,
                                     verified_prediction_files=len(record["prediction_sha256"]), new_model_calls=0)
        write_json(run / "summary.json", record)
        _csv(run / "summary.csv", record["summary_rows"])
        _csv(run / "per_class.csv", record["per_class_rows"])
        export = root / SEMANTIC_EXPORT
        for folder in ("figures", "targets", "predictions"):
            (export / folder).mkdir(parents=True, exist_ok=True)
        for name in ("summary.json", "summary.csv", "per_class.csv", "gt_conversion.json", "gt_conversion.csv"):
            shutil.copyfile(run / name, export / name)
        for info in record["datasets"].values():
            shutil.copyfile(run / info["target_file"], export / info["target_file"])
            for result in info["results"].values():
                shutil.copyfile(run / result["prediction_file"], export / result["prediction_file"])
        for figure in record["figures"]:
            for ext in ("png", "jpg"):
                shutil.copyfile(run / figure[ext], export / figure[ext])
        print("Verified: 57 derived GT maps, 2 scored images, 8 branch results, 0 new model calls.", flush=True)
        return record
    except Exception as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        write_json(run / "summary.json", record)
        raise


def load_saved_semantic(root, sam):
    root = Path(root)
    export = root / SEMANTIC_EXPORT
    record = read_json(export / "summary.json")
    if record["status"] != "complete" or record["sam_run_id"] != sam["run_id"]:
        raise ValueError("Saved semantic metrics belong to a different/incomplete SAM run")
    if record["settings_sha256"] != sha256(root / CONFIG):
        raise ValueError("Semantic scoring configuration changed; recompute metrics")
    for relative, digest in record["implementation_sha256"].items():
        if sha256(root / relative) != digest:
            raise ValueError("Semantic scoring code changed; recompute metrics")
    for info in record["datasets"].values():
        if sha256(export / info["target_file"]) != info["target_sha256"]:
            raise ValueError("Saved semantic target changed")
        for result in info["results"].values():
            if sha256(export / result["prediction_file"]) != result["prediction_sha256"]:
                raise ValueError("Saved semantic prediction changed")
    for figure in record["figures"]:
        for ext in ("png", "jpg"):
            if sha256(export / figure[ext]) != figure[ext+"_sha256"]:
                raise ValueError("Saved semantic comparison changed")
    return record


if __name__ == "__main__":
    evaluate_semantic_demo(Path(__file__).resolve().parents[1])
