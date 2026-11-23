"""Prepare reviewable image batches; reject unreviewed or mixed-split data."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import shutil
import zipfile

from sam3_baseline.common import sha256
from sam3_baseline.media import load_frames
from sam3_baseline.categories import ANNOTATION_SCHEMAS, CATEGORIES, LABEL_SCHEMA

ROOT = Path(__file__).resolve().parents[1]


class PilotError(ValueError):
    """The batch cannot safely be treated as a reviewed annotation dataset."""


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def relative_path(root, value):
    if Path(value).is_absolute():
        raise PilotError("Registry paths must be relative to the repository")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise PilotError("Path leaves the repository")
    return path


def load_registry(root=ROOT, registry="data/splits/sessions.json", require_files=True):
    root = Path(root).resolve()
    data = read_json(relative_path(root, registry))
    if data.get("schema_version") != 1 or not isinstance(data.get("clips"), list):
        raise PilotError("Invalid session registry")
    identifiers, sessions, source_splits = set(), {}, {}
    entries = []
    for entry in data["clips"]:
        clip_id, session_id = entry.get("clip_id", ""), entry.get("session_id", "")
        if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", v) for v in [clip_id, session_id]):
            raise PilotError("Use letters, digits, hyphens or underscores for IDs")
        if clip_id in identifiers:
            raise PilotError(f"Duplicate clip ID: {clip_id}")
        identifiers.add(clip_id)
        split, scene = entry.get("split"), entry.get("scene_type")
        if split not in {"development", "test", "demo"}:
            raise PilotError(f"Unknown split for {clip_id}")
        if scene not in {"road_windshield", "helicopter_demo"}:
            raise PilotError(f"Unknown scene type for {clip_id}")
        if scene == "helicopter_demo" and split != "demo":
            raise PilotError("Helicopter footage must remain in the demo split")
        signature = (split, scene)
        if session_id in sessions and sessions[session_id] != signature:
            raise PilotError(f"Recording session crosses splits/scenes: {session_id}")
        sessions[session_id] = signature
        prepared = relative_path(root, entry["prepared_dir"])
        if not (prepared / "manifest.json").is_file() and not require_files:
            entries.append({**entry, "manifest": None, "prepared_path": prepared})
            continue
        manifest = load_frames(prepared)
        if entry["split"] != manifest.get("split", entry["split"]):
            raise PilotError(f"Registry and prepared manifest disagree on split: {clip_id}")
        if entry.get("input_group", manifest.get("input_group")) != manifest.get("input_group"):
            raise PilotError(f"Registry and prepared manifest disagree on input group: {clip_id}")
        source_hash = manifest["source_sha256"]
        if source_hash in source_splits and source_splits[source_hash] != (session_id, split, scene):
            raise PilotError("The same source video was registered under different sessions/splits/scenes")
        source_splits[source_hash] = (session_id, split, scene)
        entries.append({**entry, "manifest": manifest, "prepared_path": prepared})
    return entries


def prepare_batch(root, clip_ids, output, count=5, allow_demo=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise PilotError("Count must be a positive integer")
    if not clip_ids or len(clip_ids) != len(set(clip_ids)):
        raise PilotError("Choose distinct registered clip IDs")
    registry = {entry["clip_id"]: entry for entry in load_registry(root, require_files=False)}
    if set(clip_ids) - set(registry):
        raise PilotError("Unknown clip ID; register the prepared clip first")
    selected = [registry[key] for key in clip_ids]
    if any(entry["manifest"] is None for entry in selected):
        raise PilotError("Selected clip frames are not present locally; prepare them from the original recording first")
    input_groups = {entry["manifest"].get("input_group", "unknown") for entry in selected}
    if len(input_groups) != 1:
        raise PilotError("Keep HDR-derived and native-SDR data in separate annotation batches")
    if any(entry["split"] == "test" for entry in selected):
        raise PilotError("This pilot tool only prepares development data; leave test sessions held out")
    kinds = {(entry["split"], entry["scene_type"]) for entry in selected}
    if len(kinds) != 1:
        raise PilotError("Do not mix demo and development footage in one batch")
    split, scene = next(iter(kinds))
    practice = split == "demo"
    if practice and not allow_demo:
        raise PilotError("Demo footage requires --allow-demo and is not a road benchmark")
    pool = [(entry, row) for entry in selected for row in entry["manifest"]["frames"]]
    if count > len(pool):
        raise PilotError(f"Requested {count} images but only {len(pool)} are available")
    indices = [0] if count == 1 else [round(i*(len(pool)-1)/(count-1)) for i in range(count)]
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    images = []
    for i, index in enumerate(indices, 1):
        entry, row = pool[index]
        filename = f'{entry["clip_id"]}__{row["frame_index"]:06d}.png'
        source = entry["prepared_path"] / row["file"]
        shutil.copyfile(source, output / "images" / filename)
        images.append({"id": i, "file_name": filename, "width": row["width"], "height": row["height"],
                       "sha256": row["sha256"], "prepared_frame_index": row["frame_index"],
                       "source_time_seconds": row["source_sample_time_seconds"],
                       "source_file_name": entry["manifest"].get("source_file_name"),
                       "clip_id": entry["clip_id"], "session_id": entry["session_id"],
                       "source_sha256": entry["manifest"]["source_sha256"],
                       "input_group": entry["manifest"].get("input_group", "unknown"),
                       "working_color": entry["manifest"].get("working_color"),
                       "color_conversion": entry["manifest"].get("conversion", {})})
    task = {"schema_version": 1, "label_schema": LABEL_SCHEMA,
            "kind": "format_practice" if practice else "road_development_pilot",
            "split": split, "scene_type": scene, "input_group": next(iter(input_groups)),
            "selection": "uniform candidates from the selected prepared clips; human representativeness review required",
            "images": images, "categories": CATEGORIES,
            "contains_ground_truth": False, "metrics": None}
    write_json(output / "task.json", task)
    write_json(output / "review.json", {"schema_version": 1, "images": [
        {"file_name": row["file_name"], "status": "pending", "reviewed_by": "", "notes": ""}
        for row in images]})
    # Names only; annotate with polygons and export COCO instances in the UI.
    write_json(output / "cvat_labels.json", [{"name": c["name"], "attributes": []} for c in CATEGORIES])
    with zipfile.ZipFile(output / "images.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for row in images:
            archive.write(output / "images" / row["file_name"], row["file_name"])
    (output / "README.txt").write_text(
        f'Batch kind: {task["kind"]}\n'
        "No ground truth has been created. All images are pending human review.\n"
        "Import images.zip in the annotation tool, configure car/building/traffic light/sign, and draw instance polygons.\n"
        "Export COCO instances JSON as annotations.coco.json. Update review.json for each image.\n"
        "Statuses: pending / annotated / empty / needs_review. Fill reviewed_by after checking the image.\n"
        "This pilot checks polygons only. RLE/crowd/ignore require later decoder and scoring support.\n"
        "A reviewed practice batch is still not road benchmark data.\n")
    return task


def check_annotation_structure(batch_dir, annotations_path):
    """Inspect COCO polygon structure without asserting human review or GT readiness."""
    batch_dir = Path(batch_dir)
    task = read_json(batch_dir / "task.json")
    task_categories = ANNOTATION_SCHEMAS.get(task.get("label_schema"))
    if task_categories is None or task.get("categories") != task_categories:
        raise PilotError("Batch uses an old/different label schema; review its labels before migration")
    coco = read_json(annotations_path)
    if not isinstance(coco, dict) or any(not isinstance(coco.get(key), list)
                                        for key in ("images", "categories", "annotations")):
        raise PilotError("COCO export must contain images, categories and annotations lists")
    expected = {row["file_name"]: row for row in task["images"]}
    if len(expected) != len(task["images"]):
        raise PilotError("Duplicate images in task")
    for filename, row in expected.items():
        if Path(filename).name != filename or sha256(batch_dir / "images" / filename) != row["sha256"]:
            raise PilotError(f"Batch image missing or changed: {filename}")
    categories = coco.get("categories", [])
    cat_by_id = {row["id"]: row["name"] for row in categories}
    if len(cat_by_id) != len(categories) or sorted(cat_by_id.values()) != sorted(c["name"] for c in task_categories):
        raise PilotError("COCO categories must be exactly " + ", ".join(c["name"] for c in task_categories))
    images = coco.get("images", [])
    image_by_id = {row["id"]: row for row in images}
    names = [row["file_name"] for row in images]
    if len(image_by_id) != len(images) or len(set(names)) != len(names) or set(names) != set(expected):
        raise PilotError("COCO image IDs/names must uniquely cover the whole batch")
    for image in images:
        row = expected[image["file_name"]]
        if (image["width"], image["height"]) != (row["width"], row["height"]):
            raise PilotError("Annotation/image dimensions differ")
    counts = {name: 0 for name in expected}
    category_counts = {c["name"]: 0 for c in task_categories}
    seen_ids = set()
    for annotation in coco.get("annotations", []):
        identifier = annotation.get("id")
        if identifier is None or identifier in seen_ids:
            raise PilotError("Annotation IDs must be present and unique")
        seen_ids.add(identifier)
        if annotation.get("image_id") not in image_by_id or annotation.get("category_id") not in cat_by_id:
            raise PilotError("Annotation refers to an unknown image/category")
        if "score" in annotation:
            raise PilotError("Prediction scores are not accepted as ground-truth annotations")
        if annotation.get("iscrowd", 0) or annotation.get("ignore", 0):
            raise PilotError("Crowd/ignore annotations need a separate agreed policy and evaluator")
        image = image_by_id[annotation["image_id"]]
        polygons = annotation.get("segmentation")
        if not isinstance(polygons, list) or not polygons:
            raise PilotError(f"Annotation {identifier} ({image['file_name']}) requires polygon masks, not boxes-only or RLE")
        for polygon in polygons:
            if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
                raise PilotError("A polygon needs at least three xy vertices")
            if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in polygon):
                raise PilotError("Invalid polygon coordinate")
            xs, ys = polygon[::2], polygon[1::2]
            if any(not 0 <= x <= image["width"] for x in xs) or any(not 0 <= y <= image["height"] for y in ys):
                raise PilotError("Polygon is outside the image grid")
            area = abs(sum(xs[i]*ys[(i+1)%len(xs)] - xs[(i+1)%len(xs)]*ys[i] for i in range(len(xs))))/2
            if area <= 0:
                raise PilotError("Polygon has zero area")
        name = image["file_name"]
        counts[name] += 1
        category_counts[cat_by_id[annotation["category_id"]]] += 1
    return {"status": "polygon_format_passed_review_required", "kind": task["kind"],
            "images": len(expected), "instances": sum(counts.values()),
            "image_counts": counts, "category_counts": category_counts,
            "human_review_checked": False, "scoring_implemented": False, "metrics": None,
            "note": "Format only; does not establish annotation completeness, correct boundaries or reviewed GT."}


def check_annotations(batch_dir, annotations_path, review_path=None):
    """Require valid polygons AND explicit human review; do not calculate AP."""
    result = check_annotation_structure(batch_dir, annotations_path)
    review = read_json(review_path or Path(batch_dir) / "review.json")
    reviews = review.get("images", [])
    states = {row["file_name"]: row for row in reviews}
    if len(states) != len(reviews) or set(states) != set(result["image_counts"]):
        raise PilotError("Review inventory must exactly match the task images")
    for name, entry in states.items():
        if entry.get("status") not in {"annotated", "empty"} or not entry.get("reviewed_by", "").strip():
            raise PilotError(f"Human review incomplete: {name}")
    for name, count in result["image_counts"].items():
        expected_status = "annotated" if count else "empty"
        if states[name]["status"] != expected_status:
            raise PilotError(f"Review status disagrees with exported instances: {name}")
    return {**result, "status": "polygon_format_and_review_passed",
            "reviewed_images": result["images"], "human_review_checked": True,
            "note": "Structural checks do not establish correct object labels/boundaries; retain human cross-review."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inventory")
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--clip-id", action="append", required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--count", type=int, default=5)
    prepare.add_argument("--allow-demo", action="store_true")
    check = commands.add_parser("check")
    check.add_argument("--batch", type=Path, required=True)
    check.add_argument("--annotations", type=Path, required=True)
    check.add_argument("--review", type=Path)
    inspect = commands.add_parser("inspect", help="Check format only; never assert reviewed ground truth")
    inspect.add_argument("--batch", type=Path, required=True)
    inspect.add_argument("--annotations", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "inventory":
            entries = load_registry(require_files=False)
            result = [{k: entry[k] for k in ["clip_id", "session_id", "scene_type", "split", "prepared_dir"]}
                      | {"frames": entry["manifest"]["frame_count"] if entry["manifest"] else None,
                         "local_frames_available": entry["manifest"] is not None} for entry in entries]
        elif args.command == "prepare":
            task = prepare_batch(ROOT, args.clip_id, args.output, args.count, args.allow_demo)
            result = {"output": str(args.output), "kind": task["kind"], "images": len(task["images"]),
                      "contains_ground_truth": False, "next": "Human annotation and review"}
        elif args.command == "inspect":
            result = check_annotation_structure(args.batch, args.annotations)
        else:
            result = check_annotations(args.batch, args.annotations, args.review)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (PilotError, FileNotFoundError, FileExistsError, KeyError) as exc:
        parser.exit(2, f"M1 preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
