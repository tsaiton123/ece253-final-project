"""Build or verify a portable annotated dataset release (Python standard library only)."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import tempfile
import zipfile

PROMPTS = ["car", "building", "traffic light", "sign", "tree"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local_path(root, relative):
    p = PurePosixPath(relative)
    require(not p.is_absolute() and p.parts and all(v not in {".", ".."} for v in p.parts)
            and "\\" not in relative, f"Invalid relative path: {relative}")
    result = root.joinpath(*p.parts)
    require(result.resolve().is_relative_to(root.resolve()), f"Path leaves dataset: {relative}")
    return result


def verify(dataset):
    """Check exact membership, content hashes, PNG grids and COCO polygon structure."""
    dataset = Path(dataset).resolve()
    require(not any(p.is_symlink() for p in dataset.rglob("*")), "Release must not contain symbolic links")
    checks = read(dataset / "checksums.json")
    files = checks["files"]
    actual = {p.relative_to(dataset).as_posix() for p in dataset.rglob("*") if p.is_file()}
    require(actual == set(files) | {"checksums.json"}, "File inventory differs from checksums.json")
    for name, expected in files.items():
        p = local_path(dataset, name)
        require(p.stat().st_size == expected["bytes"] and sha(p) == expected["sha256"], f"Checksum mismatch: {name}")
    manifest = read(dataset / "dataset.json")
    coco = read(local_path(dataset, manifest["annotations"]))
    task = read(dataset / "task.json")
    review = read(dataset / "review.json")
    require(sha(dataset / manifest["annotations"]) == manifest["annotation_sha256"], "Annotation binding differs")
    require(manifest["prompts"] == PROMPTS, "Unexpected prompt order")
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    require(len(coco["categories"]) == 5 and categories == dict(enumerate(PROMPTS, 1)), "Unexpected COCO categories")
    require(task["categories"] == [{"id": k, "name": v} for k, v in categories.items()], "Task categories differ")
    rows = task["images"]
    names = [r["file_name"] for r in rows]
    expected = {r["file_name"]: r for r in rows}
    require(len(rows) == len(expected) == manifest["image_count"], "Duplicate/missing task images")
    images = {im["id"]: im for im in coco["images"]}
    require(len(images) == len(coco["images"]) == len(rows), "Duplicate/missing COCO images")
    require(sorted((r["id"], r["file_name"]) for r in rows) ==
            sorted((r["id"], r["file_name"]) for r in coco["images"]), "Task/COCO image IDs or filenames differ")
    require(len(review["images"]) == len(names) and
            {r["file_name"] for r in review["images"]} == set(names), "Review inventory differs")
    require(review["annotation_sha256"] == manifest["annotation_sha256"], "Review annotation binding differs")
    require({p.name for p in (dataset / "images").iterdir()} == set(names), "Image directory membership differs")
    for im in images.values():
        name = im["file_name"]
        require(PurePosixPath(name).name == name, "Image filename must be a basename")
        row = expected[name]
        path = local_path(dataset, "images/" + name)
        require(sha(path) == row["sha256"], f"Source image hash differs: {name}")
        with path.open("rb") as stream:
            header = stream.read(24)
        require(header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR", f"Not a PNG: {name}")
        size = struct.unpack(">II", header[16:24])
        require(size == (im["width"], im["height"]) == (row["width"], row["height"]), f"Image grid differs: {name}")
    seen, counts = set(), Counter()
    for a in coco["annotations"]:
        require(a["id"] not in seen, "Duplicate annotation ID")
        seen.add(a["id"])
        require(a["image_id"] in images and a["category_id"] in categories, "Unknown image/category reference")
        require(not a.get("iscrowd", 0) and not a.get("ignore", 0) and "score" not in a, "Unsupported annotation flags")
        im = images[a["image_id"]]
        polygons = a.get("segmentation")
        require(isinstance(polygons, list) and polygons, "Polygon segmentation required")
        for p in polygons:
            require(isinstance(p, list) and len(p) >= 6 and len(p) % 2 == 0, "Invalid polygon length")
            require(all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in p), "Invalid coordinate")
            xs, ys = p[::2], p[1::2]
            require(all(0 <= x <= im["width"] for x in xs) and all(0 <= y <= im["height"] for y in ys), "Polygon outside image")
            require(abs(sum(xs[i] * ys[(i+1) % len(xs)] - xs[(i+1) % len(xs)] * ys[i]
                            for i in range(len(xs)))) > 0, "Zero-area polygon")
        counts[categories[a["category_id"]]] += 1
    require(len(seen) == manifest["annotation_count"], "Annotation count differs")
    require(dict(counts) == manifest["category_counts"], "Category counts differ")
    require(dict(Counter(r["scene_type"] for r in rows)) == manifest["scene_counts"], "Scene counts differ")
    return {"status": "verified", "release": manifest["release_id"], "images": len(rows),
            "annotations": len(seen), "categories": dict(counts), "scene_counts": manifest["scene_counts"],
            "symbolic_links": 0, "human_review_status": manifest["human_review_status"],
            "note": "Integrity and polygon structure only; this does not approve semantic annotation quality."}


def build(root, output, version="v1"):
    """Materialize the active selection and export an immutable, self-contained ZIP."""
    root, output = Path(root).resolve(), Path(output).resolve()
    require(re.fullmatch(r"v[1-9][0-9]*", version), "Use a release version such as v1 or v2")
    source_path = root / "data/road_v1/active_dataset.json"
    source = read(source_path)
    task_path = local_path(root, source["task"])
    require(sha(task_path) == source["task_sha256"], "Active task changed; update its manifest first")
    ann_path = local_path(root, source["annotations"])
    require(sha(ann_path) == source["annotation_sha256"], "Annotations changed; create a new dataset revision first")
    task = read(task_path)
    require(source["active_image_count"] == len(task["images"]) == 57, "Expected the finalized 57-image selection")
    require({r["file_name"]: r["sha256"] for r in source["images"]} ==
            {r["file_name"]: r["sha256"] for r in task["images"]}, "Active manifest/task membership differs")
    release_id = f"self_collected57_{version}"
    archive_path = output / (release_id + ".zip")
    receipt_path = output / (release_id + ".release.json")
    require(not archive_path.exists() and not receipt_path.exists(), "Release exists; choose a new version or output directory")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dataset_release_", dir=output) as temporary:
        release = Path(temporary) / release_id
        (release / "images").mkdir(parents=True)
        (release / "provenance").mkdir()
        for row in task["images"]:
            name = row["file_name"]
            require(Path(name).name == name, "Invalid source filename")
            p = local_path(root, source["image_directory"] + "/" + name)
            require(sha(p) == row["sha256"], f"Source image changed: {name}")
            shutil.copyfile(p, release / "images" / name)
        shutil.copyfile(ann_path, release / "annotations.coco.json")
        review = read(local_path(root, source["review"]))
        review["selection_decision"] = "selection_decision.json"
        write(release / "review.json", review)
        shutil.copyfile(local_path(root, source["selection_decision"]), release / "selection_decision.json")
        shutil.copyfile(source_path, release / "provenance/source_active_dataset.json")
        shutil.copyfile(task_path, release / "provenance/source_task.json")
        shutil.copyfile(task_path.parent / "cvat_labels.json", release / "cvat_labels.json")
        shutil.copyfile(ann_path.parent / "per_image_counts.csv", release / "per_image_counts.csv")
        shutil.copyfile(ann_path.parent / "preview_overview.png", release / "preview_overview.png")
        shutil.copyfile(Path(__file__), release / "dataset_package.py")
        shutil.copyfile(root / "mutual/DATA_SHARING_PIPELINE.md", release / "README.md")
        task.update(parent_batch="provenance/source_task.json", annotations="annotations.coco.json",
                    selection_decision="selection_decision.json", images_directory="images", release_id=release_id)
        write(release / "task.json", task)
        coco = read(ann_path)
        cat = {c["id"]: c["name"] for c in coco["categories"]}
        manifest = {"format_version": 1, "release_id": release_id, "dataset_id": source["dataset_id"],
                    "created_at_utc": datetime.now(timezone.utc).isoformat(), "label_schema": source["label_schema"],
                    "prompts": source["prompts"], "image_count": len(task["images"]),
                    "annotation_count": len(coco["annotations"]), "annotations": "annotations.coco.json",
                    "annotation_sha256": source["annotation_sha256"], "images": "images", "task": "task.json",
                    "scene_counts": source["scene_counts"],
                    "category_counts": dict(Counter(cat[a["category_id"]] for a in coco["annotations"])),
                    "membership_status": source["status"], "tree_completeness": source["tree_completeness"],
                    "human_review_status": "Tree completeness confirmed by user; independent full semantic review is not recorded.",
                    "source_manifest_sha256": sha(source_path), "excluded_images": source["excluded_images"],
                    "usage": "Team Helicopter project dataset; keep the Drive release restricted to project collaborators."}
        write(release / "dataset.json", manifest)
        write(release / "checksums.json", {"algorithm": "sha256", "files": {
            p.relative_to(release).as_posix(): {"bytes": p.stat().st_size, "sha256": sha(p)}
            for p in sorted(release.rglob("*")) if p.is_file()}})
        result = verify(release)
        with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for p in sorted(release.rglob("*")):
                if p.is_file():
                    archive.write(p, p.relative_to(Path(temporary)).as_posix())
    receipt = {**result, "archive": archive_path.name, "archive_bytes": archive_path.stat().st_size,
               "archive_sha256": sha(archive_path), "annotation_sha256": source["annotation_sha256"],
               "source_manifest_sha256": sha(source_path)}
    write(receipt_path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    v = subs.add_parser("verify")
    v.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent)
    b = subs.add_parser("build")
    b.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--version", default="v1")
    args = parser.parse_args()
    try:
        result = verify(args.dataset) if args.command == "verify" else build(args.root, args.output, args.version)
        print(json.dumps(result, indent=2))
    except (ValueError, KeyError, OSError, TypeError, struct.error) as exc:
        parser.exit(2, f"Dataset package failed: {exc}\n")


if __name__ == "__main__":
    main()
