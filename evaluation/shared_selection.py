"""Export a common candidate pool, then freeze shared selections into a CVAT image task.

Drive is only the collaboration surface: this tool reads downloaded/offline files.
It never invents annotations, changes the selections, or resamples selected images.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

from PIL import Image

from evaluation.pilot import ROOT, PilotError, load_registry, read_json, write_json
from sam3_baseline.categories import CATEGORIES, LABEL_SCHEMA
from sam3_baseline.common import BaselineError, sha256


def checked_image(path, row):
    if sha256(path) != row["sha256"]:
        raise PilotError(f"Image changed or download incomplete: {path.name}")
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (row["width"], row["height"]):
            raise PilotError(f"Expected unchanged RGB PNG on the recorded grid: {path.name}")
        image.load()


def base_task(kind, group):
    return {"schema_version": 1, "label_schema": LABEL_SCHEMA, "categories": CATEGORIES,
            "annotation_protocol_version": "0.4", "kind": kind, "split": "development",
            "scene_type": "road_windshield", "input_group": group,
            "contains_ground_truth": False, "metrics": None}


def new_stage(output):
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new version; output exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent)


def publish(stage, output):
    # Reserve the destination without overwriting an existing batch.
    output = Path(output)
    output.mkdir(exist_ok=False)
    try:
        for item in Path(stage).iterdir():
            item.rename(output / item.name)
    except Exception:
        shutil.rmtree(output)
        raise


def make_candidates(root, clip_ids, output, include_demo=False):
    if not clip_ids or len(set(clip_ids)) != len(clip_ids):
        raise PilotError("Choose distinct registered clip IDs")
    registry = {r["clip_id"]: r for r in load_registry(root, require_files=False)}
    if set(clip_ids) - set(registry):
        raise PilotError("Unknown clip ID; register prepared clips in data/splits/sessions.json")
    clips = [registry[key] for key in sorted(clip_ids)]
    if any(c["manifest"] is None for c in clips):
        raise PilotError("Prepare every selected clip locally first")
    allowed = {("development", "road_windshield")}
    if include_demo:
        allowed.add(("demo", "helicopter_demo"))
    if any((c["split"], c["scene_type"]) not in allowed for c in clips):
        raise PilotError("Use road development clips; explicitly pass --include-demo to include helicopter footage")
    groups = {c["manifest"].get("input_group") for c in clips}
    if len(groups) != 1 or not groups <= {"hdr_derived", "native_sdr"}:
        raise PilotError("Prepare HDR-derived and native-SDR candidate pools separately")
    task = base_task("road_candidate_pool", next(iter(groups)))
    splits = {c["split"] for c in clips}
    scenes = {c["scene_type"] for c in clips}
    task.update(split=next(iter(splits)) if len(splits) == 1 else "mixed",
                scene_type=next(iter(scenes)) if len(scenes) == 1 else "mixed",
                includes_demo="demo" in splits)
    task.update(selection="All frames from the listed prepared clips; no automatic selection", images=[])
    with new_stage(output) as temp:
        stage = Path(temp)
        (stage / "images").mkdir()
        for clip in clips:
            manifest = clip["manifest"]
            for frame in manifest["frames"]:
                name = f'{clip["clip_id"]}__{frame["frame_index"]:06d}.png'
                if (stage / "images" / name).exists():
                    raise PilotError(f"Duplicate frame index in clip: {name}")
                row = {"id": len(task["images"]) + 1, "file_name": name,
                       "width": frame["width"], "height": frame["height"], "sha256": frame["sha256"],
                       "clip_id": clip["clip_id"], "session_id": clip["session_id"],
                       "split": clip["split"], "scene_type": clip["scene_type"],
                       "prepared_frame_index": frame["frame_index"],
                       "source_time_seconds": frame["source_sample_time_seconds"],
                       "source_file_name": manifest["source_file_name"],
                       "source_sha256": manifest["source_sha256"], "input_group": task["input_group"],
                       "working_color": manifest["working_color"],
                       "color_conversion": manifest["conversion"],
                       "timestamp_semantics": manifest["timestamp_semantics"]}
                shutil.copyfile(clip["prepared_path"] / frame["file"], stage / "images" / name)
                checked_image(stage / "images" / name, row)
                task["images"].append(row)
        write_json(stage / "task.json", task)
        (stage / "README.txt").write_text(
            "Shared candidate pool: do not modify images/ or task.json.\n"
            "Gary reports the full file names of selected frames; Yun-Tong copies the original PNGs into\n"
            "frames/selected/<selector>/, keeping the original file names.\n"
            "Do not move, screenshot, re-save, or apply exposure/reflection processing to the originals.\n"
            "A frame selected by both members is merged when packaging.\n"
            "Target: about 50 frames across the six videos. Candidates are not a selection and have no annotations.\n",
            encoding="utf-8")
        publish(stage, output)
    return {"candidate_images": len(task["images"]), "source_videos": len({r["source_sha256"] for r in task["images"]})}


def load_catalog(catalog):
    catalog = Path(catalog)
    task = read_json(catalog / "task.json")
    if (task.get("kind") != "road_candidate_pool" or task.get("label_schema") != LABEL_SCHEMA
            or task.get("categories") != CATEGORIES
            or task.get("input_group") not in {"hdr_derived", "native_sdr"}):
        raise PilotError("Expected a candidate pool generated by this workflow")
    by_name, by_hash, sources, sessions = {}, defaultdict(list), {}, {}
    splits, scenes = set(), set()
    for row in task["images"]:
        name = row["file_name"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*\.png", name) or name in by_name:
            raise PilotError("Candidate filenames must be unique and portable")
        if row["input_group"] != task["input_group"]:
            raise PilotError("Candidate input groups disagree")
        source, session = row["source_sha256"], row["session_id"]
        split, scene = row.get("split", task.get("split")), row.get("scene_type", task.get("scene_type"))
        if (split, scene) not in {("development", "road_windshield"), ("demo", "helicopter_demo")}:
            raise PilotError("Candidate source split/scene is unsupported")
        if source in sources and sources[source] != (session, split, scene):
            raise PilotError("The same source video has different sessions/splits/scenes")
        if session in sessions and sessions[session] != (split, scene):
            raise PilotError("The same session crosses splits/scenes")
        sources[source] = (session, split, scene)
        sessions[session] = (split, scene)
        splits.add(split)
        scenes.add(scene)
        row = {**row, "split": split, "scene_type": scene}
        checked_image(catalog / "images" / name, row)
        by_name[name] = row
        by_hash[row["sha256"]].append(row)
    if not by_name:
        raise PilotError("Empty candidate pool")
    if (task.get("split") != (next(iter(splits)) if len(splits) == 1 else "mixed")
            or task.get("scene_type") != (next(iter(scenes)) if len(scenes) == 1 else "mixed")
            or ("demo" in splits and task.get("includes_demo") is not True)):
        raise PilotError("Candidate pool summary disagrees with its source groups")
    return task, by_name, by_hash


def selected_files(selected):
    selected = Path(selected).resolve(strict=True)
    files = []
    for path in sorted(selected.rglob("*")):
        relative = path.relative_to(selected)
        if any(part.startswith(".") or part == "__MACOSX" for part in relative.parts):
            continue
        if path.is_symlink():
            raise PilotError(f"Download actual images, not nested shortcuts: {relative}")
        if path.is_dir():
            continue
        if path.suffix.lower() != ".png":
            raise PilotError(f"Selected folders must contain PNGs only: {relative}")
        if len(relative.parts) < 2:
            raise PilotError("Place each person's images in selected/<picker>/")
        files.append((relative.as_posix(), sha256(path)))
    if not files:
        raise PilotError("No selected PNGs found")
    return files


def inspect_selection(catalog, selected):
    catalog, selected = Path(catalog), Path(selected)
    catalog_hash = sha256(catalog / "task.json")
    task, by_name, by_hash = load_catalog(catalog)
    snapshot = selected_files(selected)
    merged = {}
    for relative, digest in snapshot:
        name = Path(relative).name
        if name in by_name:
            row = by_name[name]
            if row["sha256"] != digest:
                raise PilotError(f"Selected image was edited or has a conflicting name: {relative}")
        else:
            matches = by_hash.get(digest, [])
            if len(matches) != 1:
                raise PilotError(f"Unknown or ambiguous renamed image; restore its original filename: {relative}")
            row = matches[0]
        # Same candidate selected by multiple people counts once; do not silently
        # discard distinct source times just because their pixels are identical.
        entry = merged.setdefault(row["file_name"], {"row": row, "picks": []})
        entry["picks"].append({"picker": Path(relative).parts[0], "selected_file": relative})
    images = []
    for name, entry in sorted(merged.items()):
        images.append({**entry["row"], "id": len(images) + 1,
                       "selected_by": sorted({p["picker"] for p in entry["picks"]}),
                       "selection_uploads": entry["picks"]})
    identical = defaultdict(list)
    for row in images:
        identical[row["sha256"]].append(row["file_name"])
    repeated = [names for names in identical.values() if len(names) > 1]
    report = {"uploaded_files": len(snapshot), "unique_frames": len(images),
              "duplicate_selections_merged": len(snapshot) - len(images),
              "source_videos": len({r["source_sha256"] for r in images}),
              "per_video": dict(Counter(r["source_file_name"] for r in images)),
              "per_scene": dict(Counter(r["scene_type"] for r in images)),
              "per_picker": dict(Counter(p for r in images for p in r["selected_by"])),
              "identical_images_at_distinct_frame_ids": repeated,
              "catalog_sha256": catalog_hash, "selection_snapshot": snapshot}
    if sha256(catalog / "task.json") != catalog_hash:
        raise PilotError("Candidate catalog changed during inspection; retry after syncing")
    return task, images, report


def freeze_selection(catalog, selected, output, expected_count=50, expected_videos=6):
    if expected_count < 1 or expected_videos < 1:
        raise PilotError("Expected counts must be positive")
    catalog, selected, output = Path(catalog), Path(selected), Path(output)
    resolved_output = output.resolve()
    if any(resolved_output.is_relative_to(p.resolve()) or p.resolve().is_relative_to(resolved_output)
           for p in (catalog, selected)):
        raise PilotError("Output must be separate from the catalog and selection trees")
    task, images, report = inspect_selection(catalog, selected)
    if len(images) != expected_count or report["source_videos"] != expected_videos:
        raise PilotError(f"Found {len(images)} unique frames from {report['source_videos']} videos; "
                         f"expected {expected_count} from {expected_videos}. Review inventory or set explicit counts.")
    if report["identical_images_at_distinct_frame_ids"]:
        raise PilotError("Different frame IDs have byte-identical PNGs; review duplicate times before freezing")
    selected_splits, selected_scenes = {r["split"] for r in images}, {r["scene_type"] for r in images}
    task = {**task, "kind": "shared_scene_selection" if "demo" in selected_splits else "road_development_selection",
            "split": next(iter(selected_splits)) if len(selected_splits) == 1 else "mixed",
            "scene_type": next(iter(selected_scenes)) if len(selected_scenes) == 1 else "mixed",
            "includes_demo": "demo" in selected_splits, "images": images,
            "selection": "Human collaborative selection; exact membership frozen, no resampling",
            "candidate_catalog_sha256": report["catalog_sha256"],
            "frozen_at_utc": datetime.now(timezone.utc).isoformat()}
    with new_stage(output) as temp:
        stage = Path(temp)
        (stage / "images").mkdir()
        for row in images:
            destination = stage / "images" / row["file_name"]
            shutil.copyfile(catalog / "images" / row["file_name"], destination)
            checked_image(destination, row)
        write_json(stage / "task.json", task)
        write_json(stage / "selection_report.json", report)
        write_json(stage / "review.json", {"schema_version": 1, "images": [
            {"file_name": r["file_name"], "status": "pending", "reviewed_by": "", "notes": ""} for r in images]})
        write_json(stage / "cvat_labels.json", [{"name": c["name"], "attributes": []} for c in CATEGORIES])
        with zipfile.ZipFile(stage / "images.zip", "w", zipfile.ZIP_STORED) as archive:
            for row in images:
                archive.write(stage / "images" / row["file_name"], row["file_name"])
        (stage / "CVAT_IMPORT.md").write_text(
            "# CVAT import\n\n"
            "1. Create one image task and upload images.zip as its data. Do not import this package as annotations or a task backup.\n"
            "2. Paste cvat_labels.json into the label editor (Raw). If the task belongs to a project, set the same labels on the project.\n"
            "3. Use lexicographical sorting and frame step 1; segment size may equal the batch size, with overlap 0.\n"
            "4. Gary selects frames only; Yun-Tong draws the instance polygons, reviews every image and records the reviewer.\n"
            "5. Export the whole task as COCO 1.0 instances, keep the original ZIP, and save annotations.coco.json.\n"
            "6. Validate with evaluation.pilot inspect, then fill in review.json and run check.\n\n"
            "This package contains only images to annotate and the label set, with no GT. Do not create an empty annotations file as finished work.\n"
            "Images in a frozen batch are never replaced; new selections go into a new batch and a new CVAT task.\n",
            encoding="utf-8")
        write_json(stage / "package_manifest.json", {"status": "frozen_awaiting_annotation",
            "contains_ground_truth": False, "files_sha256": {
                p.name: sha256(p) for p in sorted(stage.iterdir()) if p.is_file()}})
        if selected_files(selected) != report["selection_snapshot"] or sha256(catalog / "task.json") != report["catalog_sha256"]:
            raise PilotError("Selections/catalog changed during packaging; wait for sync and freeze again")
        publish(stage, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    candidates = commands.add_parser("candidates", help="Publish all registered prepared frames as a shared pool")
    candidates.add_argument("--clip-id", action="append", required=True)
    candidates.add_argument("--output", type=Path, required=True)
    candidates.add_argument("--include-demo", action="store_true", help="Include helicopter demo clips, retaining per-image split and scene labels")
    for name in ("inventory", "freeze"):
        command = commands.add_parser(name)
        command.add_argument("--catalog", type=Path, required=True)
        command.add_argument("--selected", type=Path, required=True)
        if name == "freeze":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--expected-count", type=int, default=50)
            command.add_argument("--expected-videos", type=int, default=6)
    args = parser.parse_args()
    try:
        if args.command == "candidates":
            report = make_candidates(ROOT, args.clip_id, args.output, args.include_demo)
        elif args.command == "inventory":
            _, _, report = inspect_selection(args.catalog, args.selected)
        else:
            report = freeze_selection(args.catalog, args.selected, args.output, args.expected_count, args.expected_videos)
        import json
        print(json.dumps({k: v for k, v in report.items() if k != "selection_snapshot"}, indent=2, ensure_ascii=False))
    except (BaselineError, OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Shared selection failed: {exc}\n")


if __name__ == "__main__":
    main()
