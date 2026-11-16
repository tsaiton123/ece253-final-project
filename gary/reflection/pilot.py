"""Li-Brown reflection pilot: CPU removal, then the frozen SAM 3 of Notebook 06.

Mirrors yun_tong/exposure/pilot.py. No ground truth is modified and no IoU/AP is
computed. SAM 3 inference reuses ``yun_tong.exposure.pilot.run_predictions``,
which only needs the record layout produced here (branch ids, input PNGs and
hashes), so both modules are scored by exactly the same code path.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import csv
import shutil
import statistics
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sam3_baseline.common import environment, read_json, sha256, write_json
from sam3_baseline.model import validate_config
from yun_tong.exposure.pilot import export_run, run_predictions  # noqa: F401  (re-exported)
from .li_brown import blend, enhance, separate

CONFIG_PATH = "gary/configs/li_brown_pilot.json"


def source_hashes():
    return {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def luma(rgb):
    # Explicit channel arithmetic: no matrix multiplication.
    return .2126 * rgb[..., 0] + .7152 * rgb[..., 1] + .0722 * rgb[..., 2]


def gradient_energy(y):
    gy, gx = np.gradient(y.astype(np.float64))
    return float(np.mean(np.abs(gx) + np.abs(gy)))


def comparison(paths, titles, caption, destination):
    """Display thumbnails only; model inputs keep their full grid."""
    width, height = 360, 640
    canvas = Image.new("RGB", (width * len(paths), height + 65), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    draw.text((8, 5), caption, fill="black", font=font)
    for index, (path, title) in enumerate(zip(paths, titles)):
        draw.text((width * index + 8, 31), title, fill="black", font=font)
        with Image.open(path) as im:
            canvas.paste(im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), (width * index, 65))
    canvas.save(destination)


def prepare_experiment(root, output=None):
    root = Path(root)
    settings = read_json(root / CONFIG_PATH)
    baseline = read_json(root / settings["baseline_config"])
    validate_config(baseline)
    batch = root / settings["batch"]
    task = read_json(batch / "task.json")
    if task["split"] != "development" or task["categories"] != [
            {"id": i, "name": p} for i, p in enumerate(baseline["prompts"], 1)]:
        raise ValueError("This experiment requires the current development batch")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(output) if output else root / "outputs/gary/li_brown_reflection" / stamp
    output.mkdir(parents=True, exist_ok=False)
    for name in ["inputs", "panels", "masks", "comparisons", "reflection_layers"]:
        (output / name).mkdir()
    annotations = root / "data/annotations/road_pilot_001"
    li = settings["li_brown"]
    record = {"status": "preparing", "experiment": settings, "baseline_config": baseline,
              "task_sha256": sha256(batch / "task.json"), "input_images": task["images"],
              "split": task["split"], "input_group": task["input_group"], "environment": environment(),
              "implementation_sha256": source_hashes(),
              "annotation_protocol_version": settings["annotation_protocol_version"],
              "annotations_sha256": sha256(annotations / "annotations.coco.json"),
              "annotation_notes_sha256": sha256(annotations / "annotation_notes.json"),
              "review_sha256": sha256(batch / "review.json"), "human_review_approved": False,
              "measured_accuracy": None, "temporal_tracking": False, "ground_truth_modified": False,
              "inference_pairs_executed": 0, "cached_pairs_reused": 0, "images": [], "pairs": [],
              "separation": [],
              "sanity": {"identity": [], "all_outputs_finite_bounded_same_grid": True,
                         "background_between_zero_and_input": True}}
    write_json(output / "summary.json", record)
    for frame_index, frame in enumerate(task["images"], 1):
        source = batch / "images" / frame["file_name"]
        assert sha256(source) == frame["sha256"]
        with Image.open(source) as im:
            assert im.size == (frame["width"], frame["height"])
            original_u8 = np.asarray(im.convert("RGB"))
        original = original_u8.astype(np.float32) / 255
        stem = Path(frame["file_name"]).stem
        # Strength 0 must reproduce the input exactly (checks the interface, not the method).
        identity = enhance(original, {**li, "strength": 0.0})
        exact = bool(np.array_equal(np.rint(identity * 255).astype(np.uint8), original_u8))
        error = float(np.max(np.abs(identity - original)))
        assert exact and error <= 1e-7
        record["sanity"]["identity"].append({"file_name": frame["file_name"], "method": "li_brown_strength_0",
                                             "float32_max_abs_error": error, "uint8_pixels_exact": exact})
        timing = settings["separation_timing"]
        for _ in range(timing["warmup_per_image"]):
            separate(original, li)
        timings = []
        for _ in range(timing["measured_repetitions"]):
            tick = time.perf_counter()
            background, reflection, info = separate(original, li)
            timings.append((time.perf_counter() - tick) * 1000)
        assert np.all(background >= -1e-6) and np.all(background <= original + 1e-6)
        energies = np.mean(np.array(info["energy_per_channel"]), axis=0)
        record["separation"].append({"file_name": frame["file_name"],
                                     "separation_ms_median": statistics.median(timings),
                                     "separation_ms_samples": timings,
                                     "energy_per_iteration_mean_over_channels": [float(e) for e in energies]})
        np.save(output / "reflection_layers" / f"{stem}.npy", reflection.astype(np.float16))
        original_y = luma(original)
        original_gradient = gradient_energy(original_y)
        for branch in settings["branches"]:
            image_path = output / "inputs" / f"{branch['id']}__{stem}.png"
            if branch["strength"] is None:
                result = original.copy()
                shutil.copyfile(source, image_path)
            else:
                result = blend(original, background, branch["strength"])
                Image.fromarray(np.rint(result * 255).clip(0, 255).astype(np.uint8)).save(image_path)
            assert result.shape == original.shape and result.dtype == np.float32
            if not (np.isfinite(result).all() and result.min() >= 0 and result.max() <= 1):
                record["sanity"]["all_outputs_finite_bounded_same_grid"] = False
            with Image.open(image_path) as im:
                pixels = np.asarray(im)
            y = luma(pixels.astype(np.float32) / 255)
            record["images"].append({
                "file_name": frame["file_name"], "branch": branch["id"],
                "input_file": str(image_path.relative_to(output)), "input_sha256": sha256(image_path),
                "mean_encoded_luma": float(y.mean()),
                "mean_abs_rgb_change_u8": float(np.abs(pixels.astype(float) - original_u8).mean()),
                "luma_gradient_energy_ratio": gradient_energy(y) / original_gradient if original_gradient else None,
                "removed_layer_mean_luma": float(luma(original - result).mean()),
                "separation_ms_median": None if branch["strength"] is None else statistics.median(timings)})
        rows = [x for x in record["images"] if x["file_name"] == frame["file_name"]]
        comparison([output / x["input_file"] for x in rows], [b["title"] for b in settings["branches"]],
                   f"{frame['file_name']} | fixed exploratory settings | image comparison",
                   output / "comparisons" / f"{frame_index:02d}_images.png")
        write_json(output / "summary.json", record)
    record["status"] = "images_ready"
    write_csv(output / "image_diagnostics.csv", [dict(x) for x in record["images"]])
    write_json(output / "sanity.json", record["sanity"])
    write_json(output / "summary.json", record)
    return output, record


def load_saved(root, directory, cpu_record=None):
    root, directory = Path(root), Path(directory)
    record = read_json(directory / "summary.json")
    assert record["status"] == "complete" and record["measured_accuracy"] is None
    assert record["experiment"] == read_json(root / CONFIG_PATH)
    assert record["baseline_config"] == read_json(root / "configs/baseline.json")
    assert record["implementation_sha256"] == source_hashes(), "Code changed; saved run is historical"
    assert record["task_sha256"] == sha256(root / record["experiment"]["batch"] / "task.json")
    if cpu_record is not None:
        assert [(x["branch"], x["file_name"], x["input_sha256"]) for x in record["images"]] == [
            (x["branch"], x["file_name"], x["input_sha256"]) for x in cpu_record["images"]]
    for name, digest in record["artifacts_sha256"].items():
        path = (directory / name).resolve()
        assert path.is_relative_to(directory.resolve()) and sha256(path) == digest
    return record
