"""Two fixed-image Exposure-slot demo; native RGB outputs and portable comparisons."""
from datetime import datetime, timezone
import csv
import gc
import importlib.metadata
from pathlib import Path
import platform
import shutil
import time
import warnings

import numpy as np
from PIL import Image

from sam3_baseline.common import read_json, sha256, write_json
from yun_tong.exposure.classical import LUMA, enhance_with_diagnostics
from yun_tong.exposure.slot import CONFIG, ExposureSlot, backend_check

EXPORT = "yun_tong/results/exposure_slot_demo"
BRANCHES = ("original", "a_global", "b_local", "exposure_slot")
TITLES = ("Original", "A: gamma + highlights", "B: local base/detail", "Exposure-slot (MSEC)")


def input_inventory(root, config):
    frames = []
    for frame in config["frames"]:
        path = next((Path(root) / p for p in frame["rgb_paths"] if (Path(root) / p).is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Missing {frame['id']} input; see configured rgb_paths.")
        if sha256(path) != frame["sha256"]:
            raise ValueError(f"Input hash changed: {frame['id']}")
        with Image.open(path) as im:
            if im.size != (frame["width"], frame["height"]) or im.mode != "RGB":
                raise ValueError(f"Expected native RGB dimensions: {frame['id']}")
        frames.append({**frame, "input_file": path.relative_to(root).as_posix()})
    return frames


def checked_png(rgb, path, expected_shape):
    if rgb.dtype != np.float32 or rgb.shape != expected_shape or not np.isfinite(rgb).all():
        raise ValueError("Invalid output shape, dtype or nonfinite pixels")
    if rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("Output pixels outside [0,1]")
    encoded = np.rint(rgb * 255).astype(np.uint8)
    Image.fromarray(encoded).save(path)
    with Image.open(path) as im:
        np.testing.assert_array_equal(np.asarray(im), encoded)
    return encoded


def _comparison(output, frame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    portrait = frame["height"] > frame["width"]
    fig, axes = plt.subplots(1 if portrait else 2, 4 if portrait else 2,
                             figsize=(13, 7) if portrait else (13, 8.6))
    for ax, branch, title in zip(axes.ravel(), BRANCHES, TITLES):
        with Image.open(output / "images" / f"{frame['id']}__{branch}.png") as im:
            ax.imshow(np.asarray(im), interpolation="nearest")
        ax.set_title(title, fontsize=12, pad=9)
        ax.set_axis_off()
    fig.suptitle(frame["title"], fontsize=16, fontweight="bold", y=.975)
    fig.text(.5, .925, f"Native inference: {frame['width']} × {frame['height']}  |  Frozen pretrained model  |  No resizing or tiling",
             ha="center", fontsize=10, color="#4b5563")
    fig.text(.5, .025, "A/B: gamma 0.85, highlight strength 1  •  Display previews only; native PNGs are saved separately",
             ha="center", fontsize=10, color="#4b5563")
    fig.subplots_adjust(left=.015, right=.985, top=.86, bottom=.07, wspace=.035, hspace=.18)
    relative = f"figures/{frame['id']}_comparison.png"
    fig.savefig(output / relative, dpi=140, facecolor="white")
    plt.close(fig)
    preview = relative.replace(".png", ".jpg")
    with Image.open(output / relative) as im:
        im.convert("RGB").save(output / preview, quality=90, subsampling=0)
    return {"frame_id": frame["id"], "png": relative, "jpg": preview,
            "png_sha256": sha256(output / relative), "jpg_sha256": sha256(output / preview)}


def run_demo(root, device="auto"):
    """Always perform a fresh run. No prediction cache or fallback weights."""
    import torch
    root = Path(root).resolve()
    config = read_json(root / CONFIG)
    frames = input_inventory(root, config)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = root / "outputs/yun_tong/exposure_slot" / stamp
    (output / "images").mkdir(parents=True)
    (output / "figures").mkdir()
    torch.set_num_threads(4)
    record = {"status": "running", "run_id": stamp, "config": config,
              "config_sha256": sha256(root / CONFIG), "input_images": frames,
              "source_run": output.relative_to(root).as_posix(),
              "environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "torch_cpu_threads": torch.get_num_threads(), "packages": {
                                  name: importlib.metadata.version(name) for name in
                                  ("torch", "torchvision", "numpy", "Pillow", "einops", "scipy", "matplotlib")}},
              "implementation_sha256": {p: sha256(root / p) for p in
                  ("yun_tong/slot_demo.py", "yun_tong/exposure/slot.py", "yun_tong/exposure/classical.py")},
              "exposure_slot_image_calls": 0, "sam3_calls": 0, "accuracy_metrics": None,
              "timing_policy": "One synchronized observation per image; enhancement only, excludes model load, image I/O and plotting. A/B CPU versus Exposure-slot device timings are not a controlled speed benchmark.",
              "diagnostic_policy": "Mean encoded luma is measured on the saved PNG; it describes brightness, not quality or task accuracy.",
              "rows": [], "figures": []}
    write_json(output / "summary.json", record)
    try:
        started = time.perf_counter()
        model = ExposureSlot(root, device, config)
        record["model_load_seconds"] = time.perf_counter() - started
        record["model"] = model.details
        record["backend_check"] = backend_check(root, model)
        print(f"Loaded frozen MSEC 2-level model on {model.device}; CPU/device check passed.", flush=True)
        for frame in frames:
            source = root / frame["input_file"]
            with Image.open(source) as im:
                rgb = np.asarray(im).astype(np.float32) / 255
            before = rgb.copy()
            # Check the existing A/B luma implementation independently on each full input.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                y = rgb.astype(np.float64) @ LUMA
                scalar = sum(rgb[..., i].astype(np.float64) * LUMA[i] for i in range(3))
                error = float(np.abs(y - scalar).max())
                if not np.isfinite(y).all() or error > 5e-16:
                    raise RuntimeError("Classical luma validation failed")
            frame["classical_luma_reference_max_abs_error"] = error
            frame["classical_luma_reference_warnings"] = sorted(set(str(w.message) for w in caught))
            for branch in BRANCHES:
                destination = output / "images" / f"{frame['id']}__{branch}.png"
                observed_warnings = []
                if branch == "original":
                    shutil.copyfile(source, destination)
                    enhanced, seconds, stats, backend = rgb, None, {}, "none"
                    with Image.open(destination) as im:
                        encoded = np.asarray(im)
                elif branch == "exposure_slot":
                    print(f"Running Exposure-slot: {frame['id']} ({frame['width']} × {frame['height']}) ...", flush=True)
                    enhanced, stats = model.enhance(rgb)
                    seconds, backend = stats["end_to_end_seconds"], model.device
                    record["exposure_slot_image_calls"] += 1
                    encoded = checked_png(enhanced, destination, rgb.shape)
                    np.save(output / "images" / f"{frame['id']}__exposure_slot_float32.npy", enhanced)
                else:
                    branch_config = next(b["config"] for b in config["classical_branches"] if b["id"] == branch)
                    with warnings.catch_warnings(record=True) as branch_warnings:
                        warnings.simplefilter("always", RuntimeWarning)
                        started = time.perf_counter()
                        enhanced, stats = enhance_with_diagnostics(rgb, branch_config)
                        seconds = time.perf_counter() - started
                    observed_warnings += [str(w.message) for w in branch_warnings]
                    encoded = checked_png(enhanced, destination, rgb.shape)
                    backend = "cpu"
                np.testing.assert_array_equal(rgb, before)
                luma = sum(encoded[..., i].astype(np.float64) * LUMA[i] for i in range(3)) / 255
                record["rows"].append({"frame_id": frame["id"], "branch": branch, "device": backend,
                    "width": frame["width"], "height": frame["height"], "enhancement_seconds": seconds,
                    "mean_encoded_luma_0_1": float(luma.mean()), "diagnostics": stats,
                    "warnings": sorted(set(observed_warnings)), "output_file": destination.relative_to(output).as_posix(),
                    "output_sha256": sha256(destination), "finite_bounded_same_grid": True})
                write_json(output / "summary.json", record)
            if sha256(source) != frame["sha256"]:
                raise RuntimeError("Source file changed during inference")
            record["figures"].append(_comparison(output, frame))
            gc.collect()
            if model.device == "mps":
                torch.mps.empty_cache()
        record["status"] = "complete"
        record["input_hashes_unchanged"] = True
        write_json(output / "summary.json", record)
        fields = ("frame_id", "branch", "device", "width", "height", "enhancement_seconds", "mean_encoded_luma_0_1")
        with (output / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(record["rows"])
        export = root / EXPORT
        (export / "figures").mkdir(parents=True, exist_ok=True)
        for name in ("summary.json", "summary.csv"):
            shutil.copyfile(output / name, export / name)
        for figure in record["figures"]:
            for extension in ("png", "jpg"):
                shutil.copyfile(output / figure[extension], export / figure[extension])
        print(f"Complete: 2 images × 4 branches. Native outputs: {output.relative_to(root)}", flush=True)
        return record
    except Exception as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        write_json(output / "summary.json", record)
        raise


def load_saved(root):
    """Read portable saved results without requiring input images or weights."""
    export = Path(root) / EXPORT
    record = read_json(export / "summary.json")
    if record["status"] != "complete" or record["exposure_slot_image_calls"] != 2:
        raise ValueError("Saved run is incomplete")
    for figure in record["figures"]:
        for extension in ("png", "jpg"):
            if sha256(export / figure[extension]) != figure[f"{extension}_sha256"]:
                raise ValueError("Saved comparison image changed")
    return record
