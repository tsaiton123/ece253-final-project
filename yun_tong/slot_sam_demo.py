"""Frozen SAM 3 on notebook 08's exact saved enhancement outputs."""
from datetime import datetime, timezone
import csv
import gc
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from evaluation.mask_ap import polygons_to_mask
from sam3_baseline.common import environment, read_json, sha256, write_json
from sam3_baseline.model import Sam3Segmenter, postprocess_chunks, validate_config
from sam3_baseline.results import COLORS, load_predictions, save_predictions
from yun_tong.exposure.slot import select_device
from yun_tong.slot_demo import BRANCHES, EXPORT

CONFIG = "yun_tong/configs/exposure_slot_sam_demo.json"
SAM_EXPORT = EXPORT + "/sam3"
TITLES = ["Original + SAM 3", "A: Global + SAM 3", "B: Local + SAM 3", "Exposure-slot + SAM 3"]


def ground_truth(root, frame, settings):
    meta = settings["ground_truth"][frame["id"]]
    path = Path(root) / meta["file"]
    if sha256(path) != meta["sha256"]:
        raise ValueError("GT hash changed; explicitly review the demo configuration")
    h, w = frame["height"], frame["width"]
    if meta["kind"] == "human_instance_polygons":
        coco = read_json(path)
        source = next(i for i in coco["images"] if i["file_name"] == meta["image_name"])
        if (source["id"], source["width"], source["height"]) != (meta["image_id"], w, h):
            raise ValueError("GT/image identity or geometry mismatch")
        expected = {i: name for i, name in enumerate(meta["displayed_classes"], 1)}
        actual = {c["id"]: c["name"] for c in coco["categories"] if c["id"] in expected}
        if actual != expected:
            raise ValueError("Unexpected GT category mapping")
        return [{"category_id": a["category_id"], "mask": polygons_to_mask(a["segmentation"], h, w)}
                for a in coco["annotations"] if a["image_id"] == source["id"] and a["category_id"] in expected]
    label_path = Path(root) / meta["label_ids_file"]
    if sha256(label_path) != meta["label_ids_sha256"]:
        raise ValueError("ACDC labelIds hash changed")
    with Image.open(path) as im:
        train = np.asarray(im)
    with Image.open(label_path) as im:
        labels = np.asarray(im)
    if train.shape != (h, w) or labels.shape != (h, w):
        raise ValueError("ACDC GT dimensions differ from the input image")
    items = []
    for category, train_id in meta["train_ids"].items():
        mask = train == train_id
        if not np.array_equal(mask, labels == meta["label_ids"][category]):
            raise ValueError("ACDC trainId/labelId mapping mismatch")
        items.append({"category_id": int(category), "mask": mask})
    return items


def _font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def overlay(image, items, boxes=False):
    """Same class colors and confidence-based overlap order as mutual/01."""
    base = np.asarray(image.convert("RGB"))
    labels = np.zeros(base.shape[:2], dtype=np.uint8)
    ordered = sorted(items, key=lambda p: p.get("score", 0))
    for item in ordered:
        labels[item["mask"]] = item["category_id"]
    rgb = base.astype(np.float32)
    for category, color in COLORS.items():
        mask = labels == category
        rgb[mask] = .62 * rgb[mask] + .38 * np.array(color)
    panel = Image.fromarray(np.rint(rgb).astype(np.uint8))
    for item in ordered:
        mask = Image.fromarray(item["mask"].astype(np.uint8) * 255)
        boundary = np.asarray(mask.filter(ImageFilter.MaxFilter(3))) > np.asarray(mask.filter(ImageFilter.MinFilter(3)))
        panel.paste(COLORS[item["category_id"]], mask=Image.fromarray(boundary.astype(np.uint8) * 255))
    if boxes:
        draw = ImageDraw.Draw(panel)
        for i, item in enumerate(items, 1):
            x1, y1, x2, y2 = item["box_xyxy"]
            x1, x2 = sorted(np.clip([x1, x2], 0, image.width - 1))
            y1, y2 = sorted(np.clip([y1, y2], 0, image.height - 1))
            draw.rectangle((x1, y1, x2, y2), outline=COLORS[item["category_id"]], width=2)
            draw.text((max(0, min(x1, image.width-130)), max(0, y1-25)), f"#{i} {item['score']:.2f}",
                      font=_font(20), fill="white", stroke_width=2, stroke_fill="black")
    return panel


def compose(frame, panels, titles, path, prompt=None):
    landscape = frame["width"] > frame["height"]
    cols, pw = (3, 720) if landscape else (5, 430)
    rows = (len(panels) + cols - 1) // cols
    ph = round(pw * frame["height"] / frame["width"])
    margin, gap, top, label, footer = 26, 20, 144, 48, 100
    width = margin * 2 + cols * pw + (cols-1) * gap
    height = top + rows * (ph+label) + (rows-1)*gap + footer
    canvas = Image.new("RGB", (width, height), "#F8F9FB")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 20), frame["title"] + (f" | {prompt}" if prompt else " | SAM 3 comparison"), font=_font(32), fill="#172B3A")
    draw.text((margin, 66), "Frozen SAM 3 | same four prompts and thresholds | predictions on each branch input", font=_font(23), fill="#536573")
    x = margin
    for category, name in enumerate(("Car", "Building", "Traffic light", "Sign"), 1):
        draw.rectangle((x, 109, x+19, 128), fill=COLORS[category])
        draw.text((x+28, 104), name, font=_font(22), fill="#172B3A")
        x += int(draw.textlength(name, font=_font(22))) + 72
    for index, (panel, title) in enumerate(zip(panels, titles)):
        x = margin + (index % cols) * (pw+gap)
        y = top + (index // cols) * (ph+label+gap)
        draw.text((x, y), title, font=_font(24), fill="#172B3A")
        canvas.paste(panel.resize((pw, ph), Image.Resampling.LANCZOS), (x, y+label))
    if landscape:
        x, y = margin+2*(pw+gap), top+(ph+label+gap)+80
        note = ["Reading this comparison", "GT: semantic class regions", "Same class colors across all panels", "More masks do not imply higher accuracy", "No AP or mIoU is reported"]
        for i, line in enumerate(note):
            draw.text((x+24, y+i*46), line, font=_font(25 if i == 0 else 22), fill="#536573")
    note = "GT: released 57-image annotations; four classes shown, tree omitted." if not landscape else 'ACDC GT: four semantic classes; GT traffic sign versus broader SAM prompt "sign".'
    draw.text((margin, height-footer+18), note, font=_font(22), fill="#536573")
    draw.text((margin, height-footer+52), "Shown score >= 0.50; mask threshold = 0.50. Native-grid masks; scaled display only. Counts/confidences are not accuracy.", font=_font(22), fill="#536573")
    canvas.save(path)
    canvas.thumbnail((1800, 1400), Image.Resampling.LANCZOS)
    canvas.save(path.with_suffix(".jpg"), quality=90, subsampling=0)


def render_figures(root, run, record):
    source = root / record["enhancement_source_run"]
    figures = []
    for frame in record["frames"]:
        original_row = next(r for r in record["inputs"] if r["frame_id"] == frame["id"] and r["branch"] == "original")
        with Image.open(source / original_row["output_file"]) as im:
            original = im.convert("RGB")
        gt = ground_truth(root, frame, record["settings"])
        branch_items, images = {}, {}
        for branch in BRANCHES:
            row = next(r for r in record["inputs"] if r["frame_id"] == frame["id"] and r["branch"] == branch)
            with Image.open(source / row["output_file"]) as im:
                images[branch] = im.convert("RGB")
            shown = []
            for pair in record["pairs"]:
                if pair["frame_id"] == frame["id"] and pair["branch"] == branch:
                    if sha256(run / pair["mask_file"]) != pair["mask_sha256"]:
                        raise ValueError("Prediction file changed before rendering")
                    shown += [p for p in load_predictions(run / pair["mask_file"], record["baseline"]["prompts"])
                              if p["score"] >= record["baseline"]["display_threshold"]]
            branch_items[branch] = shown
        for category, prompt in [(None, None), *enumerate(record["baseline"]["prompts"], 1)]:
            subset = lambda items: items if category is None else [p for p in items if p["category_id"] == category]
            panels = [overlay(original, subset(gt))]
            titles = ["Ground truth (4 classes)" if category is None else "Ground truth"]
            for branch, title in zip(BRANCHES, TITLES):
                items = subset(branch_items[branch])
                panel = overlay(images[branch], items, boxes=category is not None)
                if category is None:
                    panel.save(run / "panels" / f"{frame['id']}__{branch}.png")
                panels.append(panel)
                titles.append(title if category is None else f"{branch} | n={len(items)}")
            suffix = "all_classes" if prompt is None else prompt.replace(" ", "_")
            destination = run / "figures" / f"{frame['id']}__{suffix}.png"
            compose(frame, panels, titles, destination, prompt)
            figures.append({"frame_id": frame["id"], "prompt": prompt,
                            **{ext: f"figures/{destination.with_suffix('.'+ext).name}" for ext in ("png", "jpg")},
                            **{ext+"_sha256": sha256(destination.with_suffix('.'+ext)) for ext in ("png", "jpg")}})
    return figures


def verify_run(root, run, record):
    expected = {(f["id"], b, p) for f in record["frames"] for b in BRANCHES for p in record["baseline"]["prompts"]}
    actual = {(p["frame_id"], p["branch"], p["prompt"]) for p in record["pairs"]}
    if actual != expected or len(record["pairs"]) != len(expected) or record["sam3_prompt_calls"] != len(expected):
        raise ValueError("Incomplete or duplicated frame/branch/prompt coverage")
    for name, digest in record["protected_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Protected input/config/GT changed: {name}")
    for pair in record["pairs"]:
        path = run / pair["mask_file"]
        if sha256(path) != pair["mask_sha256"]:
            raise ValueError("Raw prediction hash changed")
        frame = next(f for f in record["frames"] if f["id"] == pair["frame_id"])
        with np.load(path, allow_pickle=False) as data:
            n = pair["candidate_count"]
            if data["masks"].shape != (n, frame["height"], frame["width"]) or data["masks"].dtype != bool:
                raise ValueError("Native mask grid mismatch")
            if not np.isfinite(data["scores"]).all() or not np.isfinite(data["boxes_xyxy"]).all():
                raise ValueError("Nonfinite predictions")
            if not np.all(data["category_ids"] == pair["category_id"]):
                raise ValueError("Prediction category mismatch")
            if int((data["scores"] >= record["baseline"]["display_threshold"]).sum()) != pair["display_count"]:
                raise ValueError("Display counts disagree with saved predictions")
    return {"status": "passed", "native_grids_verified": True, "protected_files_unchanged": True,
            "raw_predictions_verified": len(expected), "accuracy_metrics_computed": False}


def run_sam_demo(root, enhancement, model_dir, device="auto"):
    import torch
    from transformers.utils import logging as hf_logging
    root = Path(root).resolve()
    settings = read_json(root / CONFIG)
    baseline = read_json(root / settings["baseline_config"])
    validate_config(baseline)
    if sha256(root / settings["baseline_config"]) != settings["baseline_config_sha256"]:
        raise ValueError("The fixed SAM baseline configuration changed")
    if enhancement["status"] != "complete" or len(enhancement["rows"]) != 8:
        raise ValueError("Eight completed enhancement inputs are required")
    if settings["branches"] != list(BRANCHES):
        raise ValueError("Unexpected branch configuration")
    source = root / enhancement["source_run"]
    protected = {CONFIG: sha256(root / CONFIG), settings["baseline_config"]: settings["baseline_config_sha256"]}
    for row in enhancement["rows"]:
        path = source / row["output_file"]
        if sha256(path) != row["output_sha256"]:
            raise ValueError("Enhancement input differs from its saved provenance")
        protected[path.relative_to(root).as_posix()] = row["output_sha256"]
    for frame in enhancement["input_images"]:
        ground_truth(root, frame, settings)
        gt = settings["ground_truth"][frame["id"]]
        protected[gt["file"]] = gt["sha256"]
        if "label_ids_file" in gt:
            protected[gt["label_ids_file"]] = gt["label_ids_sha256"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run = root / "outputs/yun_tong/exposure_slot_sam3" / stamp
    for folder in ("masks", "figures", "panels"):
        (run / folder).mkdir(parents=True)
    device = select_device(device)
    torch.set_num_threads(4)
    hf_logging.set_verbosity_error()
    record = {"status": "loading", "run_id": stamp, "source_run": run.relative_to(root).as_posix(),
              "settings": settings, "baseline": baseline, "device": device, "environment": environment(),
              "enhancement_run_id": enhancement["run_id"], "enhancement_source_run": enhancement["source_run"],
              "enhancement_summary_sha256": sha256(source / "summary.json"),
              "frames": enhancement["input_images"], "inputs": enhancement["rows"], "pairs": [], "figures": [],
              "sam3_prompt_calls": 0, "cached_predictions_reused": 0, "accuracy_metrics": None,
              "protected_sha256": protected,
              "implementation_sha256": {p: sha256(root / p) for p in (
                  "yun_tong/slot_sam_demo.py", "sam3_baseline/model.py", "sam3_baseline/results.py", "evaluation/mask_ap.py")},
              "timing_policy": "Synchronized single prompt calls, including standard SAM processor and native-grid postprocessing; no warmup; excludes NPZ writing. No image-feature cache.",
              "geometry_policy": "Use exact native enhancement PNGs; standard SAM processor resizing remains unchanged; masks restored to the native grid."}
    write_json(run / "summary.json", record)
    segmenter = None
    try:
        tick = time.perf_counter()
        segmenter = Sam3Segmenter(Path(model_dir), baseline, device)
        segmenter.synchronize()
        record.update(model=segmenter.details, model_load_seconds=time.perf_counter()-tick, status="running")
        for row in record["inputs"]:
            with Image.open(source / row["output_file"]) as im:
                image = im.convert("RGB")
            for category, prompt in enumerate(baseline["prompts"], 1):
                segmenter.synchronize()
                tick = time.perf_counter()
                inputs = segmenter.processor(images=image, text=prompt, return_tensors="pt").to(device)
                with torch.inference_mode():
                    outputs = segmenter.model(**inputs)
                    chunks = list(postprocess_chunks(segmenter.processor, outputs, image.height, image.width, baseline))
                masks, boxes, scores = [np.concatenate([c[i] for c in chunks]) for i in range(3)]
                segmenter.synchronize()
                elapsed = time.perf_counter()-tick
                predictions = [{"mask": m, "box_xyxy": b.tolist(), "score": float(s), "category_id": category, "prompt": prompt}
                               for m, b, s in zip(masks, boxes, scores)]
                destination = run / "masks" / f"{row['frame_id']}__{row['branch']}__{prompt.replace(' ', '_')}.npz"
                save_predictions(destination, predictions, image.height, image.width)
                pair = {"frame_id": row["frame_id"], "branch": row["branch"], "prompt": prompt, "category_id": category,
                        "input_sha256": row["output_sha256"], "candidate_count": len(scores),
                        "display_count": int((scores >= baseline["display_threshold"]).sum()), "seconds": elapsed,
                        "mask_file": destination.relative_to(run).as_posix(), "mask_sha256": sha256(destination), "cached": False}
                record["pairs"].append(pair)
                record["sam3_prompt_calls"] += 1
                write_json(run / "summary.json", record)
                message = f"{len(record['pairs']):02d}/32 {row['frame_id']} {row['branch']} / {prompt}: {pair['display_count']} shown ({elapsed:.2f} s)"
                print(message, flush=True)
                with (run / "progress.log").open("a") as log:
                    log.write(message + "\n")
                del inputs, outputs, chunks, masks, boxes, scores, predictions
                gc.collect()
                if device == "mps":
                    torch.mps.empty_cache()
                elif device == "cuda":
                    torch.cuda.empty_cache()
        del segmenter
        segmenter = None
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        record["verification"] = verify_run(root, run, record)
        record["figures"] = render_figures(root, run, record)
        record["status"] = "complete"
        write_json(run / "summary.json", record)
        fields = ["frame_id", "branch", "prompt", "candidate_count", "display_count", "seconds"]
        with (run / "counts.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(record["pairs"])
        export = root / SAM_EXPORT
        (export / "figures").mkdir(parents=True, exist_ok=True)
        for name in ("summary.json", "counts.csv"):
            shutil.copyfile(run / name, export / name)
        for figure in record["figures"]:
            for ext in ("png", "jpg"):
                shutil.copyfile(run / figure[ext], export / figure[ext])
        print("Complete: 32 actual SAM 3 prompt calls; 2 combined and 8 per-prompt comparison grids.", flush=True)
        return record
    except BaseException as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        write_json(run / "summary.json", record)
        raise
    finally:
        del segmenter
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()


def load_saved_sam(root, enhancement):
    export = Path(root) / SAM_EXPORT
    record = read_json(export / "summary.json")
    if record["status"] != "complete" or record["sam3_prompt_calls"] != 32:
        raise ValueError("Saved SAM run is incomplete")
    expected = {(r["frame_id"], r["branch"]): r["output_sha256"] for r in enhancement["rows"]}
    actual = {(r["frame_id"], r["branch"]): r["output_sha256"] for r in record["inputs"]}
    if expected != actual:
        raise ValueError("Saved SAM results do not match the current enhancement PNGs; rerun SAM")
    for figure in record["figures"]:
        for ext in ("png", "jpg"):
            if sha256(export / figure[ext]) != figure[ext+"_sha256"]:
                raise ValueError("Saved SAM figure changed")
    return record
