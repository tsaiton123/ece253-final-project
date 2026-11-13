"""Reproducible 06 pilot: CPU enhancement, frozen SAM 3, portable previews.

No GT is modified and no IoU/AP is computed. Raw masks stay in local runs.
"""
from pathlib import Path
from datetime import datetime, timezone
import csv
import gc
import json
import shutil
import statistics
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from sam3_baseline.common import environment, read_json, sha256, write_json
from sam3_baseline.model import validate_config
from .classical import ExposureConfig, enhance, enhance_with_diagnostics, luma


def source_hashes():
    return {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def comparison(paths, titles, caption, destination):
    """Display thumbnails only; masks and model inputs retain their full grid."""
    width, height = 360, 640
    canvas = Image.new("RGB", (width*len(paths), height+65), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    draw.text((8, 5), caption, fill="black", font=font)
    for index, (path, title) in enumerate(zip(paths, titles)):
        draw.text((width*index+8, 31), title, fill="black", font=font)
        with Image.open(path) as im:
            canvas.paste(im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), (width*index, 65))
    canvas.save(destination)


def prompt_panel(image, masks, boxes, scores, threshold):
    """Same candidate-ID colors and overlay recipe as Notebook 05b."""
    import colorsys
    rgb = np.array(image, dtype=np.float32)
    keep = np.flatnonzero(scores >= threshold)
    colors = {int(i): tuple(int(255*v) for v in colorsys.hsv_to_rgb(((int(i)+1)*.61803398875)%1, .8, 1)) for i in keep}
    for i in sorted(keep, key=lambda i: -int(masks[i].sum())):
        rgb[masks[i]] = .65*rgb[masks[i]] + .35*np.array(colors[int(i)])
    panel = Image.fromarray(np.rint(rgb).clip(0, 255).astype(np.uint8))
    for i in keep:
        boundary = Image.fromarray(masks[i].astype(np.uint8)*255).filter(ImageFilter.FIND_EDGES)
        panel.paste(colors[int(i)], mask=boundary)
    draw = ImageDraw.Draw(panel)
    for i in keep:
        x1,y1,x2,y2 = boxes[i]
        x1,x2 = sorted((max(0,min(image.width-1,float(x1))),max(0,min(image.width-1,float(x2)))))
        y1,y2 = sorted((max(0,min(image.height-1,float(y1))),max(0,min(image.height-1,float(y2)))))
        draw.rectangle((x1,y1,x2,y2), outline=colors[int(i)], width=2)
        draw.text((min(x1,image.width-90),max(0,y1-13)), f"#{i+1} {scores[i]:.2f}",
                  fill="white", stroke_width=2, stroke_fill="black")
    return panel


def prepare_experiment(root, output=None):
    root = Path(root)
    settings = read_json(root / "yun_tong/configs/classical_pilot.json")
    baseline = read_json(root / settings["baseline_config"])
    validate_config(baseline)
    batch = root / settings["batch"]
    task = read_json(batch / "task.json")
    if task["split"] != "development" or task["categories"] != [
        {"id": i, "name": p} for i,p in enumerate(baseline["prompts"],1)]:
        raise ValueError("This experiment requires the current development batch")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(output) if output else root / "outputs/yun_tong/classical_exposure" / stamp
    output.mkdir(parents=True, exist_ok=False)
    for name in ["inputs", "panels", "masks", "comparisons"]:
        (output/name).mkdir()
    annotations = root / "data/annotations/road_pilot_001"
    record = {"status": "preparing", "experiment": settings, "baseline_config": baseline,
              "task_sha256": sha256(batch / "task.json"), "input_images": task["images"],
              "split": task["split"], "input_group": task["input_group"], "environment": environment(),
              "implementation_sha256": source_hashes(), "annotation_protocol_version": settings["annotation_protocol_version"],
              "annotations_sha256": sha256(annotations / "annotations.coco.json"),
              "annotation_notes_sha256": sha256(annotations / "annotation_notes.json"),
              "review_sha256": sha256(batch / "review.json"), "human_review_approved": False,
              "measured_accuracy": None, "temporal_tracking": False, "ground_truth_modified": False,
              "inference_pairs_executed": 0, "cached_pairs_reused": 0, "images": [], "pairs": [],
              "sanity": {"identity": [], "all_outputs_finite_bounded_same_grid": True}}
    write_json(output/"summary.json", record)
    for frame_index, frame in enumerate(task["images"],1):
        source = batch/"images"/frame["file_name"]
        assert sha256(source) == frame["sha256"]
        with Image.open(source) as im:
            assert im.size == (frame["width"], frame["height"])
            original_u8 = np.asarray(im.convert("RGB"))
        original = original_u8.astype(np.float32)/255
        original_y = luma(original)
        dark, bright = original_y < .1, original_y > .75
        for method in ["global", "local"]:
            identity = enhance(original, ExposureConfig(method=method, gamma=1, highlight_strength=0))
            error = float(np.max(np.abs(identity-original)))
            exact_png = bool(np.array_equal(np.rint(identity*255).astype(np.uint8), original_u8))
            assert error <= 1e-7 and exact_png
            record["sanity"]["identity"].append({"file_name": frame["file_name"], "method": method,
                                               "float32_max_abs_error": error, "uint8_pixels_exact": exact_png})
        for branch in settings["branches"]:
            key = f"{branch['id']}__{Path(frame['file_name']).stem}"
            image_path = output/"inputs"/f"{key}.png"
            if branch["config"] is None:
                result = original.copy()
                clipping = {"preclip_above_one_pixel_fraction": 0., "preclip_below_zero_pixel_fraction": 0.,
                            "near_black_guard_pixel_fraction": float((original_y <= 1e-6).mean())}
                timings = []
                shutil.copyfile(source,image_path)
            else:
                for _ in range(settings["enhancement_timing"]["warmup_per_image_branch"]):
                    enhance(original, branch["config"])
                timings = []
                for _ in range(settings["enhancement_timing"]["measured_repetitions"]):
                    tick = time.perf_counter()
                    result, clipping = enhance_with_diagnostics(original,branch["config"])
                    timings.append((time.perf_counter()-tick)*1000)
                Image.fromarray(np.rint(result*255).clip(0,255).astype(np.uint8)).save(image_path)
            assert result.shape == original.shape and result.dtype == np.float32
            assert np.isfinite(result).all() and result.min() >= 0 and result.max() <= 1
            with Image.open(image_path) as im:
                pixels = np.asarray(im)
            y = luma(pixels.astype(np.float32)/255)
            row = {"file_name": frame["file_name"], "branch": branch["id"],
                   "input_file": str(image_path.relative_to(output)), "input_sha256": sha256(image_path),
                   "mean_encoded_luma": float(y.mean()),
                   "source_dark_roi_mean_luma": float(y[dark].mean()) if dark.any() else None,
                   "source_bright_roi_mean_luma": float(y[bright].mean()) if bright.any() else None,
                   "mean_abs_rgb_change_u8": float(np.abs(pixels.astype(float)-original_u8).mean()),
                   "enhancement_ms_median": statistics.median(timings) if timings else None,
                   "enhancement_ms_samples": timings, **clipping}
            record["images"].append(row)
        rows = [x for x in record["images"] if x["file_name"]==frame["file_name"]]
        comparison([output/x["input_file"] for x in rows], [b["title"] for b in settings["branches"]],
                   f"{frame['file_name']} | fixed exploratory settings | image comparison",
                   output/"comparisons"/f"{frame_index:02d}_images.png")
        write_json(output/"summary.json", record)
    record["status"] = "images_ready"
    write_csv(output/"image_diagnostics.csv", [{k:v for k,v in x.items() if k != "enhancement_ms_samples"} for x in record["images"]])
    write_json(output/"sanity.json",record["sanity"])
    write_json(output/"summary.json", record)
    return output, record


def run_predictions(root, output, model_dir, device="mps", reuse_original=True):
    """20 cached Original pairs + 60 new pairs, or all 80 when cache is disabled."""
    import torch
    from transformers import Sam3Model, Sam3Processor
    from transformers.utils import logging as hf_logging
    from sam3_baseline.model import check_model_files, postprocess_chunks
    from sam3_baseline.results import save_predictions
    root, output = Path(root), Path(output)
    record = read_json(output/"summary.json")
    if record["status"] != "images_ready":
        raise ValueError("Predictions require a fresh completed CPU preparation")
    config = record["baseline_config"]
    validate_config(config)
    provenance = check_model_files(Path(model_dir))
    cached_dir = root / "results/road_prompt_check"
    cached = read_json(cached_dir/"summary.json") if reuse_original else None
    if reuse_original:
        assert cached["status"] == "complete" and cached["config"] == config
        assert cached["batch_task_sha256"] == record["task_sha256"] and cached["model"] == provenance
        assert cached["device"] == device, "Disable REUSE_ORIGINAL when changing hardware backend"
        for package in ["torch","transformers","numpy","Pillow"]:
            assert cached["environment"]["packages"][package] == record["environment"]["packages"][package], "Disable REUSE_ORIGINAL when changing inference package versions"
        assert len(cached["pairs"]) == len(record["input_images"])*len(config["prompts"])
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable in this process")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this process")
    def sync():
        if device == "mps": torch.mps.synchronize()
        elif device == "cuda": torch.cuda.synchronize()
    def clear():
        gc.collect()
        if device == "mps": torch.mps.empty_cache()
        elif device == "cuda": torch.cuda.empty_cache()
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    hf_logging.set_verbosity_error()
    record.update(status="loading", device=device, model=provenance,
                  reuse_original=reuse_original, sam_warmup_prompts=0,
                  timing_note="New pair seconds include preprocessing, model, postprocessing and transfers, no warmup; exclude file writing. Cached Original timings are historical, not a speed comparison.")
    write_json(output/"summary.json",record)
    model = processor = None
    try:
        tick = time.perf_counter()
        model, info = Sam3Model.from_pretrained(model_dir, local_files_only=True, dtype=torch.float32,
                     attn_implementation="eager", output_loading_info=True)
        assert not any(info.get(k) for k in ["missing_keys","mismatched_keys","error_msgs"]), "Incomplete model loading"
        model = model.to(device).eval()
        model.requires_grad_(False)
        processor = Sam3Processor.from_pretrained(model_dir,local_files_only=True)
        sync()
        record.update(model_load_seconds=time.perf_counter()-tick, loading={k:len(v) for k,v in info.items()}, status="running")
        for frame_index,frame in enumerate(record["input_images"],1):
            for branch in record["experiment"]["branches"]:
                input_row = next(x for x in record["images"] if (x["file_name"],x["branch"])==(frame["file_name"],branch["id"]))
                with Image.open(output/input_row["input_file"]) as im:
                    image = im.convert("RGB")
                for category_id,prompt in enumerate(config["prompts"],1):
                    stem = f"{branch['id']}__{Path(frame['file_name']).stem}__{prompt.replace(' ','_')}"
                    panel_file = f"panels/{stem}.png"
                    if reuse_original and branch["id"] == "original":
                        old = next(p for p in cached["pairs"] if (p["file_name"],p["prompt"])==(frame["file_name"],prompt))
                        assert sha256(cached_dir/old["panel_file"]) == cached["artifacts_sha256"][old["panel_file"]]
                        shutil.copyfile(cached_dir/old["panel_file"],output/panel_file)
                        pair = {**old, "panel_file":panel_file, "mask_file":None, "cached":True,
                                "source_summary_sha256":sha256(cached_dir/"summary.json"),
                                "source_run_id":cached["source_run_id"], "source_mask_file":old["mask_file"],
                                "source_mask_sha256":cached["raw_masks_sha256"][old["mask_file"]]}
                        record["cached_pairs_reused"] += 1
                    else:
                        sync(); tick = time.perf_counter()
                        inputs = processor(images=image,text=prompt,return_tensors="pt").to(device)
                        with torch.inference_mode():
                            outputs = model(**inputs)
                            chunks = list(postprocess_chunks(processor,outputs,image.height,image.width,config))
                        masks = np.concatenate([c[0] for c in chunks])
                        boxes = np.concatenate([c[1] for c in chunks])
                        scores = np.concatenate([c[2] for c in chunks])
                        sync(); elapsed = time.perf_counter()-tick
                        predictions = [{"mask":m,"box_xyxy":b.tolist(),"score":float(s),"category_id":category_id,"prompt":prompt}
                                       for m,b,s in zip(masks,boxes,scores)]
                        mask_file = f"masks/{stem}.npz"
                        instances = save_predictions(output/mask_file,predictions,image.height,image.width)
                        prompt_panel(image,masks,boxes,scores,config["display_threshold"]).save(output/panel_file)
                        pair = {"file_name":frame["file_name"],"prompt":prompt,"category_id":category_id,
                                "candidate_count":len(scores),"count_ge_025":int((scores>=.25).sum()),
                                "display_count":int((scores>=config["display_threshold"]).sum()),
                                "max_score":float(scores.max()) if len(scores) else None,"seconds":elapsed,
                                "mask_file":mask_file,"panel_file":panel_file,"instances":instances,"cached":False}
                        record["inference_pairs_executed"] += 1
                        del inputs,outputs,chunks,masks,boxes,scores,predictions,instances
                        clear()
                    pair.update(branch=branch["id"],input_sha256=input_row["input_sha256"])
                    record["pairs"].append(pair)
                    write_json(output/"summary.json",record)
                    print(f"{len(record['pairs']):02d}/80 {branch['id']} {frame['file_name']} {prompt}: {pair['display_count']} shown" + (" [05b cache]" if pair["cached"] else ""),flush=True)
            for prompt in config["prompts"]:
                pairs = [p for p in record["pairs"] if p["file_name"]==frame["file_name"] and p["prompt"]==prompt]
                comparison([output/p["panel_file"] for p in pairs],
                           [f"{p['branch']} | n={p['display_count']}" for p in pairs],
                           f"{frame['file_name']} | {prompt} | score >= {config['display_threshold']} | NOT accuracy",
                           output/"comparisons"/f"{frame_index:02d}_{prompt.replace(' ','_')}.png")
        assert len(record["pairs"]) == len(record["images"])*len(config["prompts"])
        write_csv(output/"counts.csv", [{k:p[k] for k in ["file_name","branch","prompt","candidate_count","count_ge_025","display_count","max_score","seconds","cached"]} for p in record["pairs"]])
        record["status"] = "complete"
        record["artifacts_sha256"] = {str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob("*")) if p.is_file() and p.name!="summary.json"}
        write_json(output/"summary.json",record)
        return record
    except BaseException as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        write_json(output/"summary.json",record)
        raise
    finally:
        del model,processor
        clear()


def load_saved(root, directory, cpu_record=None):
    root, directory = Path(root), Path(directory)
    record = read_json(directory/"summary.json")
    assert record["status"] == "complete" and record["measured_accuracy"] is None
    assert record["experiment"] == read_json(root/"yun_tong/configs/classical_pilot.json")
    assert record["baseline_config"] == read_json(root/"configs/baseline.json")
    assert record["implementation_sha256"] == source_hashes(), "Code changed; saved run is historical"
    assert record["task_sha256"] == sha256(root/record["experiment"]["batch"]/"task.json")
    if cpu_record is not None:
        assert [(x["branch"],x["file_name"],x["input_sha256"]) for x in record["images"]] == [
            (x["branch"],x["file_name"],x["input_sha256"]) for x in cpu_record["images"]]
    for name,digest in record["artifacts_sha256"].items():
        path = (directory/name).resolve()
        assert path.is_relative_to(directory.resolve()) and sha256(path)==digest
    return record


def export_run(run_dir, destination):
    run_dir,destination = Path(run_dir),Path(destination)
    record = read_json(run_dir/"summary.json")
    assert record["status"] == "complete"
    for name,digest in record["artifacts_sha256"].items():
        path = (run_dir/name).resolve()
        assert path.is_relative_to(run_dir.resolve()) and sha256(path)==digest
    destination.mkdir(parents=True,exist_ok=False)
    names = [n for n in record["artifacts_sha256"] if n.startswith("comparisons/") or n in {"counts.csv","image_diagnostics.csv","sanity.json"}]
    for name in names:
        dest = destination/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(run_dir/name,dest)
    record["source_run_id"] = run_dir.name
    record["raw_artifacts_sha256"] = {k:v for k,v in record["artifacts_sha256"].items() if k not in names}
    record["raw_masks_in_repository"] = False
    record["artifacts_sha256"] = {name:sha256(destination/name) for name in names}
    write_json(destination/"summary.json",record)
    print(f"Curated {len(names)} artifacts; raw inputs, per-prompt panels and masks remain local.")
