from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

from PIL import Image

from .common import BaselineError, environment, new_output, read_json, sha256, write_json
from .media import encode_preview, load_frames
from .model import Sam3Segmenter, validate_config
from .results import load_predictions, overlay, save_predictions


def run(args) -> Path:
    config = read_json(args.config)
    validate_config(config)
    if args.max_frames is not None and args.max_frames <= 0:
        raise BaselineError("max-frames must be positive")
    prepared = args.prepared.resolve()
    manifest = load_frames(prepared)
    frames = manifest["frames"][:args.max_frames]
    output = new_output(args.output)
    write_json(output / "status.json", {"status": "loading_model", "completed_frames": 0})
    write_json(output / "config_resolved.json", config)
    write_json(output / "input_manifest.json", manifest)
    write_json(output / "environment.json", environment())
    summary = {
        "status": "loading_model", "prepared_dir": str(prepared), "source_id": manifest["source_id"],
        "input_group": manifest["input_group"], "split": manifest["split"],
        "input_manifest_sha256": sha256(prepared / "manifest.json"),
        "requested_frames": len(frames), "completed_frames": 0,
        "temporal_tracking": False, "instance_id_scope": "one frame only",
        "accuracy": None, "accuracy_note": "No human ground truth supplied; no mAP/precision/recall is claimed",
        "display_threshold_status": "uncalibrated visualization setting; not a validated precision/recall operating point",
        "timing_scope": f"image/text preprocessing + {len(config['prompts'])} sequential prompts + postprocessing + CPU/device transfers; image file reads, model loading, NPZ/JSON/PNG writing and video encoding excluded",
    }
    write_json(output / "summary.json", summary)
    try:
        load_start = time.perf_counter()
        segmenter = Sam3Segmenter(args.model_dir.resolve(), config, args.device)
        summary["model_load_seconds"] = time.perf_counter() - load_start
        summary["model"] = segmenter.details
        write_json(output / "summary.json", summary)
        warmup_start = time.perf_counter()
        for row in frames[:config["warmup_frames"]]:
            with Image.open(prepared / row["file"]) as im:
                segmenter.predict(im.convert("RGB"))
        segmenter.synchronize()
        summary["warmup_frames"] = min(len(frames), config["warmup_frames"])
        summary["warmup_seconds"] = time.perf_counter() - warmup_start
        if segmenter.device == "cuda":
            segmenter.torch.cuda.reset_peak_memory_stats()
        (output / "masks").mkdir()
        (output / "overlays").mkdir()
        timings = []
        class_counts = {prompt: 0 for prompt in config["prompts"]}
        end_to_end_start = time.perf_counter()
        write_json(output / "status.json", {"status": "running", "completed_frames": 0})
        with (output / "predictions.jsonl").open("w") as predictions_file, (output / "timing.csv").open("w", newline="") as timing_file:
            writer = csv.DictWriter(timing_file, fieldnames=["frame_index", "source_sample_time_seconds", "process_ms", "candidate_count", "display_count"])
            writer.writeheader()
            for row in frames:
                with Image.open(prepared / row["file"]) as im:
                    image = im.convert("RGB")
                segmenter.synchronize()
                begin = time.perf_counter()
                predictions = segmenter.predict(image)
                segmenter.synchronize()
                elapsed_ms = (time.perf_counter() - begin) * 1000
                timings.append(elapsed_ms)
                stem = f'{row["frame_index"]:06d}'
                mask_file = f"masks/{stem}.npz"
                instances = save_predictions(output / mask_file, predictions, image.height, image.width)
                record = {"image_id": row["image_id"], "frame_index": row["frame_index"],
                          "source_sample_time_seconds": row["source_sample_time_seconds"],
                          "width": image.width, "height": image.height, "frame_sha256": row["sha256"],
                          "mask_file": mask_file, "instances": instances}
                predictions_file.write(json.dumps(record, allow_nan=False) + "\n")
                predictions_file.flush()
                displayed = [p for p in predictions if p["score"] >= config["display_threshold"]]
                for p in displayed:
                    class_counts[p["prompt"]] += 1
                writer.writerow({"frame_index": row["frame_index"],
                                 "source_sample_time_seconds": row["source_sample_time_seconds"],
                                 "process_ms": elapsed_ms, "candidate_count": len(predictions), "display_count": len(displayed)})
                timing_file.flush()
                overlay(image, predictions, config["display_threshold"], "SAM 3 / independent frames").save(output / "overlays" / f"{stem}.png")
                summary["completed_frames"] += 1
                write_json(output / "status.json", {"status": "running", "completed_frames": summary["completed_frames"]})
                print(f'{summary["completed_frames"]}/{len(frames)} frames | candidates={len(predictions)} | {elapsed_ms:.0f} ms', flush=True)
        encode_preview(output / "overlays", output / "segmentation.mp4", manifest["sample_fps"])
        summary.update({
            "status": "complete", "process_ms_mean": statistics.mean(timings),
            "process_ms_median": statistics.median(timings),
            "processing_and_output_seconds": time.perf_counter() - end_to_end_start,
            "displayed_instances_across_frames": class_counts,
            "count_note": "Frame-level detections, not unique tracked objects or accuracy",
            "peak_cuda_allocated_bytes": segmenter.torch.cuda.max_memory_allocated() if segmenter.device == "cuda" else None,
        })
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": "complete", "completed_frames": len(frames), "model_inference_performed": True})
    except (Exception, KeyboardInterrupt) as exc:
        state = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        summary.update({"status": state, "error_type": type(exc).__name__, "error": str(exc) or "Interrupted by operator"})
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": state, "completed_frames": summary["completed_frames"], "error": summary["error"]})
        raise
    return output


def render(args) -> Path:
    if not 0 <= args.threshold <= 1:
        raise BaselineError("threshold must be in [0,1]")
    run_dir = args.run_dir.resolve()
    summary = read_json(run_dir / "summary.json")
    if summary["status"] != "complete":
        raise BaselineError("Cannot render an incomplete/failed run")
    config = read_json(run_dir / "config_resolved.json")
    if args.threshold < config["candidate_threshold"]:
        raise BaselineError("Cannot display candidates below the cutoff saved during inference")
    prepared = args.prepared.resolve() if args.prepared else Path(summary["prepared_dir"])
    manifest = load_frames(prepared)
    if sha256(prepared / "manifest.json") != summary["input_manifest_sha256"]:
        raise BaselineError("Prepared manifest does not match the inference run")
    output = new_output(args.output)
    (output / "overlays").mkdir()
    rows = {row["frame_index"]: row for row in manifest["frames"]}
    count = 0
    with (run_dir / "predictions.jsonl").open() as records:
        for line in records:
            record = json.loads(line)
            row = rows[record["frame_index"]]
            predictions = load_predictions(run_dir / record["mask_file"], config["prompts"])
            with Image.open(prepared / row["file"]) as im:
                overlay(im, predictions, args.threshold, "SAM 3 / independent frames").save(output / "overlays" / f'{count:06d}.png')
            count += 1
    encode_preview(output / "overlays", output / "segmentation.mp4", manifest["sample_fps"])
    write_json(output / "render.json", {"run_dir": str(run_dir), "display_threshold": args.threshold,
                                       "frames": count, "predictions_modified": False})
    return output
