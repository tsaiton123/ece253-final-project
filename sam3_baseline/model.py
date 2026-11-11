from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .common import BaselineError, environment, read_json, sha256, write_json
from .categories import LABEL_SCHEMA, PROMPTS

MODEL_ID = "facebook/sam3"
MODEL_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"


def normalized_arrays(result: dict, height: int, width: int):
    # Convert on-device before copying: HF returns int64 binary masks, which
    # otherwise require eight times as much host memory during transfer.
    masks = result["masks"].detach().bool().cpu().numpy()
    boxes = result["boxes"].detach().float().cpu().numpy()
    scores = result["scores"].detach().float().cpu().numpy()
    # HF skips interpolation when no instances survive; its empty masks can
    # retain the decoder resolution. Normalize the empty shape, not nonempty masks.
    if len(scores) == 0 and masks.size == 0:
        masks = np.empty((0, height, width), dtype=bool)
    if masks.shape != (len(scores), height, width) or boxes.shape != (len(scores), 4):
        raise BaselineError("Unexpected SAM 3 output dimensions")
    if not np.isfinite(scores).all() or not np.isfinite(boxes).all():
        raise BaselineError("SAM 3 produced non-finite outputs")
    if np.any((scores < 0) | (scores > 1)):
        raise BaselineError("SAM 3 produced invalid confidence scores")
    return masks, boxes, scores


def postprocess_chunks(processor, outputs, height: int, width: int, config: dict):
    """Bound high-resolution mask memory without changing query order or scores."""
    chunk_size = config.get("mask_postprocess_chunk_size", 16)
    for start in range(0, outputs.pred_logits.shape[1], chunk_size):
        stop = start + chunk_size
        chunk = SimpleNamespace(
            pred_logits=outputs.pred_logits[:, start:stop],
            pred_boxes=outputs.pred_boxes[:, start:stop],
            pred_masks=outputs.pred_masks[:, start:stop],
            presence_logits=outputs.presence_logits,
        )
        result = processor.post_process_instance_segmentation(
            chunk, threshold=config["candidate_threshold"],
            mask_threshold=config["mask_threshold"], target_sizes=[(height, width)],
        )[0]
        arrays = normalized_arrays(result, height, width)
        # Avoid retaining the previous high-resolution device tensors while
        # the next chunk's interpolation is being allocated.
        del result, chunk
        yield arrays


def validate_config(config: dict) -> None:
    if config.get("model_id") != MODEL_ID or config.get("model_revision") != MODEL_REVISION:
        raise BaselineError("This baseline pins facebook/sam3 and its recorded revision")
    if config.get("prompts") != PROMPTS:
        raise BaselineError(f"Baseline prompts must remain {PROMPTS}")
    if config.get("label_schema") != LABEL_SCHEMA:
        raise BaselineError(f"Baseline label schema must be {LABEL_SCHEMA}")
    for key in ("candidate_threshold", "mask_threshold", "display_threshold"):
        value = config.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise BaselineError(f"Invalid {key}: expected finite value in [0,1]")
    if config["candidate_threshold"] > config["display_threshold"]:
        raise BaselineError("Display threshold must be >= candidate threshold")
    if config.get("precision") != "float32" or config.get("attention") != "eager" or config.get("extra_nms") != "none":
        raise BaselineError("v1 fixes FP32, eager attention and no additional NMS")
    if not isinstance(config.get("warmup_frames"), int) or config["warmup_frames"] < 0:
        raise BaselineError("warmup_frames must be a nonnegative integer")
    if not isinstance(config.get("seed"), int):
        raise BaselineError("seed must be an integer")
    chunk_size = config.get("mask_postprocess_chunk_size", 16)
    if not isinstance(chunk_size, int) or not 1 <= chunk_size <= 256:
        raise BaselineError("mask_postprocess_chunk_size must be an integer in [1,256]")


def download_model(output: Path) -> dict:
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise BaselineError("Install the inference dependencies first (see README)") from exc
    try:
        # Check gated access before creating a model directory or downloading large files.
        HfApi().auth_check(repo_id=MODEL_ID, repo_type="model")
        if output.exists():
            raise BaselineError(f"Model output already exists: {output}; choose a new directory")
        snapshot_download(
            repo_id=MODEL_ID, revision=MODEL_REVISION, local_dir=str(output),
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
        )
    except BaselineError:
        raise
    except Exception as exc:
        # Do not echo authorization headers or token values from arbitrary library errors.
        raise BaselineError(
            f"SAM 3 download/access failed ({type(exc).__name__}). Request access at "
            "https://huggingface.co/facebook/sam3, then authenticate with `hf auth login` "
            "using an approved read token. Tokens must not be pasted into project files."
        ) from exc
    weights = sorted(output.glob("*.safetensors"))
    if not weights:
        raise BaselineError("Download did not provide Transformers safetensors weights")
    files = {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()}
    provenance = {"model_id": MODEL_ID, "revision": MODEL_REVISION, "files_sha256": files}
    write_json(output / "baseline_model.json", provenance)
    return provenance


def check_model_files(directory: Path) -> dict:
    marker = directory / "baseline_model.json"
    if not marker.is_file():
        raise BaselineError(f"Missing verified SAM 3 snapshot: {directory}. Run download-model after obtaining access; no substitute predictions will be produced.")
    provenance = read_json(marker)
    if provenance.get("model_id") != MODEL_ID or provenance.get("revision") != MODEL_REVISION:
        raise BaselineError("Checkpoint provenance does not match the pinned SAM 3 revision")
    hashes = provenance.get("files_sha256", {})
    if "config.json" not in hashes or not any(name.endswith(".safetensors") for name in hashes):
        raise BaselineError("Incomplete model snapshot manifest")
    for name, digest in hashes.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file() or sha256(path) != digest:
            raise BaselineError(f"Model file missing or changed: {name}")
    return provenance


def doctor(model_dir: Path | None = None) -> dict:
    result = environment()
    result.update({"model_id": MODEL_ID, "revision": MODEL_REVISION, "inference_ready": False})
    if importlib.util.find_spec("torch") is None:
        result["blocker"] = "PyTorch is not installed"
        return result
    try:
        import torch
        from transformers import Sam3Model, Sam3Processor  # noqa: F401
        result["cuda_available"] = torch.cuda.is_available()
        result["mps_available"] = torch.backends.mps.is_available()
        result["sam3_classes_importable"] = True
        result["automatic_device"] = "cuda" if result["cuda_available"] else "cpu"
        result["mps_note"] = "Explicit opt-in; confirm model inference on the target host. This device check alone is not an inference test."
    except Exception as exc:
        result["blocker"] = f"Model dependencies cannot be imported: {type(exc).__name__}: {exc}"
        return result
    if model_dir is None:
        result["blocker"] = "No verified local checkpoint supplied"
    else:
        try:
            check_model_files(model_dir)
            result["inference_ready"] = True
            result["readiness_scope"] = "Dependencies and model hashes checked; actual inference still requires a smoke run"
        except BaselineError as exc:
            result["blocker"] = str(exc)
    return result


class Sam3Segmenter:
    """Text-only, independent-frame SAM 3 through Meta's documented HF integration."""

    def __init__(self, model_dir: Path, config: dict, device: str):
        validate_config(config)
        self.provenance = check_model_files(model_dir)
        try:
            import torch
            from transformers import Sam3Model, Sam3Processor
        except ImportError as exc:
            raise BaselineError("Install inference dependencies before running SAM 3") from exc
        self.torch = torch
        self.config = config
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cuda" and not torch.cuda.is_available():
            raise BaselineError("CUDA requested but unavailable; use CPU or an available CUDA host")
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise BaselineError("MPS requested but unavailable in this process")
        torch.manual_seed(config["seed"])
        if self.device == "cuda":
            torch.cuda.manual_seed_all(config["seed"])
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
        self.processor = Sam3Processor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = Sam3Model.from_pretrained(
            str(model_dir), local_files_only=True, dtype=torch.float32,
            attn_implementation="eager", use_safetensors=True,
        ).to(self.device).eval()
        self.model.requires_grad_(False)
        self.details = {
            "backend": "transformers.Sam3Model", "device": self.device,
            "device_name": torch.cuda.get_device_name() if self.device == "cuda" else self.device,
            "precision": "float32", "model_provenance": self.provenance,
            "processor": self.processor.image_processor.to_dict(),
            "temporal_tracking": False, "extra_nms": "none",
            "mask_postprocess_chunk_size": config.get("mask_postprocess_chunk_size", 16),
            "mps_cache_policy": "release unused cache after each prompt" if self.device == "mps" else "default",
        }

    def synchronize(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        elif self.device == "mps":
            self.torch.mps.synchronize()

    def predict(self, image) -> list[dict]:
        predictions = []
        with self.torch.inference_mode():
            for category_id, prompt in enumerate(self.config["prompts"], 1):
                # Process sequentially to keep peak memory bounded. No image-feature cache in v1.
                inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
                outputs = self.model(**inputs)
                del inputs
                for masks, boxes, scores in postprocess_chunks(self.processor, outputs, image.height, image.width, self.config):
                    for mask, box, score in zip(masks, boxes, scores):
                        predictions.append({"category_id": category_id, "prompt": prompt,
                                            "score": float(score), "box_xyxy": box.tolist(), "mask": mask})
                del outputs
                if self.device == "mps":
                    self.torch.mps.empty_cache()
        return predictions
