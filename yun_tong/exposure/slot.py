"""Frozen official Exposure-slot inference on arbitrary RGB images, without GT."""
from __future__ import annotations

import gc
import importlib.util
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from sam3_baseline.common import read_json, sha256

CONFIG = "yun_tong/configs/exposure_slot_demo.json"


def check_assets(root, config):
    root = Path(root)
    source = root / config["source"]["directory"]
    for name, meta in config["source"]["files"].items():
        path = source / name
        if not path.is_file() or sha256(path) != meta["sha256"]:
            raise ValueError(f"Missing/changed pinned Exposure-slot source: {name}. Run scripts/setup_exposure_slot.py.")
    checkpoint = root / config["checkpoint"]["relative_path"]
    if not checkpoint.is_file() or sha256(checkpoint) != config["checkpoint"]["sha256"]:
        raise ValueError("Missing/changed MSEC_level2.pth. Run scripts/setup_exposure_slot.py; random weights are never used.")
    return source, checkpoint


def source_model_class(source):
    """Import the unchanged upstream module without leaving its generic config package installed."""
    source = Path(source).resolve()
    previous = {key: value for key, value in sys.modules.items() if key == "config" or key.startswith("config.")}
    for key in previous:
        del sys.modules[key]
    sys.path.insert(0, str(source))
    try:
        spec = importlib.util.spec_from_file_location("_ece253_exposure_slot_level2", source / "network_level2.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Slot_model
    finally:
        sys.path.remove(str(source))
        for key in list(sys.modules):
            if key == "config" or key.startswith("config."):
                del sys.modules[key]
        sys.modules.update(previous)


def select_device(requested=None):
    import torch
    if requested is None or requested == "auto":
        return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable in this process.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this process.")
    if requested not in {"cpu", "mps", "cuda"}:
        raise ValueError("Use cpu, mps, cuda or auto")
    return requested


def synchronize(device):
    import torch
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def pad_to_four(tensor):
    import torch.nn.functional as F
    h, w = tensor.shape[-2:]
    if min(h, w) < 4:
        raise ValueError("Exposure-slot requires both image dimensions >= 4")
    padding = (0, (-w) % 4, 0, (-h) % 4)
    return F.pad(tensor, padding, mode="reflect"), padding


class ExposureSlot:
    def __init__(self, root, device="auto", config=None):
        import torch
        self.config = config or read_json(Path(root) / CONFIG)
        source, checkpoint = check_assets(root, self.config)
        self.device = select_device(device)
        torch.manual_seed(self.config["seed"])
        model_class = source_model_class(source)
        model = model_class(SimpleNamespace(device=self.device))
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        result = model.load_state_dict(payload["model"], strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError("Checkpoint did not strictly match the official model")
        self.model = model.eval().requires_grad_(False).to(device=self.device, dtype=torch.float32)
        self.details = {"device": self.device, "precision": "float32", "training": False,
            "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "source_revision": self.config["source"]["revision"],
            "checkpoint_sha256": sha256(checkpoint), "strict_checkpoint_load": True}
        del payload
        gc.collect()

    def enhance(self, rgb):
        import torch
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.float32 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected H x W x 3 RGB float32")
        if min(rgb.shape[:2]) < 4 or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError("RGB must be finite in [0,1], with dimensions >= 4")
        begin = time.perf_counter()
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0).to(self.device)
        x, padding = pad_to_four(x)
        synchronize(self.device)
        tick = time.perf_counter()
        with torch.inference_mode():
            # This is the official inference call. The second input is an unused
            # auxiliary reconstruction placeholder, not a clean-image GT target.
            prediction, _, auxiliary_loss = self.model(x, x, inference=True)
        synchronize(self.device)
        seconds = time.perf_counter() - tick
        raw = prediction[0, :, :rgb.shape[0], :rgb.shape[1]].permute(1, 2, 0).float().cpu().numpy()
        if raw.shape != rgb.shape or not np.isfinite(raw).all():
            raise RuntimeError("Exposure-slot produced invalid output pixels or dimensions")
        stats = {"model_seconds": seconds, "padding_lrtb": list(padding),
                 "raw_min": float(raw.min()), "raw_max": float(raw.max()),
                 "preclip_below_zero_channel_fraction": float((raw < 0).mean()),
                 "preclip_above_one_channel_fraction": float((raw > 1).mean()),
                 "auxiliary_loss": float(auxiliary_loss.cpu()),
                 "device": self.device, "resized": False, "tiled": False}
        result = np.clip(raw, 0, 1).copy()
        stats["end_to_end_seconds"] = time.perf_counter() - begin
        if self.device == "mps":
            stats["mps_driver_allocated_after_MiB"] = torch.mps.driver_allocated_memory() / 1024**2
        return result, stats


def backend_check(root, segmenter):
    """Real-checkpoint CPU/device agreement on an odd-sized synthetic image."""
    import torch
    rgb = np.random.default_rng(253).random((33, 49, 3), dtype=np.float32)
    cpu = ExposureSlot(root, "cpu", segmenter.config)
    reference, _ = cpu.enhance(rgb)
    first, stats = segmenter.enhance(rgb)
    second, _ = segmenter.enhance(rgb)
    maximum = float(np.abs(reference - first).max())
    repeated = float(np.abs(first - second).max())
    tolerance = segmenter.config["backend_validation_tolerance"]
    if maximum > tolerance or repeated > tolerance or stats["padding_lrtb"] != [0, 3, 0, 3]:
        raise RuntimeError(f"Backend validation failed: CPU difference {maximum}, repeat {repeated}")
    del cpu
    gc.collect()
    if segmenter.device == "mps":
        torch.mps.empty_cache()
    return {"status": "passed", "synthetic_shape_hwc": list(rgb.shape), "padding_lrtb": stats["padding_lrtb"],
            "cpu_device_max_abs_difference": maximum, "repeat_max_abs_difference": repeated,
            "tolerance": tolerance, "model_calls": 3, "purpose": "Backend/geometry validation and small warmup; not a research metric"}
