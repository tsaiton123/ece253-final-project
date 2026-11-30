"""Frozen XReflection RDNet single-image reflection removal on arbitrary RGB images, without GT.

Usage (the shared adapter contract):

    model = ReflectionAI(repo_root, device=device, config=config)
    restored_rgb, diagnostics = model.enhance(rgb_float32)

Only the RDNet architecture files of the pinned XReflection revision are imported. The
package ``__init__`` files (which pull in Lightning, datasets and losses) are bypassed with
temporary stub packages, and the model-zoo downloader is replaced with a local-file check,
so no weights are ever fetched at inference time and random weights are never used.
"""
from __future__ import annotations

import copy
import gc
import importlib.util
from pathlib import Path
import sys
import time
import types

import numpy as np

from sam3_baseline.common import read_json, sha256
from yun_tong.exposure.slot import select_device, synchronize

CONFIG = "gary/configs/reflection_ai.json"
PACKAGE = "xreflection"
ARCH_FILES = ("rdnet/revcol_function", "rdnet/modules_sig", "rdnet/focalnet", "rdnet/classifier")
MULTIPLE = 32


def check_assets(root, config, checkpoints=True):
    root = Path(root)
    source = root / config["source"]["directory"]
    for name, meta in config["source"]["files"].items():
        path = source / name
        if not path.is_file() or sha256(path) != meta["sha256"]:
            raise ValueError(f"Missing/changed pinned XReflection source: {name}. Run scripts/setup_reflection_ai.py.")
    paths = {}
    if checkpoints:
        directory = root / config["checkpoints"]["directory"]
        for name, meta in config["checkpoints"]["files"].items():
            path = directory / name
            if meta["sha256"] == "PENDING" or not path.is_file() or path.stat().st_size != meta["bytes"] \
                    or sha256(path) != meta["sha256"]:
                raise ValueError(f"Missing/changed {name}. Run scripts/setup_reflection_ai.py; random weights are never used.")
            paths[name] = path
    return source, paths


def _local_only(path):
    if path is None:
        return None
    if not Path(path).is_file():
        raise FileNotFoundError(f"Auxiliary RDNet weight not found locally (downloads are disabled): {path}")
    return str(path)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def source_model_class(source):
    """Import the unchanged upstream RDNet class without installing the xreflection package."""
    source = Path(source).resolve() / PACKAGE
    previous = {k: v for k, v in sys.modules.items() if k == PACKAGE or k.startswith(PACKAGE + ".")}
    for key in previous:
        del sys.modules[key]
    try:
        for package in (PACKAGE, f"{PACKAGE}.archs", f"{PACKAGE}.archs.rdnet", f"{PACKAGE}.utils", f"{PACKAGE}.models"):
            stub = types.ModuleType(package)
            stub.__path__ = []
            sys.modules[package] = stub
        _load(f"{PACKAGE}.utils.registry", source / "utils/registry.py")
        zoo = types.ModuleType(f"{PACKAGE}.models.model_zoo")
        zoo.prepare_model_path = _local_only
        sys.modules[zoo.__name__] = zoo
        for name in ARCH_FILES:
            _load(f"{PACKAGE}.archs.{name.replace('/', '.')}", source / "archs" / f"{name}.py")
        return _load(f"{PACKAGE}.archs.rdnet_arch", source / "archs/rdnet_arch.py").RDNet
    finally:
        for key in [k for k in sys.modules if k == PACKAGE or k.startswith(PACKAGE + ".")]:
            del sys.modules[key]
        sys.modules.update(previous)


def generator_weights(payload):
    """Extract net_g weights from a Lightning checkpoint (or a plain/params state dict)."""
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    for key in ("params_ema", "params"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
    if any(k.startswith("net_g.") for k in state):
        return {k[len("net_g."):]: v for k, v in state.items() if k.startswith("net_g.")}, "net_g"
    return dict(state), "plain"


def pad_to_multiple(tensor, multiple=MULTIPLE):
    import torch.nn.functional as F
    h, w = tensor.shape[-2:]
    padding = (0, (-w) % multiple, 0, (-h) % multiple)
    if (padding[1] and padding[1] >= w) or (padding[3] and padding[3] >= h):
        raise ValueError(f"Image too small for reflect padding to a multiple of {multiple}")
    return F.pad(tensor, padding, mode="reflect"), padding


class ReflectionAI:
    def __init__(self, root, device="auto", config=None):
        import torch
        self.config = config or read_json(Path(root) / CONFIG)
        source, paths = check_assets(root, self.config)
        self.device = select_device(device)
        torch.manual_seed(self.config["seed"])
        model_class = source_model_class(source)
        network = copy.deepcopy(self.config["architecture"]["network_g"])  # RDNet reverses `channels` in place
        # The checkpoint's net_g state already holds the backbone and classifier weights,
        # so the separate auxiliary initialisers are skipped; the strict load covers every key.
        model = model_class(**network, pretrained_models={})
        payload = torch.load(paths["rdnet-26.4849.ckpt"], map_location="cpu", weights_only=True, mmap=True)
        weights, layout = generator_weights(payload)
        result = model.load_state_dict(weights, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError("Checkpoint did not strictly match the RDNet architecture")
        self.model = model.eval().requires_grad_(False).to(device=self.device, dtype=torch.float32)
        self.details = {"method": self.config["method"], "device": self.device, "precision": "float32",
            "training": False, "parameters": sum(p.numel() for p in self.model.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "source_revision": self.config["source"]["revision"], "checkpoint_layout": layout,
            "checkpoint_sha256": {n: self.config["checkpoints"]["files"][n]["sha256"] for n in paths},
            "strict_checkpoint_load": True}
        del payload, weights
        gc.collect()

    def enhance(self, rgb):
        import torch
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.float32 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected H x W x 3 RGB float32")
        if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError("RGB must be finite in [0,1]")
        begin = time.perf_counter()
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0).to(self.device)
        x, padding = pad_to_multiple(x)
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        synchronize(self.device)
        tick = time.perf_counter()
        with torch.inference_mode():
            _, outputs = self.model(x)
            final = outputs[-1]
        synchronize(self.device)
        seconds = time.perf_counter() - tick
        h, w = rgb.shape[:2]
        raw = final[0, :3, :h, :w].permute(1, 2, 0).float().cpu().numpy()
        reflection = final[0, 3:6, :h, :w].float().cpu().numpy()
        del x, outputs, final
        if raw.shape != rgb.shape or not np.isfinite(raw).all():
            raise RuntimeError("RDNet produced invalid output pixels or dimensions")
        stats = {"model_seconds": seconds, "padding_lrtb": list(padding),
                 "raw_min": float(raw.min()), "raw_max": float(raw.max()),
                 "preclip_below_zero_channel_fraction": float((raw < 0).mean()),
                 "preclip_above_one_channel_fraction": float((raw > 1).mean()),
                 "mean_abs_change": float(np.abs(np.clip(raw, 0, 1) - rgb).mean()),
                 "reflection_layer_mean": float(reflection.mean()),
                 "device": self.device, "resized": False, "tiled": False}
        if self.device == "cuda":
            stats["cuda_peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 1024**2
        result = np.clip(raw, 0, 1).copy()
        stats["end_to_end_seconds"] = time.perf_counter() - begin
        return result, stats

    def release(self):
        """Free device memory before SAM 3 is loaded."""
        import torch
        self.model = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()


def backend_check(root, model):
    """Real-checkpoint CPU/device agreement and repeatability on an odd-sized synthetic image."""
    rgb = np.random.default_rng(253).random((37, 45, 3), dtype=np.float32)
    first, stats = model.enhance(rgb)
    second, _ = model.enhance(rgb)
    repeated = float(np.abs(first - second).max())
    if model.device == "cpu":
        maximum = 0.0
    else:
        cpu = ReflectionAI(root, "cpu", model.config)
        reference, _ = cpu.enhance(rgb)
        maximum = float(np.abs(reference - first).max())
        cpu.release()
        del cpu
        gc.collect()
    tolerance = model.config["backend_validation_tolerance"]
    if maximum > tolerance or repeated > tolerance or stats["padding_lrtb"] != [0, 19, 0, 27]:
        raise RuntimeError(f"Backend validation failed: CPU difference {maximum}, repeat {repeated}")
    return {"status": "passed", "synthetic_shape_hwc": list(rgb.shape), "padding_lrtb": stats["padding_lrtb"],
            "cpu_device_max_abs_difference": maximum, "repeat_max_abs_difference": repeated,
            "tolerance": tolerance, "model_calls": 2 if model.device == "cpu" else 3,
            "purpose": "Backend/geometry validation and small warmup; not a research metric"}
