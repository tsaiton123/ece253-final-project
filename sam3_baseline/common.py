from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


class BaselineError(RuntimeError):
    """An actionable error, without silently substituting predictions."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text())


def new_output(path: Path) -> Path:
    path = path.resolve()
    if path.exists():
        raise BaselineError(f"Output already exists; choose a new directory: {path}")
    path.mkdir(parents=True)
    return path


def command(args: list[str]) -> str:
    try:
        result = subprocess.run(args, capture_output=True, text=True, check=True)
    except FileNotFoundError as exc:
        raise BaselineError(f"Missing executable: {args[0]}") from exc
    except subprocess.CalledProcessError as exc:
        raise BaselineError(f"{args[0]} failed:\n{exc.stderr[-4000:]}") from exc
    return result.stdout


def environment() -> dict:
    packages = {}
    for name in ("numpy", "Pillow", "torch", "torchvision", "transformers", "huggingface_hub", "safetensors"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "implementation_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
