"""Fetch the pinned XReflection RDNet source files and verify the three RDNet checkpoints."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "gary/configs/reflection_ai.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, destination, expected):
    if destination.exists():
        if sha(destination) != expected:
            raise ValueError(f"Existing file hash differs: {destination}; keep it separately before retrying.")
        return "existing"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "ECE253-ReflectionAI-Setup/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
        if sha(temporary) != expected:
            raise ValueError(f"Download hash mismatch: {destination.name}; check whether the official asset changed.")
        temporary.replace(destination)
        return "downloaded"
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-checkpoints", action="store_true", help="Fetch and verify source files only")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    source = config["source"]
    raw = f"https://raw.githubusercontent.com/{source['repository'].removeprefix('https://github.com/')}/{source['revision']}/"
    for name, meta in source["files"].items():
        download(raw + name, ROOT / source["directory"] / name, meta["sha256"])
    print(f"Verified {len(source['files'])} pinned source files at {source['revision'][:8]}.")
    if args.skip_checkpoints:
        return
    checkpoints = config["checkpoints"]
    for name, meta in checkpoints["files"].items():
        if meta["sha256"] == "PENDING":
            raise ValueError(f"Checkpoint hash for {name} is not pinned in {CONFIG.name}")
        state = download(checkpoints["base_url"] + name, ROOT / checkpoints["directory"] / name, meta["sha256"])
        print(f"{name}: {state}, sha256 verified")
    print("Verified pinned XReflection RDNet source and checkpoints. No training was performed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Reflection AI setup failed: {exc}")
