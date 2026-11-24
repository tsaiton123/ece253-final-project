"""Fetch the pinned official Exposure-slot source and MSEC 2-level checkpoint."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, destination, expected):
    if destination.exists():
        if sha(destination) != expected:
            raise ValueError(f"Existing asset hash differs: {destination.name}; keep it separately before retrying.")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "ECE253-ExposureSlot-Setup/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024*1024)
        if sha(temporary) != expected:
            raise ValueError(f"Download hash mismatch: {destination.name}; check whether the official asset changed.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-archive", type=Path, help="Optional locally downloaded official ZIP")
    args = parser.parse_args()
    config = json.loads((ROOT / "yun_tong/configs/exposure_slot_demo.json").read_text())
    source = ROOT / config["source"]["directory"]
    for name, meta in config["source"]["files"].items():
        download(meta["url"], source / name, meta["sha256"])
    meta = config["checkpoint"]
    checkpoint = ROOT / meta["relative_path"]
    if checkpoint.exists():
        if sha(checkpoint) != meta["sha256"]:
            raise ValueError("Existing MSEC checkpoint does not match the pinned hash")
    else:
        archive = args.checkpoint_archive or checkpoint.parent / "Exposure-slot_ckpt.zip"
        if args.checkpoint_archive:
            if sha(archive) != meta["archive_sha256"]:
                raise ValueError("Local archive does not match the official pinned ZIP")
        else:
            # The authors' public OneDrive link serves HTML without download=1.
            download(meta["source_url"] + "&download=1", archive, meta["archive_sha256"])
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = checkpoint.with_name(checkpoint.name + ".partial")
        try:
            with zipfile.ZipFile(archive) as bundle, bundle.open(meta["archive_member"]) as src, temporary.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if sha(temporary) != meta["sha256"]:
                raise ValueError("Extracted MSEC checkpoint hash mismatch")
            temporary.replace(checkpoint)
        finally:
            temporary.unlink(missing_ok=True)
    print("Verified pinned official source and MSEC_level2.pth. No training was performed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        sys.exit(f"Exposure-slot setup failed: {exc}")
