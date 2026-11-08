from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .common import BaselineError, write_json

ROOT = Path(__file__).resolve().parents[1]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ECE 253: fixed text-prompt SAM 3 baseline on independently sampled video frames")
    sub = p.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="Read source video metadata without inference")
    inspect.add_argument("--input", type=Path, required=True)
    inspect.add_argument("--output", type=Path)
    prep = sub.add_parser("prepare", help="Normalize once to lossless PNGs and make a silent sampled-frame preview")
    prep.add_argument("--input", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--start", type=float, default=0)
    prep.add_argument("--duration", type=float, default=10)
    prep.add_argument("--sample-fps", type=float, default=1)
    prep.add_argument("--max-edge", type=int, default=1280)
    prep.add_argument("--color-policy", choices=["strict", "hdr-to-sdr", "assume-bt709-limited"], default="strict")
    prep.add_argument("--hdr-peak-nits", type=float, default=1000)
    prep.add_argument("--source-id")
    prep.add_argument("--split", choices=["unassigned", "development", "test", "demo"], default="unassigned")
    doc = sub.add_parser("doctor", help="Check installed dependencies, devices and optional local checkpoint")
    doc.add_argument("--model-dir", type=Path)
    doc.add_argument("--output", type=Path)
    download = sub.add_parser("download-model", help="Download the pinned gated SAM 3 snapshot after HF approval/login")
    download.add_argument("--model-dir", type=Path, default=ROOT / "models" / "sam3")
    run = sub.add_parser("run", help="Run genuine SAM 3 inference; never falls back to dummy masks")
    run.add_argument("--prepared", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--model-dir", type=Path, default=ROOT / "models" / "sam3")
    run.add_argument("--config", type=Path, default=ROOT / "configs" / "baseline.json")
    run.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    run.add_argument("--max-frames", type=int)
    render = sub.add_parser("render", help="Change only the visualization threshold of an existing complete run")
    render.add_argument("--run-dir", type=Path, required=True)
    render.add_argument("--prepared", type=Path)
    render.add_argument("--output", type=Path, required=True)
    render.add_argument("--threshold", type=float, default=0.5)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    # Keep caches and optional login tokens in the ignored project cache by default.
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        if args.command == "inspect":
            from .media import inspect_video
            result = inspect_video(args.input)
        elif args.command == "prepare":
            from .media import prepare
            result = {"prepared_dir": str(prepare(args)), "model_inference_performed": False}
        elif args.command == "doctor":
            from .model import doctor
            result = doctor(args.model_dir)
        elif args.command == "download-model":
            from .model import download_model
            result = download_model(args.model_dir.resolve())
        elif args.command == "run":
            from .pipeline import run
            result = {"run_dir": str(run(args))}
        else:
            from .pipeline import render
            result = {"render_dir": str(render(args))}
        if args.command in ("inspect", "doctor") and args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (BaselineError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted; incomplete output must not be treated as a completed run", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
