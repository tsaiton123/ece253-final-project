from __future__ import annotations

import math
from pathlib import Path

from PIL import Image

from .common import BaselineError, command, environment, new_output, read_json, sha256, write_json


def inspect_video(path: Path) -> dict:
    import json

    if not path.is_file():
        raise BaselineError(f"Video not found: {path}")
    raw = json.loads(command(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]))
    stream = next((s for s in raw["streams"] if s["codec_type"] == "video"), None)
    if stream is None:
        raise BaselineError("Input has no video stream")
    keys = ("codec_name", "width", "height", "pix_fmt", "color_range", "color_space",
            "color_transfer", "color_primaries", "sample_aspect_ratio", "r_frame_rate",
            "avg_frame_rate", "duration", "nb_frames")
    metadata = {key: stream.get(key) for key in keys}
    metadata["duration"] = float(stream.get("duration", raw["format"].get("duration", 0)))
    metadata["rotation"] = 0
    metadata["dolby_vision"] = None
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            metadata["rotation"] = side["rotation"]
        if side.get("side_data_type") == "DOVI configuration record":
            metadata["dolby_vision"] = side
    metadata["has_audio"] = any(s["codec_type"] == "audio" for s in raw["streams"])
    # Deliberately omit unrelated camera/GPS tags from experiment artifacts.
    return metadata


def color_filter(meta: dict, policy: str, peak_nits: float) -> tuple[str, str, dict]:
    transfer = meta.get("color_transfer")
    hdr = transfer in ("arib-std-b67", "smpte2084")
    dv = meta.get("dolby_vision")
    if dv and not (transfer == "arib-std-b67" and dv.get("dv_profile") == 8
                   and dv.get("dv_bl_signal_compatibility_id") == 4
                   and dv.get("el_present_flag") == 0):
        raise BaselineError("Unsupported Dolby Vision input; this pipeline only handles HLG-compatible profile 8.4 base layers")
    if policy == "assume-bt709-limited":
        if hdr or dv:
            raise BaselineError("An SDR metadata override cannot be used on HDR/Dolby Vision input")
        primaries, transfer, matrix, value_range = "bt709", "bt709", "bt709", "limited"
    else:
        primaries, matrix = meta.get("color_primaries"), meta.get("color_space")
        value_range = {"tv": "limited", "pc": "full"}.get(meta.get("color_range"))
    if hdr:
        if policy != "hdr-to-sdr":
            raise BaselineError("HDR input requires explicit --color-policy hdr-to-sdr; do not decode HLG as SDR")
        if primaries != "bt2020" or matrix != "bt2020nc" or value_range is None:
            raise BaselineError("HDR conversion requires explicit BT.2020/nonconstant-luminance/range metadata")
        filters = (
            f"zscale=pin=bt2020:tin={transfer}:min=bt2020nc:rin={value_range}:t=linear:npl=100,"
            "format=gbrpf32le,zscale=p=bt709,"
            f"tonemap=tonemap=hable:desat=0:peak={peak_nits / 100:g},"
            "zscale=t=bt709:m=gbr:r=full,format=gbrp,format=rgb24"
        )
        return filters, "hdr_derived", {
            "tone_mapper": "hable", "source_peak_nits_assumption": peak_nits,
            "reference_white_nits": 100, "desaturation": 0,
            "dolby_vision_handling": "software HEVC base-layer decoding; RPU not used by zscale/tonemap" if dv else "not applicable",
        }
    if (primaries, transfer, matrix) != ("bt709", "bt709", "bt709") or value_range is None:
        raise BaselineError("Unsupported/unknown SDR color tags. For confirmed BT.709 limited input only, explicitly use --color-policy assume-bt709-limited")
    return (f"zscale=pin=bt709:tin=bt709:min=bt709:rin={value_range}:"
            "p=bt709:t=bt709:m=gbr:r=full,format=gbrp,format=rgb24"), "native_sdr", {"tone_mapper": None}


def encode_preview(frames: Path, output: Path, fps: float) -> None:
    # FFmpeg's RGB input is full range. Encode a tagged BT.709 limited-range display copy.
    command([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
        "-framerate", f"{fps:g}", "-start_number", "0", "-i", str(frames / "%06d.png"),
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-color_range", "tv", "-movflags", "+faststart", "-an", str(output),
    ])


def prepare(args) -> Path:
    for name in ("start", "duration", "sample_fps", "hdr_peak_nits"):
        if not math.isfinite(getattr(args, name)):
            raise BaselineError(f"{name} must be finite")
    if args.start < 0 or args.duration <= 0 or not 0 < args.sample_fps <= 60:
        raise BaselineError("Require start >= 0, duration > 0, and 0 < sample-fps <= 60")
    if not 32 <= args.max_edge <= 1280 or args.hdr_peak_nits < 100:
        raise BaselineError("Require max-edge in [32,1280] and HDR peak >= 100 nits")
    source = args.input.resolve()
    meta = inspect_video(source)
    available = meta["duration"] - args.start
    if available <= 0:
        raise BaselineError("Start time is past the end of the video")
    duration = min(args.duration, available)
    colors, group, conversion = color_filter(meta, args.color_policy, args.hdr_peak_nits)
    output = new_output(args.output)
    frames = output / "frames"
    frames.mkdir()
    write_json(output / "status.json", {"status": "preparing", "model_inference_performed": False})
    # Autorotation is enabled by FFmpeg. SAR correction precedes size limiting.
    filters = (
        f"fps=fps={args.sample_fps:g}:start_time=0:round=near,"
        "scale=w='max(2,trunc(iw*sar/2)*2)':h=ih,setsar=1,"
        f"scale=w='min({args.max_edge},iw)':h='min({args.max_edge},ih)':"
        "force_original_aspect_ratio=decrease:force_divisible_by=2,"
        + colors
    )
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n", "-hwaccel", "none"]
    if meta["codec_name"] == "hevc":
        cmd += ["-c:v", "hevc"]
    cmd += ["-ss", f"{args.start:g}", "-i", str(source), "-t", f"{duration:g}",
            "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", filters,
            "-frames:v", str(math.ceil(duration * args.sample_fps)), "-fps_mode", "passthrough",
            "-start_number", "0", str(frames / "%06d.png")]
    try:
        command(cmd)
        files = sorted(frames.glob("*.png"))
        if not files:
            raise BaselineError("No frames decoded from the selected interval")
        rows = []
        for i, path in enumerate(files):
            with Image.open(path) as frame:
                width, height = frame.size
                if frame.mode != "RGB":
                    raise BaselineError(f"Unexpected decoded mode: {frame.mode}")
            rows.append({"image_id": i + 1, "frame_index": i, "file": f"frames/{path.name}",
                         "width": width, "height": height, "sha256": sha256(path),
                         "canonical_time_seconds": i / args.sample_fps,
                         "source_sample_time_seconds": args.start + i / args.sample_fps})
        manifest = {
            "schema_version": 1, "source_id": args.source_id or source.stem,
            "source_file_name": source.name, "source_sha256": sha256(source),
            "split": args.split, "input_group": group, "source_metadata": meta,
            "start_seconds": args.start, "duration_seconds": duration, "sample_fps": args.sample_fps,
            "frame_count": len(rows), "working_color": "full-range display-encoded BT.709 RGB, 8-bit PNG",
            "color_policy": args.color_policy, "conversion": conversion,
            "timestamp_semantics": "CFR sampling-grid timestamps after FFmpeg fps resampling; not exact original decoded PTS. Frames may be dropped/repeated. This saved frame set is the common evaluation grid.",
            "audio": "omitted from sampled-frame preview; source audio is untouched",
            "ffmpeg_command": cmd, "ffmpeg_version": command(["ffmpeg", "-version"]),
            "environment": environment(), "frames": rows,
        }
        write_json(output / "manifest.json", manifest)
        encode_preview(frames, output / "original_preview.mp4", args.sample_fps)
        write_json(output / "status.json", {"status": "prepared", "model_inference_performed": False})
    except Exception as exc:
        write_json(output / "status.json", {"status": "failed", "error": str(exc), "model_inference_performed": False})
        raise
    return output


def load_frames(prepared: Path) -> dict:
    manifest = read_json(prepared / "manifest.json")
    if manifest.get("schema_version") != 1 or not manifest.get("frames"):
        raise BaselineError("Invalid/empty prepared-frame manifest")
    for row in manifest["frames"]:
        path = (prepared / row["file"]).resolve()
        if not path.is_relative_to(prepared.resolve()):
            raise BaselineError("Frame path leaves prepared directory")
        if sha256(path) != row["sha256"]:
            raise BaselineError(f"Prepared frame has changed: {path}")
        with Image.open(path) as im:
            if im.size != (row["width"], row["height"]):
                raise BaselineError(f"Frame size disagrees with manifest: {path}")
    return manifest
