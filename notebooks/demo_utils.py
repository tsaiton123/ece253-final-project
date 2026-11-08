"""Shared I/O and plotting for the four teaching notebooks.

Model inference stays in notebook cells. These helpers do not invent labels,
change masks, or treat model scores as measured accuracy.
"""
from __future__ import annotations

import gc
import html
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from sam3_baseline.common import sha256
from sam3_baseline.media import load_frames


def load_inputs(root: Path):
    prepared = root / "data/sample_clip"
    manifest = load_frames(prepared)  # Validate every source frame hash/size.
    frames = [Image.open(prepared / row["file"]).convert("RGB") for row in manifest["frames"]]
    return prepared, manifest, frames


def sync(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def clear_cache(device):
    gc.collect()
    if str(device).startswith("mps"):
        torch.mps.empty_cache()
    elif str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def start_run(root, name, manifest, device, parameters):
    # A new directory on each Run All preserves previous evidence.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = root / "outputs/notebook_demos" / name / stamp
    out.mkdir(parents=True, exist_ok=False)
    model_record = json.loads((root / "models/sam3/baseline_model.json").read_text())
    record = {
        "status": "running", "demo": name, "created_at_utc": stamp,
        "device": str(device), "dtype": "float32", "attention": "eager",
        "model_record": model_record, "parameters": parameters,
        "source_file": manifest["source_file_name"],
        "source_sha256": manifest["source_sha256"],
        "source_frames": manifest["frames"],
        "working_color": manifest["working_color"], "conversion": manifest["conversion"],
        "timestamp_semantics": manifest["timestamp_semantics"],
        "versions": {p: importlib.metadata.version(p) for p in
                     ["torch", "transformers", "numpy", "Pillow", "nbformat"]},
        "measured_accuracy": None,
        "limitations": ["Demonstration on one helicopter night video; no ground truth.",
                        "No automatic text descriptor generation.",
                        "Manual points/boxes and supplied text are prompts, not ground truth."],
    }
    (out / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    return out


def finish_run(out, **results):
    path = out / "run.json"
    record = json.loads(path.read_text())
    record.update(status="complete", results=results)
    record["artifacts"] = {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*"))
                           if p.is_file() and p != path}
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"Completed: {out}")


def verify_loading(info):
    counts = {k: len(v) for k, v in info.items()}
    print("Checkpoint loading:", counts)
    # The official composite checkpoint is intentionally loaded as submodels.
    # Randomly initialized/missing weights must never pass as a working demo.
    if any(info.get(k) for k in ["missing_keys", "mismatched_keys", "error_msgs"]):
        raise RuntimeError(f"Incomplete checkpoint load: {info}")
    return counts


def as_numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def save_masks(path, masks, scores=None, ids=None, **arrays):
    masks = as_numpy(masks).astype(bool)
    assert masks.ndim == 3, masks.shape
    payload = {"masks": masks, "areas": masks.sum(axis=(1, 2))}
    if scores is not None:
        scores = as_numpy(scores).reshape(-1)
        assert len(scores) == len(masks) and np.isfinite(scores).all()
        payload["scores"] = scores
    if ids is not None:
        assert len(ids) == len(masks)
        payload["object_ids"] = np.asarray(ids, dtype=np.int32)
    payload.update(arrays)
    np.savez_compressed(path, **payload)


def mask_color(index):
    # Repeatable colors, keyed by object ID for video, not frame number.
    import colorsys
    return np.asarray(colorsys.hsv_to_rgb((index * 0.61803398875) % 1, 0.75, 1.0))


def plot_masks(ax, image, masks, ids=None, title="", points=None, point_labels=None, box=None):
    ax.imshow(image)
    masks = as_numpy(masks).astype(bool)
    ids = list(range(1, len(masks) + 1)) if ids is None else list(ids)
    for i in sorted(range(len(masks)), key=lambda i: -int(masks[i].sum())):
        mask = masks[i]
        if not mask.any():
            continue
        rgba = np.zeros((*mask.shape, 4))
        rgba[mask, :3] = mask_color(ids[i])
        rgba[mask, 3] = 0.42
        ax.imshow(rgba)
        ax.contour(mask.astype(float), levels=[0.5], colors=[mask_color(ids[i])], linewidths=0.6)
        ys, xs = np.nonzero(mask)
        ax.text(float(np.median(xs)), float(np.median(ys)), str(ids[i]), color="white", fontsize=8,
                bbox={"facecolor": "black", "alpha": 0.65, "pad": 1, "edgecolor": "none"})
    if points is not None:
        for (x, y), label in zip(points, point_labels):
            ax.scatter(x, y, s=90, c="#3bff72" if label else "#ff435f", marker="*" if label else "x",
                       edgecolors="black" if label else None, linewidths=1)
    if box is not None:
        from matplotlib.patches import Rectangle
        x1, y1, x2, y2 = box
        ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor="#00e5ff", linewidth=2))
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, image.width)
    ax.set_ylim(image.height, 0)
    ax.axis("off")


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)


def table(rows):
    from IPython.display import HTML, display
    if not rows:
        print("No results above the selected threshold.")
        return
    keys = list(rows[0])
    head = "".join(f"<th>{html.escape(str(k))}</th>" for k in keys)
    body = "".join("<tr>"+"".join(f"<td>{html.escape(str(row[k]))}</td>" for k in keys)+"</tr>" for row in rows)
    display(HTML(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"))


def video_overlay(image, masks, ids, title):
    rgb = np.asarray(image).astype(float)
    for mask, obj_id in zip(masks, ids):
        rgb[mask] = 0.55 * rgb[mask] + 0.45 * 255 * mask_color(obj_id)
    out = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, out.width, 28), fill="black")
    draw.text((7, 7), title, fill="white")
    for mask, obj_id in zip(masks, ids):
        if mask.any():
            ys, xs = np.nonzero(mask)
            # Put the label above the mask, so it does not hide a tiny object.
            x = min(out.width - 40, max(3, int(xs.min())))
            y = max(31, int(ys.min()) - 20)
            draw.rectangle((x-3, y-3, x+36, y+14), fill="black")
            draw.text((x, y), f"ID {obj_id}", fill=tuple((255*mask_color(obj_id)).astype(int)))
    return out
