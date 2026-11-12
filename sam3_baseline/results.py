from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .common import BaselineError

COLORS = {1: (0, 210, 255), 2: (255, 180, 40), 3: (255, 80, 180), 4: (80, 220, 100)}


def save_predictions(path: Path, predictions: list[dict], height: int, width: int) -> list[dict]:
    masks = np.stack([p["mask"] for p in predictions]) if predictions else np.empty((0, height, width), dtype=bool)
    if masks.dtype != bool or masks.shape != (len(predictions), height, width):
        raise BaselineError("Masks must be boolean N x H x W arrays on the prepared-frame grid")
    # Instance masks stay separate, retaining overlap; never flatten to one label map.
    np.savez_compressed(path, masks=masks,
                        scores=np.asarray([p["score"] for p in predictions], dtype=np.float32),
                        boxes_xyxy=np.asarray([p["box_xyxy"] for p in predictions], dtype=np.float32).reshape(-1, 4),
                        category_ids=np.asarray([p["category_id"] for p in predictions], dtype=np.int32))
    return [{**{k: v for k, v in p.items() if k != "mask"}, "mask_index": i,
             "area_pixels": int(p["mask"].sum()), "frame_instance_id": i + 1}
            for i, p in enumerate(predictions)]


def load_predictions(path: Path, prompts: list[str]) -> list[dict]:
    with np.load(path, allow_pickle=False) as data:
        return [{"mask": mask, "score": float(score), "category_id": int(cat),
                 "prompt": prompts[int(cat) - 1], "box_xyxy": box.tolist()}
                for mask, score, cat, box in zip(data["masks"], data["scores"], data["category_ids"], data["boxes_xyxy"])]


def overlay(image: Image.Image, predictions: list[dict], threshold: float, label: str) -> Image.Image:
    rgb = np.array(image.convert("RGB"), dtype=np.float32)
    shown = [p for p in predictions if p["score"] >= threshold]
    for prediction in sorted(shown, key=lambda p: p["score"]):
        mask = prediction["mask"]
        color = np.array(COLORS[prediction["category_id"]])
        rgb[mask] = 0.60 * rgb[mask] + 0.40 * color
    output = Image.fromarray(np.rint(rgb).clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(output)
    for p in shown:
        x1, y1, x2, y2 = p["box_xyxy"]
        x1, x2 = sorted((max(0, min(output.width - 1, x1)), max(0, min(output.width - 1, x2))))
        y1, y2 = sorted((max(0, min(output.height - 1, y1)), max(0, min(output.height - 1, y2))))
        color = COLORS[p["category_id"]]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        draw.text((x1, max(24, y1)), f'{p["prompt"]} {p["score"]:.2f}', fill=color, stroke_width=1, stroke_fill=(0, 0, 0))
    draw.rectangle((0, 0, output.width, 23), fill=(0, 0, 0))
    draw.text((5, 6), f"{label} | shown: {len(shown)} | threshold={threshold:g}", fill="white")
    return output
