"""Render exported polygons for human review; never create or approve GT."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sam3_baseline.common import sha256

COLORS = {"car": (60, 200, 255), "building": (150, 230, 70),
          "traffic light": (255, 80, 180), "sign": (255, 200, 50), "tree": (255, 140, 60)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    args = parser.parse_args()
    task = json.loads((args.batch / "task.json").read_text())
    coco = json.loads(args.annotations.read_text())
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    unknown = set(categories.values()) - set(COLORS)
    if unknown:
        raise ValueError(f"Unsupported preview categories: {sorted(unknown)}")
    images = {im["file_name"]: im for im in coco["images"]}
    assert set(images) == {im["file_name"] for im in task["images"]}
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"annotations_sha256": sha256(args.annotations), "crop_xyxy": args.crop,
                "annotation_coordinates_changed": False, "human_review_approved": False,
                "note": "Previews only. Red rectangles mark stored bounding boxes with no polygon; rotation is not reconstructed.",
                "previews": []}
    for index, row in enumerate(task["images"], 1):
        src = args.batch / "images" / row["file_name"]
        assert sha256(src) == row["sha256"]
        with Image.open(src) as im:
            original = im.convert("RGB")
        meta = images[row["file_name"]]
        assert original.size == (meta["width"], meta["height"])
        objects = [a for a in coco["annotations"] if a["image_id"] == meta["id"]]
        rgb = np.asarray(original, dtype=np.float32).copy()
        for a in objects:
            seg = a.get("segmentation")
            if not isinstance(seg, list) or not seg:
                continue
            mask = Image.new("1", original.size)
            draw = ImageDraw.Draw(mask)
            for polygon in seg:
                draw.polygon(list(zip(polygon[::2], polygon[1::2])), fill=1)
            selected = np.asarray(mask, dtype=bool)
            rgb[selected] = .75 * rgb[selected] + .25 * np.array(COLORS[categories[a["category_id"]]])
        overlay = Image.fromarray(np.rint(rgb).astype(np.uint8))
        draw = ImageDraw.Draw(overlay)
        for a in objects:
            seg = a.get("segmentation")
            if isinstance(seg, list) and seg:
                color = COLORS[categories[a["category_id"]]]
                for polygon in seg:
                    points = list(zip(polygon[::2], polygon[1::2]))
                    draw.line(points + points[:1], fill=color, width=2)
                x, y = min(seg[0][::2]), min(seg[0][1::2])
                label = f"#{a['id']} {categories[a['category_id']]}"
            else:
                x, y, w, h = a["bbox"]
                draw.rectangle((x, y, x+w, y+h), outline=(255, 40, 40), width=3)
                label = f"#{a['id']} NO POLYGON"
            draw.text((max(0, min(x, original.width-140)), max(0, y-13)), label,
                      fill="white", stroke_width=2, stroke_fill="black")
        crop = args.crop or (0, 0, original.width, original.height)
        left, top, right, bottom = crop
        assert 0 <= left < right <= original.width and 0 <= top < bottom <= original.height
        original, overlay = original.crop(crop), overlay.crop(crop)
        sheet = Image.new("RGB", (original.width*2+12, original.height+62), "white")
        sheet.paste(original, (0, 62))
        sheet.paste(overlay, (original.width+12, 62))
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 5), f"{row['file_name']} | exported human annotations, UNREVIEWED | crop {tuple(crop)}", fill="black")
        legend = "car: cyan | building: green | traffic light: pink | sign: yellow"
        if "tree" in categories.values():
            legend += " | tree: orange"
        draw.text((8, 22), legend + " | red box: missing polygon", fill="black")
        draw.text((8, 43), "Original", fill="black")
        draw.text((original.width+20, 43), "Exported polygons; # is COCO annotation ID", fill="black")
        filename = f"{index:02d}_{Path(row['file_name']).stem}.png"
        sheet.save(args.output / filename)
        manifest["previews"].append({"file_name": row["file_name"], "preview_file": filename,
                                    "sha256": sha256(args.output / filename)})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Rendered {len(manifest['previews'])} review previews. Source annotations and review state unchanged.")


if __name__ == "__main__":
    main()
