"""Portable handoff checks: detect corruption and inconsistent annotation inventories."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

from scripts.dataset_package import PROMPTS, sha, verify, write


class DatasetPackageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "relocated"
        (self.root / "images").mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts/dataset_package.py",
                        self.root / "dataset_package.py")
        rows = []
        for i in range(2):
            name = f"synthetic_{i}.png"
            path = self.root / "images" / name
            Image.new("RGB", (16, 24), (i, 40, 80)).save(path)
            rows.append({"id": i+1, "file_name": name, "width": 16, "height": 24,
                         "sha256": sha(path), "scene_type": "road_windshield"})
        cats = [{"id": i, "name": n} for i, n in enumerate(PROMPTS, 1)]
        self.coco = {"categories": cats, "images": copy.deepcopy(rows), "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [[1, 1, 8, 1, 8, 8]], "iscrowd": 0}]}
        write(self.root / "annotations.coco.json", self.coco)
        write(self.root / "task.json", {"categories": cats, "images": rows})
        write(self.root / "review.json", {"annotation_sha256": sha(self.root / "annotations.coco.json"),
            "images": [{"file_name": r["file_name"], "status": "pending"} for r in rows]})
        write(self.root / "dataset.json", {"release_id": "synthetic_only", "prompts": PROMPTS,
            "annotations": "annotations.coco.json", "annotation_sha256": sha(self.root / "annotations.coco.json"),
            "image_count": 2, "annotation_count": 1, "category_counts": {"car": 1},
            "scene_counts": {"road_windshield": 2}, "human_review_status": "pending"})
        self.checksums()

    def checksums(self):
        write(self.root / "checksums.json", {"files": {
            p.relative_to(self.root).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
            for p in self.root.rglob("*") if p.is_file() and p.name != "checksums.json"}})

    def change_json(self, filename, fn):
        p = self.root / filename
        data = json.loads(p.read_text())
        fn(data)
        write(p, data)
        self.checksums()

    def test_standalone_verification_outside_repository_preserves_review(self):
        result = subprocess.run([sys.executable, "-I", str(self.root / "dataset_package.py"), "verify"],
                                cwd=self.temp.name, capture_output=True, text=True, check=True)
        report = json.loads(result.stdout)
        self.assertEqual(report["images"], 2)
        self.assertEqual(report["human_review_status"], "pending")

    def test_corrupted_image_is_rejected(self):
        with (self.root / "images/synthetic_0.png").open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            verify(self.root)

    def test_missing_and_extra_files_are_rejected(self):
        p = self.root / "unexpected.txt"
        p.write_text("unlisted")
        with self.assertRaisesRegex(ValueError, "inventory"):
            verify(self.root)
        p.unlink()
        (self.root / "images/synthetic_0.png").unlink()
        with self.assertRaisesRegex(ValueError, "inventory"):
            verify(self.root)

    def test_symbolic_links_are_rejected_even_when_content_matches(self):
        p = self.root / "images/synthetic_0.png"
        target = Path(self.temp.name) / "original.png"
        p.rename(target)
        p.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "symbolic links"):
            verify(self.root)

    def test_review_inventory_must_match(self):
        self.change_json("review.json", lambda d: d["images"].pop())
        with self.assertRaisesRegex(ValueError, "Review inventory"):
            verify(self.root)

    def test_polygon_grid_checked_even_after_file_hashes_are_updated(self):
        self.coco["annotations"][0]["segmentation"] = [[1, 1, 80, 1, 8, 8]]
        write(self.root / "annotations.coco.json", self.coco)
        for filename in ["dataset.json", "review.json"]:
            self.change_json(filename, lambda d: d.update(annotation_sha256=sha(self.root / "annotations.coco.json")))
        with self.assertRaisesRegex(ValueError, "outside image"):
            verify(self.root)


if __name__ == "__main__":
    unittest.main()
