"""Synthetic collaboration fixtures only: no research data or annotations."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image

from evaluation.pilot import PilotError, check_annotation_structure, check_annotations, write_json
from evaluation.shared_selection import freeze_selection, inspect_selection, make_candidates, selected_files
from sam3_baseline.categories import CATEGORIES
from sam3_baseline.common import sha256


class SharedSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "data/splits").mkdir(parents=True)
        self.entries = []
        for video in range(2):
            prepared = self.root / f"data/prepared/v{video}"
            (prepared / "frames").mkdir(parents=True)
            frames = []
            for index in range(2):
                image = prepared / f"frames/{index:06d}.png"
                Image.new("RGB", (12, 18), (20 + video * 50, 40 + index * 50, 60)).save(image)
                frames.append({"file": f"frames/{image.name}", "frame_index": index,
                               "width": 12, "height": 18, "sha256": sha256(image),
                               "source_sample_time_seconds": float(index)})
            write_json(prepared / "manifest.json", {"schema_version": 1, "frames": frames,
                "frame_count": len(frames), "split": "development", "input_group": "hdr_derived",
                "source_file_name": f"synthetic_{video}.MOV", "source_sha256": str(video) * 64,
                "working_color": "synthetic RGB fixture", "conversion": {"fixture": True},
                "timestamp_semantics": "synthetic test grid"})
            self.entries.append({"clip_id": f"v{video}", "session_id": "fixture_session",
                "split": "development", "scene_type": "road_windshield",
                "prepared_dir": f"data/prepared/v{video}", "input_group": "hdr_derived"})
        write_json(self.root / "data/splits/sessions.json", {"schema_version": 1, "clips": self.entries})
        self.catalog = self.root / "candidates_v1"
        self.selected = self.root / "selected"
        self.output = self.root / "batch_v1"
        make_candidates(self.root, ["v0", "v1"], self.catalog)

    def pick(self, picker, name, renamed=None):
        destination = self.selected / picker / (renamed or name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.catalog / "images" / name, destination)
        return destination

    def freeze(self, count=2, videos=2):
        return freeze_selection(self.catalog, self.selected, self.output, count, videos)

    def test_merge_duplicate_picks_and_freeze_compatible_cvat_package(self):
        self.pick("alice", "v0__000000.png")
        self.pick("bob", "v0__000000.png", "Copy of v0__000000.png")
        self.pick("bob", "v1__000001.png")
        before = selected_files(self.selected)
        report = self.freeze()
        self.assertEqual((report["unique_frames"], report["duplicate_selections_merged"]), (2, 1))
        self.assertEqual(before, selected_files(self.selected))
        task = json.loads((self.output / "task.json").read_text())
        self.assertEqual(task["images"][0]["selected_by"], ["alice", "bob"])
        self.assertEqual(task["images"][1]["source_time_seconds"], 1.0)
        self.assertFalse(task["contains_ground_truth"])
        self.assertFalse((self.output / "annotations.coco.json").exists())
        with zipfile.ZipFile(self.output / "images.zip") as archive:
            self.assertEqual(archive.namelist(), [r["file_name"] for r in task["images"]])
            for row in task["images"]:
                self.assertEqual(archive.read(row["file_name"]), (self.catalog / "images" / row["file_name"]).read_bytes())
        for name, digest in json.loads((self.output / "package_manifest.json").read_text())["files_sha256"].items():
            self.assertEqual(sha256(self.output / name), digest)
        # An empty synthetic COCO is only a fixture to prove loader compatibility.
        coco = self.root / "fixture.coco.json"
        write_json(coco, {"images": [{k: r[k] for k in ("id", "file_name", "width", "height")} for r in task["images"]],
                          "categories": CATEGORIES, "annotations": []})
        self.assertEqual(check_annotation_structure(self.output, coco)["images"], 2)
        with self.assertRaisesRegex(PilotError, "review incomplete"):
            check_annotations(self.output, coco)
        with self.assertRaises(FileExistsError):
            self.freeze()

    def test_wrong_count_never_subsamples_or_creates_output(self):
        self.pick("alice", "v0__000000.png")
        with self.assertRaisesRegex(PilotError, "expected 2 from 2"):
            self.freeze()
        self.assertFalse(self.output.exists())

    def test_modified_selection_rejected(self):
        path = self.pick("alice", "v0__000000.png")
        Image.new("RGB", (12, 18), "white").save(path)
        with self.assertRaisesRegex(PilotError, "edited"):
            inspect_selection(self.catalog, self.selected)

    def test_foreign_image_and_missing_catalog_image_rejected(self):
        self.pick("alice", "v0__000000.png")
        path = self.selected / "alice/foreign.png"
        Image.new("RGB", (12, 18), "white").save(path)
        with self.assertRaisesRegex(PilotError, "Unknown"):
            inspect_selection(self.catalog, self.selected)
        path.unlink()
        (self.catalog / "images/v0__000001.png").unlink()
        with self.assertRaises(FileNotFoundError):
            inspect_selection(self.catalog, self.selected)

    def test_different_frame_ids_with_identical_bytes_need_review(self):
        source = self.catalog / "images/v0__000000.png"
        duplicate = self.catalog / "images/v0__000001.png"
        shutil.copyfile(source, duplicate)
        task_path = self.catalog / "task.json"
        task = json.loads(task_path.read_text())
        task["images"][1]["sha256"] = sha256(duplicate)
        write_json(task_path, task)
        self.pick("alice", "v0__000000.png")
        self.pick("bob", "v0__000001.png")
        _, _, report = inspect_selection(self.catalog, self.selected)
        self.assertEqual(len(report["identical_images_at_distinct_frame_ids"]), 1)
        with self.assertRaisesRegex(PilotError, "byte-identical"):
            self.freeze(2, 1)

    def test_sync_change_aborts_without_publishing(self):
        self.pick("alice", "v0__000000.png")
        self.pick("bob", "v1__000001.png")
        snapshot = selected_files(self.selected)
        with patch("evaluation.shared_selection.selected_files", side_effect=[snapshot, snapshot + [("bob/late.png", "x")]]):
            with self.assertRaisesRegex(PilotError, "changed during packaging"):
                self.freeze()
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".batch_v1-*")))

    def test_unsafe_catalog_path_rejected(self):
        task_path = self.catalog / "task.json"
        task = json.loads(task_path.read_text())
        task["images"][0]["file_name"] = "../outside.png"
        write_json(task_path, task)
        with self.assertRaisesRegex(PilotError, "portable"):
            inspect_selection(self.catalog, self.selected)

    def test_selection_must_be_attributed_and_have_only_images(self):
        self.selected.mkdir()
        path = self.selected / "v0__000000.png"
        shutil.copyfile(self.catalog / "images" / path.name, path)
        with self.assertRaisesRegex(PilotError, "picker"):
            selected_files(self.selected)
        path.unlink()
        self.pick("alice", "v0__000000.png")
        (self.selected / "alice/unfinished.zip").write_bytes(b"fixture")
        with self.assertRaisesRegex(PilotError, "PNGs only"):
            selected_files(self.selected)

    def test_frozen_copy_is_independent_of_later_selections(self):
        a = self.pick("alice", "v0__000000.png")
        self.pick("bob", "v1__000001.png")
        self.freeze()
        digest = sha256(self.output / "images.zip")
        a.unlink()
        self.pick("alice", "v0__000001.png")
        self.assertEqual(sha256(self.output / "images.zip"), digest)

    def test_reject_output_inside_selected_and_test_candidate_pool(self):
        self.pick("alice", "v0__000000.png")
        with self.assertRaisesRegex(PilotError, "separate"):
            freeze_selection(self.catalog, self.selected, self.selected / "batch", 1, 1)
        self.entries[0]["split"] = "test"
        self.entries[0]["session_id"] = "independent_test"
        manifest_path = self.root / "data/prepared/v0/manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["split"] = "test"
        write_json(manifest_path, manifest)
        write_json(self.root / "data/splits/sessions.json", {"schema_version": 1, "clips": self.entries})
        with self.assertRaisesRegex(PilotError, "development"):
            make_candidates(self.root, ["v0"], self.root / "new_candidates")

    def test_explicit_helicopter_inclusion_preserves_source_groups(self):
        self.entries[0].update(split="demo", scene_type="helicopter_demo", session_id="helicopter_session")
        manifest_path = self.root / "data/prepared/v0/manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["split"] = "demo"
        write_json(manifest_path, manifest)
        write_json(self.root / "data/splits/sessions.json", {"schema_version": 1, "clips": self.entries})
        mixed = self.root / "mixed_candidates"
        with self.assertRaisesRegex(PilotError, "include-demo"):
            make_candidates(self.root, ["v0", "v1"], mixed)
        make_candidates(self.root, ["v0", "v1"], mixed, include_demo=True)
        self.catalog = mixed
        self.pick("alice", "v0__000000.png")
        self.pick("bob", "v1__000001.png")
        report = self.freeze()
        self.assertEqual(report["per_scene"], {"helicopter_demo": 1, "road_windshield": 1})
        task = json.loads((self.output / "task.json").read_text())
        self.assertEqual((task["split"], task["scene_type"]), ("mixed", "mixed"))
        self.assertEqual(task["images"][0]["split"], "demo")
        self.assertEqual(task["images"][1]["split"], "development")
        self.assertTrue(task["includes_demo"])


if __name__ == "__main__":
    unittest.main()
