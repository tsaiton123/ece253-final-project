"""Offline checks for the curated repository (no GPU/checkpoint required)."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys

import nbformat
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sam3_baseline.media import load_frames
from sam3_baseline.categories import CATEGORIES, LABEL_SCHEMA, PROMPTS
from evaluation.pilot import check_annotation_structure
from yun_tong.exposure.pilot import load_saved


def main():
    demos = sorted((ROOT / "notebooks").glob("0*.ipynb"))
    assert len(demos) == 4, "Expected the four demonstration notebooks"
    notebooks = demos + [ROOT / "yun_tong/notebooks/05_dataset_review.ipynb",
                         ROOT / "yun_tong/notebooks/05b_prompt_sanity_check.ipynb",
                         ROOT / "yun_tong/notebooks/06_classical_exposure.ipynb"]
    for path in notebooks:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert [c.execution_count for c in code_cells] == list(range(1, len(code_cells)+1)), path
        for cell in code_cells:
            compile(cell.source, str(path), "exec")
            assert not any(o.output_type == "error" for o in cell.outputs), path
        assert any("image/png" in o.get("data", {}) for c in code_cells for o in c.outputs), path
        assert "data:video/" not in path.read_text(), "Share MP4 files instead of embedding duplicates"
    manifest = load_frames(ROOT / "data/sample_clip")
    assert manifest["frame_count"] == 10
    assert all((row["width"], row["height"]) == (720, 1280) for row in manifest["frames"])
    batch = ROOT / "data/pilots/road_pilot_001"
    task = json.loads((batch / "task.json").read_text())
    review = json.loads((batch / "review.json").read_text())
    config = json.loads((ROOT / "configs/baseline.json").read_text())
    pilot = json.loads((ROOT / "yun_tong/configs/pilot.json").read_text())
    assert task["label_schema"] == config["label_schema"] == pilot["label_schema"] == LABEL_SCHEMA
    assert task["categories"] == CATEGORIES
    assert config["prompts"] == pilot["categories"] == PROMPTS
    assert [r["name"] for r in json.loads((batch / "cvat_labels.json").read_text())] == PROMPTS
    assert task["split"] == "development" and task["input_group"] == "hdr_derived"
    assert len(task["images"]) == 5 and task["contains_ground_truth"] is False
    names = {row["file_name"] for row in task["images"]}
    assert len(names) == 5
    assert len(review["images"]) == 5
    assert {r["file_name"] for r in review["images"]} == names
    assert all(r["status"] in {"pending", "annotated", "empty", "needs_review"} for r in review["images"])
    for row in task["images"]:
        assert Path(row["file_name"]).name == row["file_name"]
        path = batch / "images" / row["file_name"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        with Image.open(path) as image:
            assert image.size == (row["width"], row["height"]) == (720, 1280)
    prompt_dir = ROOT / "results/road_prompt_check"
    prompt_record = json.loads((prompt_dir / "summary.json").read_text())
    assert prompt_record["status"] == "complete"
    assert prompt_record["measured_accuracy"] is None and prompt_record["ground_truth_created"] is False
    assert prompt_record["config"] == config and prompt_record["label_schema"] == LABEL_SCHEMA
    assert prompt_record["batch_task_sha256"] == hashlib.sha256((batch / "task.json").read_bytes()).hexdigest()
    assert len(prompt_record["pairs"]) == 20
    assert {(p["file_name"], p["prompt"]) for p in prompt_record["pairs"]} == {(name, word) for name in names for word in PROMPTS}
    for pair in prompt_record["pairs"]:
        assert pair["candidate_count"] == len(pair["instances"])
        assert pair["display_count"] == sum(p["score"] >= config["display_threshold"] for p in pair["instances"])
    for name, digest in prompt_record["artifacts_sha256"].items():
        path = (prompt_dir / name).resolve()
        assert path.is_relative_to(prompt_dir.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    annotations_dir = ROOT / "data/annotations/road_pilot_001"
    imported = json.loads((annotations_dir / "import_report.json").read_text())
    coco_path = annotations_dir / "annotations.coco.json"
    assert hashlib.sha256(coco_path.read_bytes()).hexdigest() == imported["source_json_sha256"]
    assert coco_path.read_bytes() == (annotations_dir / imported["preserved_export"]).read_bytes()
    assert check_annotation_structure(batch, coco_path) == imported["structure"]
    notes_path = annotations_dir / "annotation_notes.json"
    notes = json.loads(notes_path.read_text())
    assert notes["annotation_sha256"] == imported["source_json_sha256"]
    assert notes["annotation_protocol_version"] == imported["annotation_protocol_version"]
    assert hashlib.sha256(notes_path.read_bytes()).hexdigest() == imported["annotation_notes_sha256"]
    assert hashlib.sha256((ROOT / "evaluation/ANNOTATION_PROTOCOL.md").read_bytes()).hexdigest() == imported["annotation_protocol_sha256"]
    coco = json.loads(coco_path.read_text())
    by_id = {a["id"]: a for a in coco["annotations"]}
    category_names = {c["id"]: c["name"] for c in coco["categories"]}
    for note in notes["annotations"]:
        a = by_id[note["annotation_id"]]
        assert a["image_id"] == note["image_id"]
        assert category_names[a["category_id"]] == note["category"]
    for manifest_path in annotations_dir.glob("previews*/manifest.json"):
        preview = json.loads(manifest_path.read_text())
        snapshots = annotations_dir.glob("exports/*/instances_default.json")
        assert preview["annotations_sha256"] in {hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshots}
        for row in preview["previews"]:
            assert hashlib.sha256((manifest_path.parent / row["preview_file"]).read_bytes()).hexdigest() == row["sha256"]
    exposure = load_saved(ROOT, ROOT / "results/classical_exposure")
    branches = {b["id"] for b in exposure["experiment"]["branches"]}
    expected_pairs = {(name,branch,prompt) for name in names for branch in branches for prompt in PROMPTS}
    assert len(exposure["pairs"]) == len(expected_pairs) == 80
    assert {(p["file_name"],p["branch"],p["prompt"]) for p in exposure["pairs"]} == expected_pairs
    assert exposure["inference_pairs_executed"] + exposure["cached_pairs_reused"] == 80
    assert exposure["inference_pairs_executed"] == sum(not p["cached"] for p in exposure["pairs"])
    assert exposure["annotations_sha256"] == imported["source_json_sha256"]
    assert exposure["annotation_notes_sha256"] == imported["annotation_notes_sha256"]
    assert exposure["review_sha256"] == hashlib.sha256((batch/"review.json").read_bytes()).hexdigest()
    assert exposure["ground_truth_modified"] is False and exposure["measured_accuracy"] is None
    for pair in exposure["pairs"]:
        assert pair["candidate_count"] == len(pair["instances"])
        assert pair["display_count"] == sum(x["score"] >= config["display_threshold"] for x in pair["instances"])
        if pair["cached"]:
            assert pair["branch"] == "original"
            assert pair["source_summary_sha256"] == hashlib.sha256((prompt_dir/"summary.json").read_bytes()).hexdigest()
    assert len(exposure["sanity"]["identity"]) == 10
    assert all(x["uint8_pixels_exact"] and x["float32_max_abs_error"] <= 1e-7 for x in exposure["sanity"]["identity"])
    tex = (ROOT / "latex/main.tex").read_text()
    for relative in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        assert (ROOT / "latex" / relative).is_file(), relative
    for filename in ["references.bib", "spconf.sty", "IEEEbib.bst", "proposal.pdf"]:
        assert (ROOT / "latex" / filename).is_file(), filename
    results = json.loads((ROOT / "results/summary.json").read_text())
    for name in ["01_text", "02_visual", "03_automatic", "04_video"]:
        assert results[name]["status"] == "complete"
        assert results[name]["measured_accuracy"] is None
    # Scan everything Git would distribute, including untracked additions.
    # Tracked files are checked even if a later .gitignore rule matches them.
    listing = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT)
    files = sorted({ROOT / name for name in listing.decode().split("\0") if name})
    secret = re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{25,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)")
    for path in files:
        assert not path.is_symlink(), path
        assert path.stat().st_size < 20 * 1024 * 1024, f"Unexpected large file: {path.name}"
        assert path.suffix.lower() not in {".mov", ".safetensors", ".pt", ".pth"}, path
        if path.suffix.lower() in {".md", ".py", ".json", ".ipynb", ".txt", ".toml", ".tex", ".bib"}:
            text = path.read_text()
            assert not secret.search(text), f"Credential-like value in {path.relative_to(ROOT)}"
            assert not re.search(r"/Users/[A-Za-z0-9_.-]+/|/home/[A-Za-z0-9_.-]+/", text), f"Machine-specific path in {path.relative_to(ROOT)}"
    print(f"PASS: {len(notebooks)} executed notebooks; 10 demo + 5 road pilot frames verified; complete LaTeX assets.")
    print(f"PASS: {len(files)} distributable files; {sum(p.stat().st_size for p in files)/1024**2:.2f} MiB; no checkpoint/original MOV/credential-like values.")


if __name__ == "__main__":
    main()
