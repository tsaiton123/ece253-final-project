"""Curate a completed 05b run for the repository; keep raw masks local."""
from pathlib import Path
import argparse
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sam3_baseline.categories import LABEL_SCHEMA, PROMPTS
from sam3_baseline.common import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/road_prompt_check")
    args = parser.parse_args()
    record = read_json(args.run / "summary.json")
    task = read_json(ROOT / "data/pilots/road_pilot_001/task.json")
    assert record["status"] == "complete" and record["label_schema"] == LABEL_SCHEMA
    assert record["batch_task_sha256"] == sha256(ROOT / "data/pilots/road_pilot_001/task.json")
    assert record["measured_accuracy"] is None and record["ground_truth_created"] is False
    assert {(p["file_name"], p["prompt"]) for p in record["pairs"]} == {
        (row["file_name"], prompt) for row in task["images"] for prompt in PROMPTS}
    assert len(record["pairs"]) == 20
    for name, digest in record["artifacts_sha256"].items():
        path = (args.run / name).resolve()
        assert path.is_relative_to(args.run.resolve())
        assert sha256(path) == digest, name
    names = [p["panel_file"] for p in record["pairs"]]
    names += [f"comparison_{i:02d}.png" for i in range(1, 6)] + ["counts.csv"]
    for name in names:
        assert (args.run / name).is_file(), name
    args.output.mkdir(parents=True, exist_ok=False)
    for name in names:
        dest = args.output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if name == "counts.csv":
            # CSV values are unchanged; use LF in the portable repository copy.
            dest.write_text((args.run / name).read_text())
        else:
            shutil.copyfile(args.run / name, dest)
    record["source_run_id"] = args.run.name
    record["source_counts_sha256"] = sha256(args.run / "counts.csv")
    record["raw_masks_sha256"] = {name: digest for name, digest in record["artifacts_sha256"].items()
                                   if name.startswith("masks/")}
    record["raw_masks_in_repository"] = False
    record["artifacts_sha256"] = {name: sha256(args.output / name) for name in names}
    write_json(args.output / "summary.json", record)
    print(f"Curated {len(names)} artifacts from 20 real image-prompt predictions; raw NPZ masks remain in the source run.")


if __name__ == "__main__":
    main()
