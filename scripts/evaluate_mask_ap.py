"""Mask AP of a completed SAM 3 pilot run against the road_pilot_001 polygons (development pilot only)."""
from pathlib import Path
import argparse
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.mask_ap import evaluate_run, table_rows

ANN = ROOT / "data/annotations/road_pilot_001"


def fmt(x):
    return "NA" if x is None else f"{x:.3f}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="local run directory containing summary.json and masks/")
    parser.add_argument("--annotations", type=Path, default=ANN / "annotations.coco.json")
    parser.add_argument("--notes", type=Path, default=ANN / "annotation_notes.json")
    args = parser.parse_args()
    results, report = evaluate_run(args.run, args.annotations, args.notes)
    rows = table_rows(results)
    (args.run / "mask_ap.json").write_text(json.dumps({"report": report, "results": results,
        "scope": "development pilot; human review not approved; 5 frames, 1 session; not a test result"}, indent=2))
    with open(args.run / "mask_ap.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"GT: {report['annotations']} polygons, partial references {report['partial_references']}")
    for mode in ("ignore", "strict", "drop"):
        print(f"\n[{mode}]  AP / AP50 per class (n_gt)")
        for r in (x for x in rows if x["mode"] == mode and x["class"] != "mean"):
            pass
        classes = [c for c in results[next(iter(results))][mode] if c != "mean"]
        print("branch".ljust(10), *[f"{c[:13]:>16}" for c in classes], f"{'mAP':>8}")
        for branch, by_mode in results.items():
            cells = [f"{fmt(by_mode[mode][c]['AP'])}/{fmt(by_mode[mode][c]['AP50'])}({by_mode[mode][c]['n_gt']})" for c in classes]
            print(branch.ljust(10), *[f"{x:>16}" for x in cells], f"{fmt(by_mode[mode]['mean']['AP']):>8}")
