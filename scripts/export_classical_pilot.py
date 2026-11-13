"""Publish portable 06 previews and records from a completed local run."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from yun_tong.exposure.pilot import export_run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--output",type=Path,default=ROOT/"results/classical_exposure")
    args = parser.parse_args()
    export_run(args.run,args.output)
