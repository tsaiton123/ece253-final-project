"""Execute in separate kernels, preserve outputs, and export viewable HTML."""
from pathlib import Path
import argparse
import json
import os
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ["JUPYTER_CONFIG_DIR"] = str(ROOT / ".cache/jupyter/config")
os.environ["JUPYTER_DATA_DIR"] = str(ROOT / ".cache/jupyter/data")
os.environ["JUPYTER_RUNTIME_DIR"] = str(ROOT / ".cache/jupyter/runtime")
os.environ["JUPYTER_PATH"] = str(ROOT / ".venv/share/jupyter")
os.environ["IPYTHONDIR"] = str(ROOT / ".cache/ipython")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/matplotlib")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("notebooks", nargs="*")
    args = parser.parse_args()
    paths = [ROOT / "notebooks" / p for p in args.notebooks] if args.notebooks else sorted((ROOT / "notebooks").glob("0*.ipynb"))
    reports = []
    export_dir = ROOT / "notebooks/html"
    export_dir.mkdir(exist_ok=True)
    for path in paths:
        nb = nbformat.read(path, as_version=4)
        tick = time.perf_counter()
        print(f"START {path.name}", flush=True)

        def checkpoint(cell, cell_index, **kwargs):
            nbformat.write(nb, path)
            print(f"  cell {cell_index}: executed", flush=True)

        client = NotebookClient(nb, timeout=1200, kernel_name="sam3-demos",
                                resources={"metadata": {"path": str(ROOT)}},
                                allow_errors=False, on_cell_executed=checkpoint)
        status, error = "complete", None
        try:
            client.execute()
        except Exception as exc:
            status, error = "failed", str(exc)
            print(f"FAILED {path.name}: {error[-3500:]}", flush=True)
        finally:
            nbformat.write(nb, path)
            body, _ = HTMLExporter(template_name="lab").from_notebook_node(nb)
            (export_dir / f"{path.stem}.html").write_text(body)
        reports.append(dict(notebook=path.name, status=status, elapsed_seconds=time.perf_counter()-tick, error=error))
        print(f"{status.upper()} {path.name}: {reports[-1]['elapsed_seconds']:.1f} s", flush=True)
    report = ROOT / "outputs/notebook_execution.json"
    existing = json.loads(report.read_text()) if report.exists() else []
    by_name = {r["notebook"]: r for r in existing}
    by_name.update({r["notebook"]: r for r in reports})
    report.write_text(json.dumps([by_name[key] for key in sorted(by_name)], indent=2))
    if any(r["status"] != "complete" for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
