"""Run each notebook in a fresh in-process Jupyter kernel and validate outputs."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import nbformat
from ipykernel.inprocess.manager import InProcessKernelManager
from nbformat.v4 import output_from_msg


def execute(path: Path, output_dir: Path | None) -> None:
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    os.chdir(path.parent)
    manager = InProcessKernelManager()
    manager.start_kernel()
    client = manager.client()
    client.start_channels()
    try:
        for number, cell in enumerate(notebook.cells, 1):
            if cell.cell_type != "code":
                continue
            client.execute(cell.source)
            result = client.shell_channel.get_msg()["content"]
            if result["status"] != "ok":
                raise RuntimeError(
                    f"{path.name}, cell {number}: {result['ename']}: {result['evalue']}"
                )
            cell.execution_count = result["execution_count"]
            cell.outputs = [
                output_from_msg(msg)
                for msg in client.iopub_channel.get_msgs()
                if msg["msg_type"]
                in {"display_data", "execute_result", "stream", "error"}
            ]
        nbformat.validate(notebook)
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            nbformat.write(notebook, output_dir / path.name)
    finally:
        client.stop_channels()
        manager.shutdown_kernel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--one", type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve() if args.output_dir else None
    if args.one:
        execute(args.one.resolve(), output)
    else:
        directory = Path(__file__).resolve().parents[1] / "notebooks"
        for path in sorted(directory.glob("*.ipynb")):
            command = [sys.executable, __file__, "--one", str(path)]
            if output:
                command += ["--output-dir", str(output)]
            subprocess.run(command, check=True, timeout=180)
            print(f"Passed {path.name}", flush=True)
