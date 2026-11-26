"""Execute each selected notebook with the current interpreter and save its result under .work."""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = root / ".work/notebooks"
    spec = out / "jupyter/kernels/paraturbo"
    spec.mkdir(parents=True, exist_ok=True)
    (spec / "kernel.json").write_text(
        json.dumps(
            dict(
                argv=[
                    sys.executable,
                    "-m",
                    "ipykernel_launcher",
                    "-f",
                    "{connection_file}",
                ],
                language="python",
                display_name="ParaTurbo",
            )
        ),
        encoding="utf8",
    )
    os.environ.update(
        JUPYTER_PATH=str(out / "jupyter"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )

    def execute(path):
        path = path.resolve()
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        result = out / path.name
        try:
            NotebookClient(
                nb,
                kernel_name="paraturbo",
                timeout=900,
                resources={"metadata": {"path": str(path.parent)}},
                record_timing=False,
            ).execute()
            nbformat.write(nb, result)
            (out / (path.stem + ".log")).write_text("passed\n", encoding="utf8")
            return path.name, "passed"
        except Exception as error:
            (out / (path.stem + ".log")).write_text(str(error), encoding="utf8")
            return path.name, "failed"

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = dict(pool.map(execute, args.paths))
    print(json.dumps(results, indent=2))
    return int("failed" in results.values())


if __name__ == "__main__":
    raise SystemExit(main())
