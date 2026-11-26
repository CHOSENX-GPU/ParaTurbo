# SPDX-License-Identifier: MIT
"""Run the numbered showcase scripts and collect their figures."""

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
TIME_LIMIT_SECONDS = 120


def _pngs(directory: Path) -> dict[str, int]:
    return {
        path.name: path.stat().st_mtime_ns for path in directory.glob("*.png") if path.is_file()
    }


def _run(script: Path, output: Path, style: Path | None) -> bool:
    case = script.parent.name
    command = [sys.executable, "-X", "utf8", str(script), "--output", str(output)]
    if style is not None:
        command.extend(("--style", str(style)))
    before = _pngs(output)
    print(f"[{case}] running", flush=True)
    start = perf_counter()
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env={**os.environ, "MPLBACKEND": "Agg"},
            timeout=TIME_LIMIT_SECONDS,
            check=False,
        )
        elapsed = perf_counter() - start
        status = "ok" if result.returncode == 0 else f"exit {result.returncode}"
        if elapsed > TIME_LIMIT_SECONDS:
            status = f"exceeded {TIME_LIMIT_SECONDS} s"
    except subprocess.TimeoutExpired:
        elapsed = perf_counter() - start
        status = f"timed out after {TIME_LIMIT_SECONDS} s"
    except OSError as error:
        elapsed = perf_counter() - start
        status = str(error)
    produced = sorted(name for name, stamp in _pngs(output).items() if before.get(name) != stamp)
    png_list = ", ".join(produced) or "(none)"
    print(f"[{case}] {status}, {elapsed:.3f} s; PNGs: {png_list}", flush=True)
    return status == "ok"


def main(argv: Sequence[str] | None = None) -> int:
    """Run selected showcases and return a shell status.

    Pass comma-separated case numbers (with optional leading zeros) or full
    directory names.

    Examples
    --------
    >>> main(["--cases", "04,05,06"])  # doctest: +SKIP
    0
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/output/gallery"))
    parser.add_argument("--style", type=Path)
    parser.add_argument("--cases", help="Comma-separated case numbers or full directory names")
    args = parser.parse_args(argv)
    scripts = sorted(ROOT.glob("examples/0*/run.py"))
    if args.cases is not None:
        tokens = (part.strip() for part in args.cases.split(","))
        selected = {
            token.lstrip("0").zfill(2) if token.isascii() and token.isdecimal() else token
            for token in tokens
        }
        names = {script.parent.name for script in scripts}
        prefixes = {name.split("_", 1)[0] for name in names}
        unknown = selected - names - prefixes
        if unknown:
            unexpected = ", ".join(repr(key) for key in sorted(unknown))
            parser.error(f"unknown case selector(s): {unexpected}")
        scripts = [
            script
            for script in scripts
            if script.parent.name in selected or script.parent.name.split("_", 1)[0] in selected
        ]
    if not scripts:
        parser.error("no numbered showcase scripts found")

    output = args.out.resolve()
    style = args.style.resolve() if args.style is not None else None
    passed = [_run(script, output / script.parent.name, style) for script in scripts]
    print(f"Gallery: {sum(passed)}/{len(passed)} cases passed.")
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
