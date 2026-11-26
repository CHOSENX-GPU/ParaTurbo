# SPDX-License-Identifier: MIT
"""Scan public candidate files for private case names, host paths and oversized files.

Run from the repository root before committing::

    python -X utf8 tools/check_private.py            # tracked and staged files
    python -X utf8 tools/check_private.py --history  # every blob reachable in Git history
    python -X utf8 tools/check_private.py PATH ...   # explicit files

The exit status is 1 when any finding is reported.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ALLOW_FILE = Path(__file__).with_name("check_private_allow.txt")

# Private case names are assembled from parts so that this file does not match itself.
_SEP = r"[\s_.-]?"
PRIVATE_NAME = re.compile(
    r"(?i)(?<![a-z0-9])(?:"
    + "|".join(("ta" + _SEP + "29", "ta" + _SEP + "36", "duct" + _SEP + "fan"))
    + r")(?![a-z0-9])"
)
HOST_PATH = re.compile(
    r"(?i)(?:(?<![a-z0-9])[a-z]:[\\/](?:[\w.-]+[\\/])*[\w.-]+"
    r"|\\\\[\w.-]+\\[\w$.-]+"
    r"|(?<![:/\w.])/(?:home|users|mnt|private|volumes)/[\w.-]+)"
)
PROJECT_FORMATS = {".igg", ".trb", ".geom", ".bcs", ".qualityreport"}
BINARY_FORMATS = {".png", ".jpg", ".jpeg", ".gif", ".npz", ".pdf", ".whl", ".zip"}
MAX_BYTES = 1_000_000
PRIVATE_DIR = "cases_private"


@dataclass(frozen=True)
class Finding:
    """One reason why a file must not be published."""

    path: str
    line: int | None
    reason: str

    def __str__(self) -> str:
        """Return ``path:line: reason``."""
        where = self.path if self.line is None else f"{self.path}:{self.line}"
        return f"{where}: {self.reason}"


def load_allowlist(path: Path = ALLOW_FILE) -> set[str]:
    """Return repository-relative POSIX paths exempted from content checks."""
    if not path.is_file():
        return set()
    entries = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            entries.add(line)
    return entries


def inspect_blob(path: str, data: bytes, allow: frozenset[str] = frozenset()) -> list[Finding]:
    """Return findings for one file given its repository path and content."""
    posix = PurePosixPath(path.replace("\\", "/"))
    name = posix.as_posix()
    if posix.parts and posix.parts[0] == PRIVATE_DIR:
        return [Finding(name, None, f"file inside {PRIVATE_DIR}/")]
    findings = []
    if PRIVATE_NAME.search(name):
        findings.append(Finding(name, None, "private case name in path"))
    suffix = posix.suffix.lower()
    if suffix in PROJECT_FORMATS:
        findings.append(Finding(name, None, f"project-only format {suffix}"))
    if len(data) > MAX_BYTES and name not in allow:
        findings.append(Finding(name, None, f"{len(data)} bytes exceeds {MAX_BYTES}"))
    if suffix in BINARY_FORMATS or name in allow or b"\0" in data[:8192]:
        return findings
    text = data.decode("utf-8", errors="replace")
    for number, line in enumerate(text.splitlines(), 1):
        if PRIVATE_NAME.search(line):
            findings.append(Finding(name, number, "private case name"))
        elif HOST_PATH.search(line):
            findings.append(Finding(name, number, "host path"))
    return findings


def _git(*args: str, root: Path, data: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=root, input=data, capture_output=True, check=True
    ).stdout


def _candidates(root: Path) -> list[str]:
    tracked = _git("ls-files", "-z", "--cached", root=root).split(b"\0")
    return sorted({item.decode() for item in tracked if item})


def _history_blobs(root: Path) -> list[tuple[str, str]]:
    blobs: dict[str, str] = {}
    for line in _git("rev-list", "--all", "--objects", root=root).decode().splitlines():
        sha, _, path = line.partition(" ")
        if path:
            blobs.setdefault(sha, path)
    kinds = _git("cat-file", "--batch-check", root=root, data="\n".join(blobs).encode())
    rows = (row.split() for row in kinds.decode().splitlines())
    return [(row[0], blobs[row[0]]) for row in rows if len(row) > 1 and row[1] == "blob"]


def scan(root: Path = ROOT, *, history: bool = False, files: list[Path] | None = None):
    """Return all findings for the selected files of the repository at ``root``."""
    allow = frozenset(load_allowlist())
    findings: list[Finding] = []
    if files:
        for path in files:
            rel = path.resolve().relative_to(root.resolve()).as_posix()
            findings += inspect_blob(rel, path.read_bytes(), allow)
    elif history:
        for sha, path in _history_blobs(root):
            findings += inspect_blob(path, _git("cat-file", "blob", sha, root=root), allow)
    else:
        for path in _candidates(root):
            if (root / path).is_file():
                findings += inspect_blob(path, (root / path).read_bytes(), allow)
    return sorted(set(findings), key=lambda f: (f.path, f.line or 0, f.reason))


def main() -> int:
    """Run the scan and print one line per finding."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--history", action="store_true", help="scan every blob in history")
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    findings = scan(history=args.history, files=args.files)
    for finding in findings:
        print(finding)
    print(f"{len(findings)} finding(s)")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
