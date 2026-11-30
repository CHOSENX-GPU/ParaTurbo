# SPDX-License-Identifier: MIT
"""Build and audit a single-commit public snapshot of a ParaTurbo worktree."""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRECTORIES = {
    "docs/dev", "docs/reference", "benchmarks/legacy",
    ".claude", "cases_private", "reference", ".work",
}
EXCLUDED_FILES = {
    "docs/handoff.md",
    "docs/roadmap.md",
    "docs/rotor67.md",
    "docs/provenance.md",
    "docs/rotor67-endwalls.png",
    "docs/s1-interfaces.png",
    "docs/s1-periodic.png",
    "docs/s1-topology.png",
    "tools/check_s1_interfaces.py",
    "tools/plot_s1_interfaces.py",
    "tools/plot_s1_periodic.py",
    "tools/plot_s1_topology.py",
    "tools/review_bulb.py",
    "tools/review_s1_layouts.py",
    "tools/review_s2m.py",
    "tools/export_public.py",
    "license.paragrid",
    "claude.md",
}
PROCESS_TOKENS = (
    "P-" + "ARCH", *(f"Wave {n}" for n in range(1, 6)),
    "wt-" + "p1", "wt-" + "r3", "HAND" + "OFF", "release-" + "1.0",
)
GIT_LOCATION_ENV = {
    "GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_QUARANTINE_PATH", "GIT_NAMESPACE",
}


@dataclass(frozen=True)
class ExportReport:
    """Paths, branch, file count, and commit SHA of an audited export."""

    source: Path
    out: Path
    branch: str
    file_count: int
    commit_sha: str
    previous_out: Path | None = None


def is_public_path(rel_posix: str) -> bool:
    """Return whether a repository-relative path is eligible for export.

    Parameters
    ----------
    rel_posix : str
        Relative path with forward-slash separators.

    Returns
    -------
    bool
        Whether the path is eligible.

    Examples
    --------
    >>> is_public_path("docs/index.md")
    True
    >>> is_public_path("docs/dev/notes.md")
    False
    """
    path = PurePosixPath(rel_posix.casefold())
    if not path.parts or path.is_absolute() or "\\" in rel_posix or ":" in rel_posix:
        return False
    if {"..", ".git", ".work"}.intersection(path.parts):
        return False
    if path.as_posix() in EXCLUDED_FILES:
        return False
    return not any(
        part.as_posix() in EXCLUDED_DIRECTORIES for part in (path, *path.parents)
    )


def _git_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key not in GIT_LOCATION_ENV}


def _git(
    root: Path, *args: str, allowed: tuple[int, ...] = (0,),
) -> subprocess.CompletedProcess[bytes]:
    result = subprocess.run(
        ["git", *args], cwd=root, env=_git_env(), capture_output=True, check=False,
    )
    if result.returncode not in allowed:
        error = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {args[0]} failed in {root}: {error or result.returncode}")
    return result


def _tracked_paths(root: Path) -> set[str]:
    listing = _git(root, "ls-files", "-z").stdout
    return {os.fsdecode(name) for name in listing.split(b"\0") if name}


def _check_destination(source: Path, out: Path, overwrite: bool) -> None:
    if source.is_relative_to(out) or ".git" in (part.casefold() for part in out.parts):
        raise RuntimeError(f"Output would overlap the source or Git metadata: {out}")
    if out.is_relative_to(source):
        rel = out.relative_to(source)
        if len(rel.parts) == 1 or _git(
            source, "check-ignore", "-q", "--", f"{rel.parent.as_posix()}/", allowed=(0, 1),
        ).returncode or _git(
            source, "check-ignore", "-q", "--", f"{rel.as_posix()}/", allowed=(0, 1),
        ).returncode:
            raise RuntimeError("Choose an output outside the source or below an ignored directory.")
    if out.exists() and (not overwrite or not out.is_dir()):
        raise RuntimeError(f"Output already exists: {out}. Choose another path or use --overwrite.")


def _copy_files(source: Path, snapshot: Path, paths: set[str]) -> None:
    for rel in sorted(paths):
        original = source / rel
        if original.is_symlink() or original.resolve() != original or not original.is_file():
            raise RuntimeError(f"Restore the tracked regular file before exporting: {rel}")
        target = snapshot / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(original, target)


def _remove_readonly_file(
    remove: Callable[[str], None],
    path: str,
    error: tuple[type[BaseException], BaseException, object],
) -> None:
    if os.name != "nt" or not isinstance(error[1], PermissionError) or not Path(path).is_file():
        raise error[1]
    os.chmod(path, stat.S_IWRITE)
    remove(path)


def _commit(snapshot: Path, branch: str, message: str) -> None:
    _git(snapshot, "init", "--template=", "-b", branch)
    _git(snapshot, "add", "-A", "-f")
    for role in ("AUTHOR", "COMMITTER"):
        if _git(snapshot, "var", f"GIT_{role}_IDENT", allowed=(0, 128)).returncode:
            _git(snapshot, "config", "--local", "user.name", "ParaTurbo Release")
            _git(snapshot, "config", "--local", "user.email", "release@paraturbo.invalid")
            break
    _git(snapshot, "-c", "core.hooksPath=.git/hooks", "commit", "--no-gpg-sign", "-m", message)


def _audit(snapshot: Path, paths: set[str]) -> None:
    if _git(snapshot, "rev-list", "--count", "HEAD").stdout.strip() != b"1":
        raise RuntimeError("Expected exactly one commit in the export.")
    files = set()
    for current, dirs, names in os.walk(snapshot):
        if Path(current) == snapshot:
            dirs.remove(".git")
        for name in (*dirs, *names):
            rel = (Path(current) / name).relative_to(snapshot).as_posix()
            if not is_public_path(rel):
                raise RuntimeError(f"Excluded path in export: {rel}")
        files.update((Path(current) / name).relative_to(snapshot).as_posix() for name in names)
    if files != paths or _tracked_paths(snapshot) != paths:
        raise RuntimeError("Exported and staged files must match the selected source paths.")
    if _git(snapshot, "status", "--porcelain").stdout or _git(snapshot, "remote").stdout:
        raise RuntimeError("Expected a clean export without Git remotes.")

    patterns = [arg for token in PROCESS_TOKENS for arg in ("-e", token)]
    matches = _git(
        snapshot, "grep", "-I", "-i", "-F", "-n", *patterns, "HEAD", "--", allowed=(0, 1),
    ).stdout.decode("utf-8", errors="replace")
    # The architecture test declares the strings it checks for in package source.
    definition = (
        'for token in ("MPL-2.0", "cases_private", '
        f'"{PROCESS_TOKENS[0]}", "{PROCESS_TOKENS[-1]}", "{PROCESS_TOKENS[-2]}"):'
    )
    for match in matches.splitlines():
        _, path, number, content = match.split(":", 3)
        if path == "tests/test_architecture.py" and content.strip() == definition:
            continue
        raise RuntimeError(f"Internal process token in exported text: {path}:{number}")

    result = subprocess.run(
        [sys.executable, "-X", "utf8", "tools/check_private.py", "--history"],
        cwd=snapshot, env=_git_env(), capture_output=True, text=True, encoding="utf-8", check=False,
    )
    if result.returncode or result.stdout.strip() != "0 finding(s)":
        detail = (result.stdout + result.stderr).strip()
        raise RuntimeError(f"Private history audit failed:\n{detail}")


def export_public_repo(
    source: Path,
    out: Path,
    *,
    branch: str = "main",
    message: str = "ParaTurbo v1.0.0",
    overwrite: bool = False,
) -> ExportReport:
    """Export audited working copies of the source repository's tracked files.

    Parameters
    ----------
    source : pathlib.Path
        Root of the source Git worktree.
    out : pathlib.Path
        Destination outside the source, or below an ignored directory such as ``.work/``.
    branch : str, optional
        Initial Git branch name.
    message : str, optional
        Message for the initial commit.
    overwrite : bool, optional
        Replace an existing output after a successful audit, keeping its previous
        contents in a sibling backup directory.

    Returns
    -------
    ExportReport
        Summary of the completed export.

    Raises
    ------
    RuntimeError
        If the source, destination, Git operation, or audit is invalid.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     report = export_public_repo(ROOT, Path(directory) / "public")
    ...     print(report.branch)
    main
    """
    source = source.resolve()
    if out.is_symlink() or (sys.version_info >= (3, 12) and out.is_junction()):
        raise RuntimeError(f"Choose a destination that is not a link: {out}")
    out = out.resolve()
    if (
        not source.is_dir()
        or _git(source, "rev-parse", "--is-inside-work-tree").stdout.strip() != b"true"
        or _git(source, "rev-parse", "--show-prefix").stdout.strip()
    ):
        raise RuntimeError(f"Choose the root of a Git worktree as the source: {source}")
    _check_destination(source, out, overwrite)
    tracked = _tracked_paths(source)
    if out.is_relative_to(source):
        relative = PurePosixPath(out.relative_to(source).as_posix().casefold())
        if any(
            PurePosixPath(name.casefold()).is_relative_to(relative)
            or relative.is_relative_to(PurePosixPath(name.casefold()))
            for name in tracked
        ):
            raise RuntimeError(f"Output overlaps tracked source paths: {out}")
    paths = {path for path in tracked if is_public_path(path)}
    if "tools/check_private.py" not in paths:
        raise RuntimeError("The source must track tools/check_private.py for the history audit.")

    out.parent.mkdir(parents=True, exist_ok=True)
    previous = None
    snapshot = out.parent / f".public-export-{uuid4().hex}"
    snapshot.mkdir()
    try:
        _copy_files(source, snapshot, paths)
        _commit(snapshot, branch, message)
        _audit(snapshot, paths)
        sha = _git(snapshot, "rev-parse", "HEAD").stdout.decode("ascii").strip()
        _check_destination(source, out, overwrite)
        if out.exists():
            previous = out.with_name(f".{out.name}-previous-{uuid4().hex}")
            out.rename(previous)
        try:
            snapshot.rename(out)
        except OSError:
            if previous is not None:
                previous.rename(out)
            raise
    finally:
        if snapshot.is_dir():
            if snapshot.resolve() != snapshot or not snapshot.is_relative_to(out.parent):
                raise RuntimeError(f"Staging directory moved unexpectedly: {snapshot}")
            shutil.rmtree(snapshot, onerror=_remove_readonly_file)
    return ExportReport(source, out, branch, len(paths), sha, previous)


def main() -> int:
    """Run the exporter command-line interface and print the audit summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--branch", default="main")
    parser.add_argument("--message", default="ParaTurbo v1.0.0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        report = export_public_repo(
            args.source, args.out, branch=args.branch, message=args.message,
            overwrite=args.overwrite,
        )
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"Public export failed: {exc}\n")
    print(
        f"Source: {report.source}\nOutput: {report.out}\nBranch: {report.branch}\n"
        f"Exported files: {report.file_count}\nCommit: {report.commit_sha}\n"
        "Audit: PASS (single commit, public paths, no process tokens outside audit definitions, "
        "0 private findings)"
    )
    if report.previous_out is not None:
        print(f"Previous output: {report.previous_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
