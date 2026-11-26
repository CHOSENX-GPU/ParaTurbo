# SPDX-License-Identifier: MIT
"""Exercise the release exporter when it is present in the source worktree."""

import importlib.util
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "export_public.py"
pytestmark = pytest.mark.skipif(not SCRIPT.is_file(), reason="Exporter ships with the source only")


@pytest.fixture
def exporter(monkeypatch):
    spec = importlib.util.spec_from_file_location("export_public", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


PUBLIC_PATHS = [
    "README.md",
    "README.zh-CN.md",
    "assets/logo.svg",
    "docs/index.md",
    "docs/en/gallery/showcase_cases.md",
    "docs/zh/reference/api_and_cli.md",
    "src/paraturbo/__init__.py",
    "data/rotor67/rotor67.geomTurbo",
    ".github/workflows/ci.yml",
    "tools/check_private.py",
    "tools/check_private_allow.txt",
    "tools/check_notebooks.py",
    "docs/development.md",
    "benchmarks/legacy_notes.py",
    "docs/en/reference/api.md",
]
EXCLUDED_PATHS = [
    "docs/dev/api-1.0.md",
    "docs/hand" + "off.md",
    "docs/roadmap.md",
    "docs/rotor67.md",
    "docs/provenance.md",
    "docs/rotor67-endwalls.png",
    "docs/s1-interfaces.png",
    "docs/s1-periodic.png",
    "docs/s1-topology.png",
    "docs/reference/design-modify.md",
    "benchmarks/legacy/rotor67_validation.py",
    "tools/check_s1_interfaces.py",
    "tools/plot_s1_interfaces.py",
    "tools/plot_s1_periodic.py",
    "tools/plot_s1_topology.py",
    "tools/review_bulb.py",
    "tools/review_s1_layouts.py",
    "tools/review_s2m.py",
    "tools/export_public.py",
    "LICENSE.paragrid",
    "CLAUDE.md",
    ".claude/settings.json",
    "cases_private/registry.yaml",
    "reference/notes.md",
    ".work/scratch.txt",
    "examples/demo/.work/output.txt",
]


@pytest.mark.parametrize("path", PUBLIC_PATHS)
def test_includes_public_paths(exporter, path):
    assert exporter.is_public_path(path)


@pytest.mark.parametrize("path", EXCLUDED_PATHS + ["../README.md", "/README.md", ".git/config"])
def test_excludes_internal_and_invalid_paths(exporter, path):
    assert not exporter.is_public_path(path)


def _git(path, *args):
    return subprocess.run(
        ["git", *args], cwd=path, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout.strip()


def _write(root, relative, content):
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source"
    path.mkdir()
    _git(path, "init", "--template=", "-b", "main")
    _write(path, ".gitignore", ".work/\n")
    _write(path, ".gitattributes", "* text=auto eol=lf\n")
    _write(path, "README.md", "Indexed version\n")
    executable = _write(path, "tools/demo.sh", "#!/bin/sh\n")
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
    (path / "tools").mkdir(exist_ok=True)
    for name in ("check_private.py", "check_private_allow.txt"):
        shutil.copyfile(ROOT / "tools" / name, path / "tools" / name)
    _write(path, "docs/dev/notes.md", "Internal notes\n")
    _git(path, "add", "-A")
    _write(path, "README.md", "Working copy\n")
    _write(path, "reference/untracked.txt", "Local working notes\n")
    _write(path, "untracked.txt", "Local notes\n")
    return path


def test_export_creates_audited_single_commit(exporter, source):
    out = source / ".work" / "public"
    report = exporter.export_public_repo(source, out, branch="preview", message="Public snapshot")

    assert report.source == source
    assert report.out == out
    assert report.branch == _git(out, "branch", "--show-current") == "preview"
    assert report.file_count == 6
    assert report.commit_sha == _git(out, "rev-parse", "HEAD")
    assert _git(out, "rev-list", "--count", "HEAD") == "1"
    assert _git(out, "log", "-1", "--format=%s") == "Public snapshot"
    assert _git(out, "status", "--short") == _git(out, "remote") == ""
    assert _git(source, "show", ":README.md") == "Indexed version"
    assert _git(out, "show", "HEAD:README.md") == "Working copy"
    assert not (out / "docs").exists()
    assert not (out / "reference").exists()
    assert not (out / "untracked.txt").exists()
    if sys.platform != "win32":
        assert (out / "tools" / "demo.sh").stat().st_mode & stat.S_IXUSR
        assert _git(out, "ls-files", "-s", "tools/demo.sh").startswith("100755 ")

    audit = subprocess.run(
        [sys.executable, "-X", "utf8", "tools/check_private.py", "--history"],
        cwd=out, capture_output=True, text=True, encoding="utf-8", check=True,
    )
    assert audit.stdout.strip() == "0 finding(s)"


def test_destination_guards(exporter, source):
    for out in (source, source.parent, source / "docs", source / ".work"):
        with pytest.raises(RuntimeError, match="source|directory beneath"):
            exporter.export_public_repo(source, out, overwrite=True)
    assert (source / "README.md").is_file()


def test_audit_failure_preserves_previous_output(exporter, source):
    out = source / ".work" / "public"
    marker = _write(out, "previous.txt", "Existing output\n")
    with pytest.raises(RuntimeError, match="already exists"):
        exporter.export_public_repo(source, out)

    _write(source, "README.md", "P-" + "ARCH\n")
    with pytest.raises(RuntimeError, match=r"Internal process token.*README.md:1"):
        exporter.export_public_repo(source, out, overwrite=True)
    assert marker.is_file()

    _write(source, "README.md", "Working copy\n")
    report = exporter.export_public_repo(source, out, overwrite=True)
    assert not marker.exists()
    assert (report.previous_out / marker.name).read_text(encoding="utf-8") == "Existing output\n"
