import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("check_private", ROOT / "tools" / "check_private.py")
check = importlib.util.module_from_spec(spec)
sys.modules["check_private"] = check
spec.loader.exec_module(check)

# Planted names and paths are assembled so that this file stays clean for the repository scan.
TA = "TA"
PLANTED = (f"mesh for {TA}36 rotor", f"{TA.lower()}_29 inlet", "The Duct" + "Fan nose", "duct-" + "fan")
DRIVE = "E" + ":"


def _reasons(path, text):
    return {f.reason for f in check.inspect_blob(path, text.encode())}


def test_planted_private_names_are_found():
    for text in PLANTED:
        assert "private case name" in _reasons("docs/x.md", text), text
    assert "private case name in path" in _reasons(f"examples/{TA.lower()}29/run.py", "")


def test_private_directory_and_host_paths_are_found():
    assert check.inspect_blob("cases_private/registry.yaml", b"x")
    assert "host path" in _reasons("src/a.py", f'root = "{DRIVE}/Data/geometry"')
    assert "host path" in _reasons("src/a.py", "see " + DRIVE + "\\Users\\me\\file")
    assert "host path" in _reasons("README.md", "/ho" + "me/someone/case")


def test_ordinary_text_is_clean():
    text = "Rotor 67 at 50% span; ratio 3:2; https://github.com/fneri13/paragrid; tata36x"
    assert _reasons("README.md", text) == set()
    assert _reasons("docs/a.md", "a ducted fan in general") == set()


def test_large_and_project_files_are_found():
    assert check.inspect_blob("data/big.csv", b"0" * (check.MAX_BYTES + 1))
    assert "project-only format .igg" in _reasons("data/a.igg", "")


def test_repository_is_clean():
    findings = check.scan(ROOT)
    assert not findings, "\n".join(map(str, findings))
