# SPDX-License-Identifier: MIT
"""Validate bilingual documentation links and execute workflow snippets."""

import ast
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ("en", "zh")
HOW_TO = "how-to/optimisation_and_bfm_workflow.md"
TUTORIAL = "tutorials/stage35_channel_and_doe.md"
REFERENCES = [
    f"docs/{language}/reference/{name}.md"
    for language in LANGUAGES
    for name in ("api_and_cli", "conventions_and_schemas")
]
PYTHON_BLOCK = re.compile(r"^```python\s*\n(.*?)^```\s*$", re.MULTILINE | re.DOTALL)
INLINE_LINK = re.compile(r"\]\(\s*(?:<([^>]+)>|([^\s)]+))")
LINK_DEFINITION = re.compile(r"^ {0,3}\[[^\]\n]+\]:\s*(?:<([^>]+)>|([^\s]+))", re.MULTILINE)


def test_reference_docs_are_trackable():
    assert all((ROOT / path).is_file() for path in REFERENCES)
    patterns = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/reference/" in patterns
    assert "reference/" not in patterns

    if shutil.which("git") and (ROOT / ".git").exists():
        probe = "reference/trackability-probe.md"
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "--", probe, *REFERENCES],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.splitlines() == [probe]


def test_relative_doc_links_resolve():
    broken = []
    for language in LANGUAGES:
        for path in sorted((ROOT / "docs" / language).rglob("*.md")):
            content = path.read_text(encoding="utf-8")
            for angle_path, bare_path in INLINE_LINK.findall(content) + LINK_DEFINITION.findall(content):
                target = urlsplit(angle_path or bare_path)
                if target.scheme or target.netloc or not target.path or target.path.startswith("/"):
                    continue
                if not (path.parent / unquote(target.path)).exists():
                    broken.append(f"{path.relative_to(ROOT)}: {angle_path or bare_path}")
    assert not broken, "\n".join(broken)


@pytest.mark.parametrize("document", (HOW_TO, TUTORIAL), ids=("optimisation-bfm", "stage35-doe"))
def test_documented_workflow_runs(document, tmp_path, monkeypatch):
    path = ROOT / "docs" / "en" / document
    content = path.read_text(encoding="utf-8")
    blocks = list(PYTHON_BLOCK.finditer(content))
    assert blocks
    translated_path = ROOT / "docs" / "zh" / document
    translated_blocks = PYTHON_BLOCK.findall(translated_path.read_text(encoding="utf-8"))
    # Verify both languages share the executable code, then run each workflow once.
    assert [ast.dump(ast.parse(block[1])) for block in blocks] == [
        ast.dump(ast.parse(code)) for code in translated_blocks
    ]
    monkeypatch.chdir(tmp_path)

    namespace = {}
    for block in blocks:
        line_offset = content.count("\n", 0, block.start(1))
        code = compile("\n" * line_offset + block[1], str(path), "exec")
        exec(code, namespace)

    if document == HOW_TO:
        assert len(namespace["dv_pod"]) == namespace["n_modes"]
        assert len(namespace["dv_surface"]) == namespace["n_modes"]
        assert namespace["sampled"].blade_present.any()
        assert all((tmp_path / ".work" / name).is_file() for name in ("dv.yaml", "r37_doe.npz", "grid.csv"))
    else:
        assert len(namespace["dv_modal"]) == 3
        assert namespace["mesh"].clearance_indices == {"row0.tip": 93, "row1.hub": 7}
        assert np.isfinite(namespace["d_sob"]).all()
        assert (tmp_path / ".work" / "rotor37_lhs.npz").is_file()
