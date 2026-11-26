"""Every example notebook is the jupytext rendering of its run.py."""

from pathlib import Path

import jupytext
import pytest

EXAMPLES = sorted(Path(__file__).resolve().parents[1].glob("examples/*/run.py"))


def _cells(notebook):
    return [(c.cell_type, c.source) for c in notebook.cells]


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.parent.name)
def test_notebook_matches_script(script):
    notebook = script.with_name(script.parent.name + ".ipynb")
    assert notebook.is_file(), f"generate {notebook.name} with jupytext"
    assert _cells(jupytext.read(notebook)) == _cells(jupytext.read(script))
