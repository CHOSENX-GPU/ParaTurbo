# Contributing to ParaTurbo

Thank you for contributing to **ParaTurbo**. Human contributors and AI coding agents follow the same engineering contracts defined here and in [AGENTS.md](AGENTS.md).

## 1. Local Setup

```bash
git clone https://github.com/CHOSENX-GPU/ParaTurbo.git
cd ParaTurbo
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,review]"
```

All four public benchmark cases (`rotor67`, `rotor37`, `stage35`, `tuda_glr`) ship inside `data/` and verify their SHA-256 digests automatically; optional local geometries may be pointed to with `PARATURBO_PRIVATE_CASES`.

## 2. Branching & Pull Request Workflow

1. **Do not commit or push directly to `master` / `main`.**
2. Branch off `master` using Conventional prefixes (`feat/<topic>`, `fix/<topic>`, `refactor/<topic>`, `docs/<topic>`).
3. Write commit messages using **Conventional Commits** (`feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`), and explicitly note any numerical output changes in both the commit body and [CHANGELOG.md](CHANGELOG.md).
4. Open Pull Requests via the GitHub CLI (`gh pr create`) after all local checks below pass.

## 3. Required Checks Before Opening a PR

Run the exact same verification suite enforced by [.github/workflows/ci.yml](.github/workflows/ci.yml):

```bash
ruff check src tests benchmarks examples
python -X utf8 tools/check_private.py
python -X utf8 -m pytest -q -m "not slow"
python -X utf8 -m pytest -q tests/test_architecture.py tests/test_golden.py tests/test_doctests.py tests/test_examples.py
```

If you edit an `examples/*/run.py` script, re-synchronize its paired notebook:

```bash
python -X utf8 -m jupytext --to ipynb examples/<case>/run.py -o examples/<case>/<case>.ipynb
```

## 4. Architecture & Hygiene Invariants

Before editing code, read [AGENTS.md](AGENTS.md) and inspect [tests/test_architecture.py](tests/test_architecture.py):

- **Dependency budget**: runtime dependencies stay strictly `numpy`, `scipy`, and `PyYAML`. Never declare or import `paragrid`, `tetgen`, or `shapely`; `turboautomesh` may only be imported lazily inside `paraturbo.grid.tam`.
- **Unidirectional package layering**: `geometry/` & `cases/` &rarr; `fields/` / `grid/` / `turbo/` &rarr; `export/` / `plot/` &rarr; `design/` &rarr; top-level façade & `cli.py`. Do not introduce reverse runtime imports or cross-imports between `fields/` and `grid/`.
- **Public API & docstring rules**: Python 3.11+, type annotations, NumPy-style docstrings with SI units and runnable `Examples` sections, `# SPDX-License-Identifier: MIT` headers on every file under `src/paraturbo/`, and actionable `ParaTurboError` subclasses.
- **No GPL/AGPL code and no host paths**: never copy/import GPL/AGPL source code, commit binaries outside the locked `data/`/`golden/`/`assets/` allowances, or write local filesystem paths into tracked files.

## 5. Working with AI Coding Agents

Whether you use **Antigravity**, **Codex**, **Claude Code**, or **Cursor**:

1. Ensure the agent reads [AGENTS.md](AGENTS.md) before modifying code.
2. Never allow an agent to loosen golden tolerances (`1e-12` in `tests/test_golden.py`), bypass `tests/test_architecture.py`, or skip `tools/check_private.py`.
3. Every contributor is responsible for inspecting diffs and independently re-running tests before opening a PR.
