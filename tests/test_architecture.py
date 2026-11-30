# SPDX-License-Identifier: MIT
"""Release contracts for package boundaries, public entry points, and bundled data."""

import ast
import hashlib
import re
import tomllib
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path
from types import ModuleType

import pytest

import paraturbo as pt
from paraturbo import cli

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "paraturbo"
FORBIDDEN_IMPORTS = {"paragrid", "tetgen", "shapely"}
FORBIDDEN_LAYERS = {
    "geometry": {"fields", "grid", "design", "export", "cli", "plot"},
    "fields": {"grid", "design", "plot", "cli", "export"},
    "grid": {"fields", "design", "export", "plot", "cli"},
    "design": {"export", "cli", "plot"},
    "export": {"plot", "cli"},
    "turbo": {"export", "plot", "cli"},
}
LAZY_LAYER_IMPORTS = {
    ("geometry/model.py", ("Machine", "plot")): "paraturbo.plot.machine",
    ("fields/chart.py", ("BladeSkins", "save")): "paraturbo.export.blade",
    ("design/compare.py", ("Comparison", "plot")): "paraturbo.plot.compare",
}

CASE_DIRECTORIES = {"rotor67", "rotor37", "stage35", "tuda_glr"}


def _type_checking_guard(test: ast.expr) -> bool:
    return (
        isinstance(test, ast.Name) and test.id == "TYPE_CHECKING"
        or isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    )


def _imports(
    node: ast.AST,
    package: str,
    scope: tuple[str, ...] = (),
    in_function: bool = False,
    type_only: bool = False,
) -> Iterator[tuple[str, int, tuple[str, ...], bool, bool]]:
    if isinstance(node, ast.Import):
        for name in node.names:
            yield name.name, node.lineno, scope, in_function, type_only
        return
    if isinstance(node, ast.ImportFrom):
        module = "." * node.level + (node.module or "")
        base = resolve_name(module, package)
        for name in node.names:
            yield f"{base}.{name.name}", node.lineno, scope, in_function, type_only
        return
    if isinstance(node, ast.If) and _type_checking_guard(node.test):
        for child in node.body:
            yield from _imports(child, package, scope, in_function, type_only=True)
        for child in node.orelse:
            yield from _imports(child, package, scope, in_function, type_only)
        return
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        scope += (node.name,)
        in_function |= isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    for child in ast.iter_child_nodes(node):
        yield from _imports(child, package, scope, in_function, type_only)


def test_declared_dependencies() -> None:
    with (ROOT / "pyproject.toml").open("rb") as stream:
        config = tomllib.load(stream)
    project = config["project"]
    runtime = project["dependencies"]
    names = {re.split(r"[^\w.-]", entry, maxsplit=1)[0].lower() for entry in runtime}
    assert names == {"numpy", "scipy", "pyyaml"}

    banned = re.compile(r"\b(?:paragrid|tetgen|shapely|turboautomesh)\b", re.IGNORECASE)
    sections = {
        "project.dependencies": runtime,
        "project.optional-dependencies": project["optional-dependencies"],
        "build-system.requires": config["build-system"]["requires"],
        "dependency-groups": config.get("dependency-groups", {}),
    }
    for section, requirements in sections.items():
        assert not banned.search(str(requirements)), section


def test_import_boundaries() -> None:
    violations = []
    for path in sorted(SOURCE.rglob("*.py")):
        relative = path.relative_to(SOURCE)
        module_path = relative.as_posix()
        package = ".".join(("paraturbo", *relative.parts[:-1]))
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(relative))
        forbidden_layers = FORBIDDEN_LAYERS.get(relative.parts[0], set())
        for target, line, scope, in_function, type_only in _imports(tree, package):
            root, _, tail = target.partition(".")
            layer = tail.partition(".")[0]
            if root in FORBIDDEN_IMPORTS:
                violations.append(f"{relative}:{line}: forbidden import {target}")
            if root == "turboautomesh":
                adapter_type = type_only and target == (
                    "turboautomesh.operators.flowpath.FlowPathConfig"
                )
                if module_path != "grid/tam.py" or not (in_function or adapter_type):
                    violations.append(f"{relative}:{line}: TurboAutoMesh import must be lazy")
            if type_only or root != "paraturbo" or layer not in forbidden_layers:
                continue
            lazy_target = LAZY_LAYER_IMPORTS.get((module_path, scope))
            if in_function and lazy_target and (
                target == lazy_target or target.startswith(f"{lazy_target}.")
            ):
                continue
            violations.append(f"{relative}:{line}: forbidden layer import {target}")
    assert not violations, "\n".join(violations)


def test_source_hygiene() -> None:
    violations = []
    for path in sorted(SOURCE.rglob("*.py")):
        relative = path.relative_to(SOURCE).as_posix()
        source = path.read_text(encoding="utf-8")
        if not source.startswith("# SPDX-License-Identifier: MIT\n"):
            violations.append(f"{relative}: missing MIT SPDX header")

        lines = source.splitlines()
        if relative == "cases/__init__.py":
            # The existing local-case fallback and its documentation stay in the registry.
            for allowed_line in (
                "environment variable ``PARATURBO_PRIVATE_CASES`` (or in ``cases_private/`` of a source",
                '_SOURCE_PRIVATE = Path(__file__).resolve().parents[3] / "cases_private"',
            ):
                if allowed_line in lines:
                    lines.remove(allowed_line)
        for token in ("MPL-2.0", "cases_private", "P-ARCH", "release-1.0", "HANDOFF"):
            if any(token in line for line in lines):
                violations.append(f"{relative}: unexpected {token!r}")
    assert not violations, "\n".join(violations)


def test_public_api_and_cli() -> None:
    assert pt.__version__ == "1.1.0"
    for module in (pt, pt.design):
        for name in module.__all__:
            getattr(module, name)
    assert isinstance(pt.design.modify, ModuleType)
    assert isinstance(pt.design.compare, ModuleType)
    assert callable(pt.modify)
    assert callable(pt.compare)
    assert callable(cli.main)


def test_bundled_data_matches_sha256_manifests() -> None:
    data = ROOT / "data"
    assert {entry.name for entry in data.iterdir() if entry.is_dir()} == CASE_DIRECTORIES
    checked = set()
    for case in sorted(CASE_DIRECTORIES):
        directory = data / case
        manifest = directory / "SHA256SUMS"
        for line in manifest.read_text(encoding="utf-8").splitlines():
            digest, separator, name = line.partition("  ")
            assert separator and name and re.fullmatch(r"[0-9a-f]{64}", digest), (manifest, line)
            path = (directory / name).resolve()
            assert path.is_relative_to(directory.resolve()), (manifest, name)
            assert path not in checked, f"Duplicate manifest entry for {path}"
            assert path.is_file(), path
            assert path.stat().st_size < 1_000_000, path
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
            checked.add(path)
    assert len(checked) == 291


@pytest.mark.parametrize("name", ["rotor67", "rotor67_closed"])
def test_bundled_rotor67_loads(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Use the bundled registry even if the user's environment has a private override.
    monkeypatch.setenv("PARATURBO_PRIVATE_CASES", str(ROOT / "data"))
    path = pt.data_path(f"rotor67/{name}.geomTurbo")
    assert path.is_file()
    for machine in (pt.load(path), pt.cases.load(name)):
        assert [row.blade_count for row in machine.rows] == [22]
