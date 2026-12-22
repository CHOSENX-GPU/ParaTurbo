# SPDX-License-Identifier: MIT
"""Registry of named geometry cases.

Public cases are bundled with the package (``data/``). Private cases can be added
locally: put a ``registry.yaml`` with the same layout in a directory named by the
environment variable ``PARATURBO_PRIVATE_CASES`` (or in ``cases_private/`` of a source
checkout). Each private entry gives ``geometry`` relative to that file and its
``sha256``; the file is checked before it is read. Private entries never ship.
"""

from __future__ import annotations

import hashlib
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml

from paraturbo._data import data_path
from paraturbo.errors import ReadError

from .catalog import Catalog

if TYPE_CHECKING:
    from paraturbo.geometry.model import AxialMachine

__all__ = ["CaseInfo", "Catalog", "discover", "info", "list_cases", "load"]

PRIVATE_ENV = "PARATURBO_PRIVATE_CASES"
_SOURCE_PRIVATE = Path(__file__).resolve().parents[3] / "cases_private"


class _UnknownCaseError(ReadError, KeyError):
    """Keep lookup handlers compatible while reporting a ParaTurbo read error."""


@dataclass(frozen=True)
class CaseInfo:
    """Description of one registered case.

    Attributes
    ----------
    name : str
        Registry key, for example ``"stage35"``.
    title, kind : str
        Human-readable name and machine type.
    rows : int
        Number of blade rows.
    tier : {"bundled", "private"}
        Where the geometry comes from.
    geometry : pathlib.Path
        Geometry file (geomTurbo or TurboGeom manifest).
    source, licence : str
        Origin of the geometry and its redistribution basis.
    sha256 : str or None
        Expected SHA-256 of ``geometry`` (required for private cases).
    recommended : mapping
        Controls used for this case so far, for example ``{"s2m": {...}, "s1_spans": [...]}``.
    """

    name: str
    title: str
    kind: str
    rows: int
    tier: Literal["bundled", "private"]
    geometry: Path
    source: str
    licence: str
    sha256: str | None = None
    recommended: Mapping[str, Any] = field(default_factory=dict)

    def path(self) -> Path:
        """Return the geometry path after checking that it exists and matches ``sha256``.

        Raises
        ------
        ReadError
            The file is missing or its checksum differs.
        """
        if not self.geometry.is_file():
            raise ReadError(f"Case {self.name}: geometry file {self.geometry.name} is missing.")
        if self.sha256 is not None:
            digest = hashlib.sha256(self.geometry.read_bytes()).hexdigest()
            if digest != self.sha256:
                raise ReadError(
                    f"Case {self.name}: {self.geometry.name} has SHA-256 {digest[:12]}..., "
                    f"expected {self.sha256[:12]}...; restore the original file."
                )
        return self.geometry


def _entries(text: str) -> dict[str, dict]:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ReadError("Fix the YAML syntax in the case registry.") from exc
    data = {} if data is None else data
    if not isinstance(data, dict):
        raise ReadError("Supply a YAML mapping for the case registry.")
    cases = data.get("cases", {})
    if not isinstance(cases, dict):
        raise ReadError("A case registry needs a 'cases' mapping.")
    for name, entry in cases.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise ReadError("Give each case a string name and a mapping of registry fields.")
        if not isinstance(entry.get("geometry"), str) or not entry["geometry"]:
            raise ReadError(f"Case {name}: set 'geometry' to the path of the geometry file.")
    return cases


def _info(name: str, entry: dict, tier: str, base: Path, sha: str | None) -> CaseInfo:
    try:
        return CaseInfo(
            name=name,
            title=str(entry.get("title", name)),
            kind=str(entry.get("kind", "")),
            rows=int(entry["rows"]),
            tier=tier,
            geometry=base / entry["geometry"],
            source=str(entry.get("source", "")),
            licence=str(entry.get("licence", "")),
            sha256=sha,
            recommended=entry.get("recommended", {}) or {},
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ReadError(f"Case {name}: incomplete registry entry ({exc}).") from exc


def _bundled_sha(relative: str) -> str | None:
    case_dir, _, file_name = relative.partition("/")
    try:
        manifest = "SHA256SUMS" if file_name == "geometry.toml" else "SOURCE.sha256"
        sums = data_path(f"{case_dir}/{manifest}").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    for line in sums.splitlines():
        digest, _, name = line.partition("  ")
        if name == file_name:
            return digest
    return None


def _private_registry() -> Path | None:
    root = os.environ.get(PRIVATE_ENV)
    candidates = [Path(root)] if root else [_SOURCE_PRIVATE]
    for directory in candidates:
        if (directory / "registry.yaml").is_file():
            return directory / "registry.yaml"
    return None


def _registry(include_private: bool) -> dict[str, CaseInfo]:
    text = files("paraturbo.cases").joinpath("registry.yaml").read_text(encoding="utf-8")
    cases = {}
    for name, entry in _entries(text).items():
        geometry = str(entry["geometry"])
        try:
            base = data_path(geometry).parents[geometry.count("/")]
        except FileNotFoundError:
            # Optional local data may be absent from a source checkout.
            if not (data_path("README.md").parent / geometry.split("/")[0]).exists():
                continue
            raise
        cases[name] = _info(name, entry, "bundled", base, _bundled_sha(geometry))
    private = _private_registry() if include_private else None
    if private is not None:
        for name, entry in _entries(private.read_text(encoding="utf-8")).items():
            if name in cases:
                raise ReadError(f"Private case {name} would replace a public case.")
            if "sha256" not in entry:
                raise ReadError(f"Private case {name} needs a sha256 entry.")
            cases[name] = _info(name, entry, "private", private.parent, str(entry["sha256"]))
    return cases


def discover(root: str | Path | None = None) -> dict[str, Path]:
    """Find a local collection of native case manifests, without loading geometry.

    Parameters
    ----------
    root : path-like, optional
        Search this tree, or use PARATURBO_GEOMETRY_ROOT. Local names never
        replace names in the bundled registry. Only case.toml files are used.

    Returns
    -------
    dict
        Case IDs to paths usable with read(), study() and explore(). Geometry,
        checksums and operating conditions are validated on read.

    Examples
    --------
    >>> # local = pt.cases.discover("geometry")
    >>> # pt.explore(local, output="comparison.html")
    """
    if root is None:
        root = os.environ.get("PARATURBO_GEOMETRY_ROOT")
    if not root or not (directory := Path(root).expanduser()).is_dir():
        raise ReadError("Give a geometry directory or set PARATURBO_GEOMETRY_ROOT.")
    directory = directory.resolve()
    found = {}
    for manifest in sorted(directory.rglob("case.toml")):
        if not manifest.is_file() or not manifest.resolve().is_relative_to(directory):
            raise ReadError(f"Expected a local manifest below {directory}: {manifest}")
        try:
            raw = tomllib.loads(manifest.read_text(encoding="utf-8-sig"))
            key = raw.get("case_id", manifest.parent.name)
            geometry = raw["geometry"]
        except (KeyError, OSError, ValueError) as exc:
            raise ReadError(f"Check the native geometry entry in {manifest}.") from exc
        if not isinstance(key, str) or not key.strip() or key in found:
            raise ReadError(f"Expected a unique, nonempty case_id in {manifest}.")
        if not isinstance(geometry, str) or not geometry:
            raise ReadError(f"Missing geometry path in {manifest}.")
        path = (manifest.parent / geometry).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            raise ReadError(f"Expected a geometry file below {directory} in {manifest}.")
        found[key] = manifest
    return found


def list_cases(*, include_private: bool = True) -> list[CaseInfo]:
    """Return all registered cases, public first, in registry order.

    Parameters
    ----------
    include_private : bool, optional
        Include locally registered private cases when a private registry exists.

    Returns
    -------
    list of CaseInfo

    Examples
    --------
    >>> import paraturbo as pt
    >>> [c.name for c in pt.cases.list_cases(include_private=False)][:5]
    ['rotor67', 'rotor37', 'stage35', 'nasa_hecc', 'nasa_74a', 'ge_e3']
    """
    return list(_registry(include_private).values())


def info(name: str) -> CaseInfo:
    """Return the registry entry of one case.

    Raises
    ------
    ReadError
        No case has this name; the message lists the available names.

    Examples
    --------
    >>> import paraturbo as pt
    >>> pt.cases.info("stage35").rows
    2
    """
    cases = _registry(include_private=True)
    if name not in cases:
        raise _UnknownCaseError(f"Unknown case {name!r}; available: {', '.join(cases)}.")
    return cases[name]


def load(name: str) -> AxialMachine:
    """Read a registered case after checking its geometry checksum.

    Parameters
    ----------
    name : str
        Case name, see :func:`list_cases`.

    Returns
    -------
    Machine

    Examples
    --------
    >>> import paraturbo as pt
    >>> machine = pt.cases.load("stage35")
    >>> [row.blade_count for row in machine.rows]
    [36, 46]
    """
    from paraturbo.geometry import load as read

    path = info(name).path()
    if path.name == "geometry.toml" or (
        path.parent.name == "source" and path.with_name("case.toml").is_file()
    ):
        return Catalog().read(name).axial()
    return read(path)
