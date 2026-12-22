# SPDX-License-Identifier: MIT
"""Explicit catalogs keep installed examples separate from working datasets."""

from __future__ import annotations

import hashlib
import os
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

from paraturbo.errors import ReadError


def _within(root, name):
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root):
        raise ReadError(f"Expected a relative path inside {root}: {name}")
    return path


def _checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ReadError(f"{path.name}: catalog checksum mismatch.")
    return raw


class Catalog:
    """Open bundled examples or a pinned local catalog without global overrides.

    Examples
    --------
    >>> import paraturbo as pt
    >>> public = pt.cases.Catalog()
    >>> public.read("stage35").row(0).periodicity
    36
    """

    def __init__(self, root=None):
        """Read a standalone or shared project catalog, relative to the given root."""
        from . import _registry

        self.root = None if root is None else Path(root).resolve()
        if self.root is None:
            self._entries = _registry(False)
            return
        manifest = _within(self.root, "catalog.toml")
        if not manifest.exists():
            manifest = _within(self.root, "shared/catalog.toml")
        cfg = tomllib.loads(manifest.read_text("utf-8-sig"))
        if cfg.get("schema") != "paraturbo.catalog/1" or not isinstance(cfg.get("cases"), dict):
            raise ReadError("Expected paraturbo.catalog/1 and a cases table.")
        self._entries = cfg["cases"]

    @staticmethod
    def configured_root():
        """Return the local research root if the user configured one."""
        root = os.environ.get("PARATURBO_CATALOG")
        config = Path(sys.prefix) / "paraturbo-catalog.txt"
        if not root and config.is_file():
            root = config.read_text(encoding="utf-8-sig").strip()
        return Path(root).expanduser() if root else None

    @classmethod
    def research(cls):
        """Open the configured research library without changing the bundled catalog."""
        root = cls.configured_root()
        if root is None:
            raise ReadError("Set PARATURBO_CATALOG to the research library root.")
        return cls(root)

    def __iter__(self):
        """Iterate over the names in this catalog only."""
        return iter(self._entries)

    def _local(self, name):
        entry = self._entries[name]
        folder = _within(self.root, entry["path"])
        raw = _checked(_within(folder, "case.toml"), entry["case_sha256"])
        cfg = tomllib.loads(raw.decode("utf-8-sig"))
        if cfg.get("case_id") != name or cfg.get("point_id") != entry["point_id"]:
            raise ReadError(f"{name}: operating point or case identity mismatch.")
        return folder, cfg

    def condition(self, name):
        """Return the operating manifest. Cases without a recorded operating point return None."""
        if self.root is None:
            path = self._entries[name].path().with_name("case.toml")
            if not path.is_file():
                return None
            from . import _bundled_sha

            expected = _bundled_sha(f"{name}/source/case.toml")
            data = tomllib.loads(_checked(path, expected).decode("utf-8-sig"))
            if data["case_id"] != name:
                raise ReadError(f"{name}: inconsistent operating metadata.")
            from paraturbo.geometry.sectional import _resolve_shafts

            return _resolve_shafts(data)
        return self._local(name)[1]

    def template(self, name):
        """Resolve the original or operating geometry after checking its fingerprint."""
        if self.root is None:
            return self._entries[name].path()
        folder, cfg = self._local(name)
        path = _within(folder, cfg["geometry"])
        _checked(path, cfg["geometry_sha256"])
        return path

    def read(self, name):
        """Return a Machine. Cross-check local CSV against the pinned operating template."""
        from paraturbo.geometry.sectional import _bundled, _fingerprint, read_machine

        if self.root is None:
            return _bundled(self.template(name), name)
        folder, cfg = self._local(name)
        _within(folder, cfg["geometry"])
        _checked(_within(folder, "SHA256SUMS"), self._entries[name]["csv_sha256"])
        csv = read_machine(folder / "geometry.toml")
        source = read_machine(folder / "case.toml")
        if _fingerprint(csv) != _fingerprint(source):
            raise ReadError(f"{name}: CSV and operating geometry differ.")
        return replace(csv, _template=source._template)
