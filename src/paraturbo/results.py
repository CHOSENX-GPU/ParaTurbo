# SPDX-License-Identifier: MIT
"""Shared interfaces and serialization for ParaTurbo results and configurations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, Self

import numpy as np
import yaml

from paraturbo.errors import ExportError, ReadError, SettingsError

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class Result(Protocol):
    """Structural interface for results with a summary, plot and data record.

    Examples
    --------
    >>> def describe(result: Result) -> str:
    ...     return result.summary()
    """

    def summary(self) -> str:
        """Return a compact human-readable summary."""

    def plot(self, ax: Axes | None = None, **kw: Any) -> Figure:
        """Plot on the supplied axes or create a new figure."""

    def to_dict(self) -> dict:
        """Return data suitable for YAML serialization."""

    def to_yaml(self, path: str | Path | None = None) -> str | Path:
        """Return YAML text or write it to `path`."""


class RebuildableResult(Result, Protocol):
    """A result whose configuration and data can be restored from YAML.

    Examples
    --------
    >>> def restore(result_type: type[RebuildableResult], path: Path) -> RebuildableResult:
    ...     return result_type.from_yaml(path)
    """

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Restore the result from its saved YAML record."""


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {_plain(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return _plain(value.tolist())
    if isinstance(value, Path):
        return value.as_posix()
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value) if f.init}
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise SettingsError(f"Supply YAML-compatible data in place of {type(value).__name__}.")


def result_record(
    *, summary: Mapping, config: Mapping | None = None, arrays: Mapping | None = None
) -> dict:
    """Keep compact statistics, rebuild settings, and array payloads in distinct sections.

    Examples
    --------
    >>> result_record(summary={"rows": 2}, config={"case": "stage35"})["summary"]
    {'rows': 2}
    """
    record = {"summary": summary}
    if config is not None:
        record["config"] = config
    if arrays is not None:
        record["arrays"] = arrays
    return _plain(record)


def _write_yaml(data: Mapping, path: str | Path | None) -> str | Path:
    try:
        options = dict(
            Dumper=getattr(yaml, "CSafeDumper", yaml.SafeDumper),
            sort_keys=False,
            allow_unicode=True,
        )
        if path is None:
            return yaml.dump(_plain(data), **options)
        destination = Path(path)
        with destination.open("w", encoding="utf-8") as stream:
            yaml.dump(_plain(data), stream, **options)
        return destination
    except (OSError, yaml.YAMLError) as exc:
        raise ExportError(f"Cannot write YAML to {path}; check the destination and data.") from exc


def _read_yaml(path: str | Path) -> Mapping:
    try:
        with Path(path).open(encoding="utf-8-sig") as stream:
            data = yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ReadError(f"Cannot read {path}; supply a readable UTF-8 YAML file.") from exc
    if not isinstance(data, Mapping):
        raise ReadError(f"Supply a YAML mapping in {path}.")
    return data


class YamlMixin:
    """Add YAML I/O to a type with `to_dict` and optionally `from_dict`.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> from paraturbo.design.builder import modify
    >>> isinstance(modify(load("rotor37")).to_yaml(), str)
    True
    """

    def to_yaml(self, path: str | Path | None = None) -> str | Path:
        """Return UTF-8 YAML text, or write it and return the destination path."""
        return _write_yaml(self.to_dict(), path)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Restore an object using its `from_dict` constructor."""
        factory = getattr(cls, "from_dict", None)
        if factory is None:
            raise SettingsError(f"{cls.__name__} has no constructor for YAML records.")
        return factory(_read_yaml(path))


class ResultMixin(YamlMixin):
    r"""Add YAML I/O and a one-line repr to a result with summary and `to_dict`.

    Use `repr=False` when defining a dataclass that inherits this mixin.

    Examples
    --------
    >>> class Report(ResultMixin):
    ...     def summary(self):
    ...         return "2 rows\n100 nodes"
    >>> repr(Report())
    'Report(2 rows)'
    """

    def __repr__(self) -> str:
        """Show only the first line of the summary."""
        headline = next(iter(self.summary().splitlines()), "")
        return f"{type(self).__name__}({headline[:100]})"
