# SPDX-License-Identifier: MIT
"""Typed design trees. Paths contain structural keys, not executable strings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from paraturbo.errors import SettingsError

from .spline import _array, _frozen

Unit = Literal["1", "m", "rad", "m/s", "rad/s", "m²", "1/m"]
Key = tuple[str | int, ...]


@dataclass(frozen=True, slots=True, eq=False)
class Parameter:
    """An independently bounded scalar or array leaf of a design tree.

    Parameters
    ----------
    value : array_like
        Baseline physical value in the indicated units.
    lower, upper : array_like
        Strictly ordered bounds broadcastable to the value.
    unit : str
        SI or dimensionless unit, recorded without implicit conversion.
    scale : array_like, optional
        Positive prior variation in physical units. Defaults to the bound width.
    active : bool
        False keeps this leaf in the tree but out of the normalized vector.

    Examples
    --------
    >>> p = Parameter(0., -0.02, .02, "rad")
    >>> float(p.scale)
    0.04
    """

    value: NDArray
    lower: NDArray
    upper: NDArray
    unit: Unit = "1"
    scale: NDArray | None = None
    active: bool = True

    def __post_init__(self):
        """Check dimensions, finite range and positive prior scales once."""
        if (
            self.unit not in ("1", "m", "rad", "m/s", "rad/s", "m²", "1/m")
            or type(self.active) is not bool
        ):
            raise SettingsError("Use an SI unit and a Boolean active flag.")
        value = _array(self.value, "variable")
        try:
            a, b = (
                np.broadcast_to(_array(t, "bounds"), value.shape) for t in (self.lower, self.upper)
            )
            scale = (
                b - a
                if self.scale is None
                else np.broadcast_to(_array(self.scale, "prior scale"), value.shape)
            )
        except ValueError as exc:
            raise SettingsError("Broadcast bounds and scale to the shape of the leaf.") from exc
        if (
            not np.all((a < b) & (a <= value) & (value <= b) & (scale > 0))
            or not np.isfinite(scale).all()
            or not np.isfinite(b - a).all()
        ):
            raise SettingsError("Use a positive scale, finite interval and feasible baseline.")
        for k, v in zip(("value", "lower", "upper", "scale"), (value, a, b, scale), strict=True):
            object.__setattr__(self, k, _frozen(v))


@dataclass(frozen=True, slots=True)
class Lens:
    """Binding between a typed parameter and a flat optimizer slice.

    Parameters
    ----------
    path, parameter, columns
        Structural keys, original leaf and the corresponding control slice.

    Examples
    --------
    >>> # direction[lens.columns] = 1
    """

    path: Key
    parameter: Parameter
    columns: slice

    def get(self, tree):
        """Look up a leaf using only the keys recorded at binding time."""
        value = tree
        for key in self.path:
            if is_dataclass(value):
                value = getattr(value, key)
            else:
                value = value[key]
        return value


def _map(node, visit, path=(), visited=frozenset()):
    if isinstance(node, Parameter):
        return visit(path, node)
    if id(node) in visited:
        raise SettingsError("Use an acyclic parameter tree.")
    seen = visited | {id(node)}

    def child(key, value):
        return _map(value, visit, (*path, key), seen)

    if isinstance(node, Mapping):
        if not all(type(k) in (str, int) for k in node):
            raise SettingsError("Use integer or string structural keys.")
        return MappingProxyType({k: child(k, v) for k, v in node.items()})
    if isinstance(node, (tuple, list)):
        values = tuple(child(i, v) for i, v in enumerate(node))
        return type(node)(*values) if hasattr(node, "_fields") else values
    if is_dataclass(node) and not isinstance(node, type):
        return replace(
            node, **{f.name: child(f.name, getattr(node, f.name)) for f in fields(node) if f.init}
        )
    if isinstance(node, np.ndarray):
        if node.dtype.hasobject:
            raise SettingsError("Use numeric arrays or explicit structured parameters.")
        return _frozen(node)
    if node is None or isinstance(node, (str, bool, int, float, np.number)):
        return node
    raise SettingsError(f"Unsupported parameter tree node: {type(node).__name__}.")


class Space:
    """Collect active leaves from a mapping, sequence or dataclass in structural order.

    Parameters
    ----------
    tree
        Components containing Parameter leaves. Repeated references to the
        same Parameter share a single optimizer slice. Arrays and containers
        are snapshotted at construction.

    Examples
    --------
    >>> p = Parameter([0., .01], -.02, .02, "m")
    >>> space = Space({"sweep": p, "copy": p})
    >>> space.size, space.x0.tolist()
    (2, [0.5, 0.75])
    >>> space.lens("copy").columns == space.lens("sweep").columns
    True
    """

    def __init__(self, tree):
        """Build the immutable layout, reusing intentionally shared parameters."""
        handles, unique = {}, {}
        size = 0

        def bind(path, p):
            nonlocal size
            if p.active:
                if p not in unique:
                    stop = size + p.value.size
                    unique[p] = slice(size, stop)
                    size = stop
                handles[path] = Lens(path, p, unique[p])
            return p

        self.tree = _map(tree, bind)
        if not unique:
            raise SettingsError("Declare at least one active design parameter.")
        self.lenses = MappingProxyType(handles)
        self.size = size
        self._columns = MappingProxyType(unique)

        def collect(key):
            return _frozen(np.concatenate([getattr(p, key).ravel() for p in unique]))

        self.lower, self.upper, self.scale = map(collect, ("lower", "upper", "scale"))
        self.width = _frozen(self.upper - self.lower)
        self._values = collect("value")
        self.x0 = _frozen((self._values - self.lower) / self.width)

    def lens(self, *path) -> Lens:
        """Resolve a structural path without parsing names or array expressions."""
        try:
            return self.lenses[path]
        except KeyError as exc:
            raise SettingsError(f"No active variable at the key path {path}.") from exc

    def decode(self, x):
        """Denormalize one vector or a batch shaped (..., size)."""
        a = _array(x, "normalized controls")
        if a.shape[-1:] != (self.size,) or np.any((a < 0) | (a > 1)):
            raise SettingsError(f"Supply normalized controls with final dimension {self.size}.")
        y = self.lower + self.width * a
        y = np.where(a == 1, self.upper, np.where(a == 0, self.lower, y))
        return np.where(a == self.x0, self._values, y)

    def values(self, x):
        """Replace parameter leaves with their numerical values, retaining batch axes."""
        physical = self.decode(x)
        shape = physical.shape[:-1]
        cache = {
            p: physical[..., sl].reshape((*shape, *p.value.shape))
            for p, sl in self._columns.items()
        }
        return _map(self.tree, lambda path, p: cache.get(p, p.value))

    def pullback(self, loads: Mapping[Key, NDArray]):
        """Accumulate physical leaf loads on normalized controls, including all aliases."""
        g = np.zeros(self.size)
        for path, x in loads.items():
            lens = self.lens(*path)
            g[lens.columns] += _array(x, "parameter load", lens.parameter.value.shape).ravel()
        return g * self.width
