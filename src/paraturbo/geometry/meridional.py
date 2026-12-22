# SPDX-License-Identifier: MIT
"""Build surfaces of revolution and meridional coordinates for blade rows."""

from __future__ import annotations

import numpy as np

from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry.model import AxialMachine, BladeRow
from paraturbo.geometry.stream import StreamSurface, meridional_distance

__all__ = ["MeridionalSurface", "meridian", "meridional_distance"]

MeridionalSurface = StreamSurface


def _row(case, metal, index=0):
    if type(index) is not int or not 0 <= index < len(case.rows):
        raise SettingsError(f"Case {case.name} has {len(case.rows)} rows; got row={index!r}.")
    row = case.rows[index]
    if metal is not None and row.blade_count != metal.blade_count:
        raise SettingsError(
            f"{row.name} has {row.blade_count} blades; reconstructed metal has {metal.blade_count}."
        )
    return row


def _domain(case):
    from paraturbo.geometry.readers.geomturbo import _LENGTH

    data = case.metadata
    domain = data.get("domain") or {}
    try:
        if data.get("turbogeom") == 1 and any(
            key in domain for key in ("z_in", "z_out", "inlet", "outlet")
        ):
            scale = _LENGTH[data["units"]]
            start = float(domain.get("z_in", domain.get("inlet"))) * scale
            end = float(domain.get("z_out", domain.get("outlet"))) * scale
        elif "domain_axial_mm" in data:
            start, end = np.asarray(data["domain_axial_mm"], dtype=float) / 1000
        else:
            start = max(w.points[0, 0] for w in case.walls.values())
            end = min(w.points[-1, 0] for w in case.walls.values())
        if not np.isfinite([start, end]).all() or start >= end:
            raise GeometryError("Supply increasing finite axial domain limits in metres.")
    except (KeyError, ValueError, TypeError) as exc:
        raise GeometryError(
            f"{case.name}: supply two finite axial domain limits in increasing order."
        ) from exc
    return start, end


def meridian(case: AxialMachine, *, span: float = 0.5, row: int = 0) -> StreamSurface:
    """Return the surface of revolution of a row at constant blade span.

    Parameters
    ----------
    case : Machine
        Machine read with :func:`paraturbo.load`.
    span : float, optional
        Blade span in [0, 1]: 0 on the trimmed root, 1 on the running tip.
    row : int, optional
        Zero-based row index.

    Returns
    -------
    MeridionalSurface
        Meridian (z, r) in metres over the axial domain, with m and m′ coordinates.

    Raises
    ------
    SettingsError
        Invalid row or span.
    GeometryError
        The meridian crosses the rotation axis inside the passage.

    Examples
    --------
    >>> import paraturbo as pt
    >>> machine = pt.load(pt.data_path("rotor67/rotor67.geomTurbo"))
    >>> surface = pt.geometry.meridian(machine, span=0.5)
    >>> bool(surface.points[:, 1].min() > 0)
    True
    """
    if (
        type(row) is not int
        or not 0 <= row < len(case.rows)
        or not np.isscalar(span)
        or not np.isfinite(span)
        or not 0 <= span <= 1
    ):
        raise SettingsError("Supply a single axial blade row and a span fraction between 0 and 1.")
    return _row_meridian(case.rows[row], span, _domain(case))


def _row_meridian(row: BladeRow, span: float, domain: tuple[float, float]) -> StreamSurface:
    start, end = domain
    knots = np.unique(np.concatenate(([start, end], *[w.points[:, 0] for w in row.walls.values()])))
    knots = knots[(knots >= start) & (knots <= end)]
    radius = row.radius(knots, span)
    positive = radius > 0
    if not positive.any() or not positive[np.argmax(positive) :].all():
        raise GeometryError("The selected meridian crosses the rotation axis within the passage.")
    return StreamSurface(np.column_stack((knots[positive], radius[positive])))
