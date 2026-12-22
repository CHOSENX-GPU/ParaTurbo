# SPDX-License-Identifier: MIT
"""Write fitted blade surfaces as self-contained SECTIONAL geomTurbo geometry."""

from __future__ import annotations

import os
from numbers import Integral, Real
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from paraturbo.errors import ExportError, GeometryError, SettingsError
from paraturbo.geometry.fit import CHORD_NODES
from paraturbo.geometry.model import AxialMachine, BladeRow
from paraturbo.geometry.readers.geomturbo import _LENGTH

_SIDES = ("suction", "pressure")
_UNIT_NAMES = {"m": "Meters", "mm": "Millimeters", "cm": "Centimeters", "in": "Inches"}
# Use the same initial span extension as prepare_row.
_DEFAULT_EXTENSION = 0.01


def _sampling_settings(sections: int | None, points: int | None, units: str) -> float:
    if not isinstance(units, str) or units not in _LENGTH:
        raise SettingsError("Choose length units m, mm, cm or in.")
    for name, value in (("sections", sections), ("points", points)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Integral) or value < 3
        ):
            raise SettingsError(f"Supply {name} as an integer of at least three.")
    return _LENGTH[units]


def _sample_row(
    machine: AxialMachine,
    row: BladeRow,
    sections: int | None,
    points: int | None,
    extension: float = _DEFAULT_EXTENSION,
) -> dict[str, NDArray]:
    surface = row.surface
    count = points or max(CHORD_NODES, len(surface.chord))
    chord = 0.5 * (1 - np.cos(np.linspace(0, np.pi, count)))

    def outer_span(wall_name: str, sign: int) -> float:
        wall = machine.walls[wall_name]
        edge = surface.span[0 if sign < 0 else -1]
        # Check both the exported points and the fitted chord knots against the untrimmed wall.
        u = np.union1d(chord, surface.chord)
        step = extension
        while True:
            span = edge + sign * step
            xyz = np.concatenate([surface.evaluate(side, span, u) for side in _SIDES])
            z = xyz[:, 2]
            try:
                outside = sign * (np.hypot(xyz[:, 0], xyz[:, 1]) - wall(z))
                if np.all(outside > 0):
                    return span
            except GeometryError as exc:
                raise ExportError(
                    f"{row.name} extension leaves the axial range of the {wall_name}. "
                    "Extend the machine wall or reduce the blade span extension."
                ) from exc
            # Match the maximum span search in prepare_row, while honouring a larger request.
            if step >= 0.30:
                raise ExportError(
                    f"{row.name} cannot extend through the {wall_name}. "
                    "Check that the fitted metal reaches the untrimmed endwalls."
                )
            step = min(2 * step, 0.30)

    lower = outer_span("hub", -1)
    upper = outer_span("shroud", 1)
    if sections is None:
        # Keep the native stations and resolve the spline between them. Include displacement
        # knots, which can have a different span resolution from the base fit.
        stations = surface.span
        layer = surface
        while layer._base is not None:
            stations = np.union1d(stations, layer._axes[0])
            layer = layer._base
        span = np.sort(np.r_[lower, stations, (stations[:-1] + stations[1:]) / 2, upper])
    else:
        span = np.linspace(lower, upper, sections)
    return {side: surface.evaluate(side, span[:, None], chord) for side in _SIDES}


def _coordinates(points: NDArray, scale: float) -> list[str]:
    return [" ".join(f"{value:.17g}" for value in point) for point in points / scale]


def _channel(machine: AxialMachine, scale: float) -> list[str]:
    lines = ["NI_BEGIN CHANNEL"]
    for name, wall in machine.walls.items():
        # Dense integration stations are not independent geometric knots.
        # Retain the measured wall if it was a single native polyline.
        points = wall.export_points
        lines += [
            " NI_BEGIN basic_curve",
            f"  NAME {name}",
            "  DISCRETISATION 10",
            "  DATA_REDUCTION 0",
            "  NI_BEGIN zrcurve",
            "   ZR polyline",
            f"   {len(points)}",
            *_coordinates(points, scale),
            "  NI_END zrcurve",
            " NI_END basic_curve",
        ]
    for name in ("hub", "shroud"):
        lines += [
            f" NI_BEGIN channel_curve {name}",
            f"  VERTEX CURVE_P {name} 0",
            f"  VERTEX CURVE_P {name} 1",
            f" NI_END channel_curve {name}",
        ]
    return lines + [
        " NI_BEGIN channel_curve nozzle", " NI_END channel_curve nozzle", "NI_END CHANNEL",
    ]


def _blade(
    row: BladeRow, samples: dict[str, NDArray], scale: float, extension: float,
    *, omit_unknown: bool = False, explicit_hint: bool = False,
) -> list[str]:
    if not row.name or row.name != row.name.strip() or "\n" in row.name or "\r" in row.name:
        raise ExportError("Supply a nonempty, single-line geomTurbo row name.")
    lines = [
        "NI_BEGIN nirow",
        f" NAME {row.name}",
        " TYPE normal",
        f" PERIODICITY {row.blade_count}",
        " GEOMETRY_PERIODICITY_NUMBER 1",
        (" # paraturbo_rotation_speed pending" if omit_unknown and row.rpm is None
         else f" ROTATION_SPEED {row.require_rpm():.17g}"),
        " NI_BEGIN NIBlade",
        "  NAME Main Blade",
    ]
    for tag, gap in (("NITipGap", row.tip_gap_m), ("NIHubGap", row.hub_gap_m)):
        if gap is not None:
            lines += [
                f"  NI_BEGIN {tag}",
                f"   WIDTH_AT_LEADING_EDGE {gap[0] / scale:.17g}",
                f"   WIDTH_AT_TRAILING_EDGE {gap[1] / scale:.17g}",
                f"  NI_END {tag}",
            ]
    lines += [
        "  NI_BEGIN nibladegeometry",
        "   TYPE GEOMTURBO",
        "   GEOMETRY_MODIFIED 0",
        "   intersection_npts 10",
        "   intersection_check_ratio 5",
        f"   blade_expansion_factor_hub {extension:.17g}",
        f"   blade_expansion_factor_shroud {extension:.17g}",
        "   blade_tangential_definition 0",
    ]
    if row.te_type is not None and (explicit_hint or row.te_type != "round"):
        lines.append(f"# paraturbo_te_type {row.te_type}")
    for side, side_sections in samples.items():
        lines += [side, "SECTIONAL", str(len(side_sections))]
        for number, section in enumerate(side_sections, 1):
            lines += [f"# section {number}", "XYZ", str(len(section))]
            lines.extend(_coordinates(section, scale))
    return lines + ["  NI_END nibladegeometry", " NI_END NIBlade", "NI_END nirow"]


def write_geomturbo(
    machine: AxialMachine,
    path: str | os.PathLike,
    *,
    sections: int | None = None,
    points: int | None = None,
    units: str = "m",
    extension: float = _DEFAULT_EXTENSION,
    missing_rpm: Literal["error", "omit"] = "error",
) -> Path:
    """Write version 5 geomTurbo geometry with Cartesian SECTIONAL blade records.

    Parameters
    ----------
    machine : Machine
        Current fitted metal and untrimmed hub and casing walls in metres.
        Unmodified single-polyline endwalls retain their source vertices.
        Other walls use all available integration stations.
    path : str or os.PathLike
        Output ``.geomTurbo`` file. Parent directories are created.
    sections : int, optional
        Number of span sections per row, including both extension sections.
        Defaults to native and displacement stations, midpoints and extension sections.
    points : int, optional
        Number of points per blade side and section, including both chord endpoints.
        Defaults to at least the native chord resolution.
    units : {"m", "mm", "cm", "in"}, optional
        Units of written coordinates and clearance widths.
    extension : float, optional
        Positive initial material-span extension at each end. The sampled extent
        increases as needed to cross the untrimmed walls before gap trimming.
    missing_rpm : {"error", "omit"}, optional
        Require known motion by default. For geometry-only exchange, omit
        unresolved ROTATION_SPEED fields and mark them with a comment. Other
        readers may interpret a missing field as a stationary blade row.

    Returns
    -------
    pathlib.Path
        The written geometry file.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import paraturbo as pt
    >>> with TemporaryDirectory() as folder:
    ...     path = write_geomturbo(pt.load_case("rotor37"), Path(folder) / "r37.geomTurbo")
    ...     pt.load(path).rows[0].blade_count
    36
    """
    scale = _sampling_settings(sections, points, units)
    if missing_rpm not in ("error", "omit"):
        raise SettingsError("Choose missing_rpm='error' or 'omit' for geometry-only export.")
    if (
        isinstance(extension, bool)
        or not isinstance(extension, Real)
        or not np.isfinite(extension)
        or extension <= 0
    ):
        raise SettingsError("Supply a positive finite material-span extension.")
    if not machine.rows:
        raise ExportError("Supply a machine with at least one blade row.")
    for row in machine.rows:
        families = row.blade_families
        if len(families) > 1:
            detail = ", ".join(
                f"{family.name} ({family.blade_count} blades)" for family in families
            )
            raise ExportError(
                f"{row.name}: geomTurbo supports one blade family per row and cannot losslessly "
                f"represent {detail}. Use the YAML exporter to preserve all families."
            )
    path = Path(path)
    lines = [
        "GEOMETRY TURBO",
        "VERSION 5.9",
        f"UNITS {_UNIT_NAMES[units]}",
        f"UNITS-FACTOR {scale:g}",
        "NI_BEGIN NITurbomachineryAxis",
        "NI_END NITurbomachineryAxis",
        *_channel(machine, scale),
    ]
    for row in machine.rows:
        samples = _sample_row(machine, row, sections, points, extension)
        lines.extend(_blade(row, samples, scale, extension, omit_unknown=missing_rpm == "omit"))
    lines += ["NI_END GEOMTURBO", "", "NI_BEGIN GEOMETRY", "NI_END GEOMETRY"]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    except OSError as exc:
        raise ExportError(f"Cannot write {path}. Check the geomTurbo destination.") from exc
    return path
