# SPDX-License-Identifier: MIT
"""Read ANSYS TurboGrid ``.curve`` hub, shroud and blade-profile files."""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from paraturbo.errors import GeometryError, ReadError, SettingsError
from paraturbo.geometry.fit import split_closed_section
from paraturbo.geometry.model import Machine, Wall, prepare_row, sample_wall

# Initial span extension used to reach the walls, as for geomTurbo rows without a setting.
_DEFAULT_EXTENSION = 0.01
# Relative closing-point tolerance, measured against the largest Cartesian extent.
_CLOSURE_TOLERANCE = 1e-10
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
_PROFILE = re.compile(rf"#\s*Profile\s+(\d+)(?:\s+at\s+{_NUMBER}\s*%)?", re.IGNORECASE)


def _lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ReadError(f"Cannot read TurboGrid curve {path.name}: {exc}") from exc


def _point(path: Path, line: str, number: int) -> tuple[float, float, float]:
    values = line.partition("#")[0].replace("D", "E").replace("d", "e").split()
    try:
        x, y, z = map(float, values)
    except ValueError as exc:
        raise ReadError(f"{path.name}:{number}: expected three XYZ coordinates.") from exc
    if not np.isfinite((x, y, z)).all():
        raise GeometryError(f"{path.name}:{number}: replace nonfinite XYZ coordinates.")
    return x, y, z


def _scaled(points: list[tuple[float, float, float]], unit_scale: float, path: Path) -> np.ndarray:
    with np.errstate(over="ignore"):
        xyz = np.asarray(points, dtype=float) * unit_scale
    if not np.isfinite(xyz).all():
        raise GeometryError(f"{path.name}: XYZ coordinates must be finite after scaling to metres.")
    return xyz


def _wall(path: Path, unit_scale: float) -> Wall:
    points = [
        _point(path, line, number)
        for number, line in enumerate(_lines(path), start=1)
        if line.partition("#")[0].strip()
    ]
    if not points:
        raise ReadError(f"{path.name}: supply an open XYZ wall polyline.")
    xyz = _scaled(points, unit_scale, path)
    zr = np.column_stack((xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    if zr[0, 0] > zr[-1, 0]:
        zr = zr[::-1]
    # Detect axial folds before resampling can hide them.
    keep = np.r_[True, np.any(zr[1:] != zr[:-1], axis=1)]
    wall = Wall(zr[keep])
    return Wall(sample_wall(wall.points, linear=True))


def _profiles(path: Path, unit_scale: float) -> list[np.ndarray]:
    profiles: dict[int, list[tuple[float, float, float]]] = {}
    current = None
    for number, line in enumerate(_lines(path), start=1):
        line = line.strip()
        if re.match(r"#\s*Profile\b", line, re.IGNORECASE):
            header = _PROFILE.fullmatch(line)
            if header is None:
                raise ReadError(
                    f"{path.name}:{number}: expected '# Profile n' or '# Profile n at span%'."
                )
            index = int(header[1])
            if index in profiles:
                raise ReadError(f"{path.name}:{number}: duplicate Profile {index}; renumber it.")
            current = profiles[index] = []
        elif line and not line.startswith("#"):
            if current is None:
                raise ReadError(f"{path.name}:{number}: add a '# Profile n' header before XYZ.")
            current.append(_point(path, line, number))
    if not profiles:
        raise ReadError(f"{path.name}: supply blade sections with '# Profile n' headers.")

    closed = []
    for index, points in profiles.items():
        if not points:
            raise ReadError(f"{path.name}: Profile {index} is missing XYZ coordinates.")
        xyz = _scaled(points, unit_scale, path)
        if len(xyz) < 5:
            raise GeometryError(f"{path.name}: Profile {index} needs at least five XYZ points.")
        extent = np.ptp(xyz, axis=0).max()
        if extent <= 0 or np.linalg.norm(xyz[-1] - xyz[0]) > extent * _CLOSURE_TOLERANCE:
            raise GeometryError(f"{path.name}: close Profile {index} by repeating its first point.")
        closed.append(xyz)
    return closed


def read_turbogrid(
    hub: str | os.PathLike,
    shroud: str | os.PathLike,
    blade: str | os.PathLike,
    *,
    blade_count: int,
    unit_scale: float = 1.0,
    name: str | None = None,
    rpm: float = 0.0,
    tip_gap_m: tuple[float, float] | None = None,
    hub_gap_m: tuple[float, float] | None = None,
) -> Machine:
    """Read a single-row machine from TurboGrid curve files.

    The hub and shroud files hold open XYZ polylines about the +z axis. The blade file
    holds closed ``# Profile n`` sections, optionally annotated with ``at span%``. Each profile
    is split at its smallest and largest axial coordinate into two sides. The side at
    the larger mean azimuth is labelled ``suction``. The fields use the lower and upper
    azimuth independently of these labels.

    Parameters
    ----------
    hub, shroud, blade : str or os.PathLike
        TurboGrid ``.curve`` files.
    blade_count : int
        Number of blades (not stored in the curve files).
    unit_scale : float, optional
        Factor converting file lengths to metres, for example 0.01 for centimetres.
    name : str, optional
        Machine name; default the blade file stem.
    rpm : float, optional
        Rotational speed in revolutions per minute.
    tip_gap_m, hub_gap_m : tuple of float, optional
        Leading- and trailing-edge clearance in metres.

    Returns
    -------
    Machine

    Raises
    ------
    ReadError
        A file cannot be parsed.
    GeometryError
        The walls are not axially monotone, a section is invalid, or the blade does
        not reach both walls.
    SettingsError
        The blade count is not a positive integer or the unit scale is invalid.

    Examples
    --------
    >>> read_turbogrid("hub.curve", "shroud.curve", "blade.curve", blade_count=0)
    Traceback (most recent call last):
    ...
    paraturbo.errors.SettingsError: blade_count must be a positive integer; got 0.
    """
    if isinstance(blade_count, bool) or not isinstance(blade_count, int) or blade_count < 1:
        raise SettingsError(f"blade_count must be a positive integer; got {blade_count!r}.")
    if not np.isfinite(unit_scale) or unit_scale <= 0:
        raise SettingsError(f"unit_scale must be finite and positive; got {unit_scale!r}.")
    blade = Path(blade)
    walls = {"hub": _wall(Path(hub), unit_scale), "shroud": _wall(Path(shroud), unit_scale)}
    sides = [split_closed_section(points) for points in _profiles(blade, unit_scale)]
    sides.sort(key=lambda s: float(np.hypot(s[0][:, 0], s[0][:, 1]).mean()))
    row = dict(
        name=name or blade.stem,
        count=blade_count,
        rpm=float(rpm),
        tip_gap=tip_gap_m,
        hub_gap=hub_gap_m,
        extensions=(_DEFAULT_EXTENSION, _DEFAULT_EXTENSION),
        suction=[s for s, _ in sides],
        pressure=[p for _, p in sides],
    )
    source = ({"pressure": tuple(row["pressure"]), "suction": tuple(row["suction"])},)
    return Machine(name or blade.stem, walls, (prepare_row(row, walls),), {}, source)
