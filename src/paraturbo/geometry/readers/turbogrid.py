# SPDX-License-Identifier: MIT
"""Read ANSYS TurboGrid ``.curve`` hub, shroud and blade-profile files."""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Literal

import numpy as np

from paraturbo.errors import GeometryError, ReadError, SettingsError
from paraturbo.geometry.fit import split_closed_section
from paraturbo.geometry.model import AxialMachine, Wall, prepare_row, sample_wall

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


def _wall(path: Path, unit_scale: float, *, invert_axial: bool = False) -> Wall:
    points = [
        _point(path, line, number)
        for number, line in enumerate(_lines(path), start=1)
        if line.partition("#")[0].strip()
    ]
    if not points:
        raise ReadError(f"{path.name}: supply an open XYZ wall polyline.")
    xyz = _scaled(points, unit_scale, path)
    if invert_axial:
        xyz[:, 2] = -xyz[:, 2]
    zr = np.column_stack((xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    if zr[0, 0] > zr[-1, 0]:
        zr = zr[::-1]
    # Detect axial folds before resampling can hide them.
    keep = np.r_[True, np.any(zr[1:] != zr[:-1], axis=1)]
    wall = Wall(zr[keep])
    return Wall(sample_wall(wall.points, linear=True))


def _profiles(
    path: Path,
    unit_scale: float,
    *,
    closure: Literal["strict", "linear"] = "strict",
    max_closure_gap_m: float | None = None,
    invert_axial: bool = False,
) -> tuple[list[np.ndarray], tuple[dict[str, int | float | bool], ...], tuple[str, ...]]:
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

    closed, records, closure_warnings = [], [], []
    for index, points in profiles.items():
        if not points:
            raise ReadError(f"{path.name}: Profile {index} is missing XYZ coordinates.")
        xyz = _scaled(points, unit_scale, path)
        if invert_axial:
            xyz[:, 2] = -xyz[:, 2]
        gap = float(np.linalg.norm(xyz[-1] - xyz[0]))
        extent = float(np.ptp(xyz, axis=0).max())
        if extent <= 0:
            raise GeometryError(f"{path.name}: Profile {index} needs nonzero XYZ extent.")
        is_open = gap > extent * _CLOSURE_TOLERANCE
        minimum = 4 if closure == "linear" and is_open else 5
        if len(xyz) < minimum:
            raise GeometryError(
                f"{path.name}: Profile {index} needs at least {minimum} XYZ points."
            )
        if is_open:
            if closure == "strict":
                raise GeometryError(
                    f"{path.name}: close Profile {index} by repeating its first point "
                    f"(gap {gap:.6g} m)."
                )
            if gap > max_closure_gap_m:
                raise GeometryError(
                    f"{path.name}: Profile {index} closure gap {gap:.6g} m exceeds "
                    f"max_closure_gap_m={max_closure_gap_m:.6g} m."
                )
            xyz = np.vstack((xyz, xyz[:1]))
            message = f"{path.name}: linearly closed Profile {index} (gap {gap:.6g} m)."
            warnings.warn(message, UserWarning, stacklevel=3)
            closure_warnings.append(message)
        closed.append(xyz)
        records.append({"profile": index, "gap_m": gap, "closed": is_open})
    return closed, tuple(records), tuple(closure_warnings)


def _ordered_sides(profiles: list[np.ndarray]) -> dict[str, list[np.ndarray]]:
    sides = [split_closed_section(points) for points in profiles]
    sides.sort(key=lambda s: float(np.hypot(s[0][:, 0], s[0][:, 1]).mean()))
    return dict(suction=[s for s, _ in sides], pressure=[p for _, p in sides])


def _splitter_settings(
    splitters: Sequence[Mapping[str, object]] | None,
    hub_gap_m: tuple[float, float] | None,
    tip_gap_m: tuple[float, float] | None,
) -> list[tuple[Path, dict]]:
    if splitters is None:
        return []
    if not isinstance(splitters, Sequence) or isinstance(splitters, (str, bytes)):
        raise SettingsError("Supply a sequence of TurboGrid splitter mappings.")
    settings = []
    names = {"main"}
    for index, spec in enumerate(splitters, 1):
        label = f"Splitter {index}"
        if not isinstance(spec, Mapping):
            raise SettingsError(f"{label}: supply a mapping with blade and blade_count.")
        keys = {"blade", "blade_count", "name", "phase_rad", "hub_gap_m", "tip_gap_m"}
        unknown = spec.keys() - keys
        if unknown:
            raise SettingsError(f"{label}: unsupported settings {sorted(map(str, unknown))}.")
        raw_path = spec.get("blade")
        try:
            path = Path(raw_path)
        except (TypeError, ValueError) as exc:
            raise SettingsError(f"{label}: supply a TurboGrid blade curve path.") from exc
        if not path.name or (isinstance(raw_path, str) and not raw_path.strip()):
            raise SettingsError(f"{label}: supply a TurboGrid blade curve path.")
        count = spec.get("blade_count")
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise SettingsError(f"{label}: supply a positive integer blade_count.")
        name, phase = spec.get("name", f"splitter{index}"), spec.get("phase_rad", 0.0)
        if not isinstance(name, str) or not name.strip() or name in names:
            raise SettingsError(f"{label}: supply a non-empty name distinct from other families.")
        if not isinstance(phase, Real) or not np.isfinite(phase):
            raise SettingsError(f"{label}: supply a finite phase_rad in radians.")
        names.add(name)
        record = dict(name=name, count=count, phase_rad=phase)
        for gap_key, default in (("hub_gap", hub_gap_m), ("tip_gap", tip_gap_m)):
            key = f"{gap_key}_m"
            gap = spec.get(key, default)
            if key in spec and gap is not None:
                try:
                    values = np.asarray(gap)
                    valid = (
                        values.shape == (2,)
                        and values.dtype.kind in "fiu"
                        and np.all(np.isfinite(values) & (values >= 0))
                        and not any(isinstance(value, (bool, np.bool_)) for value in gap)
                    )
                except (TypeError, ValueError):
                    valid = False
                if not valid:
                    raise SettingsError(f"{label}: supply two finite nonnegative {key} values.")
                gap = tuple(values)
            record[gap_key] = gap
        settings.append((path, record))
    return settings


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
    closure: Literal["strict", "linear"] = "strict",
    max_closure_gap_m: float | None = None,
    invert_axial: bool = False,
    splitters: Sequence[Mapping[str, object]] | None = None,
) -> AxialMachine:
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
    closure : {"strict", "linear"}, optional
        Require a closed profile, or close bounded gaps by appending the first vertex.
    max_closure_gap_m : float, optional
        Maximum endpoint distance in metres. Required for linear closure.
    invert_axial : bool, optional
        Negate the input axial coordinate on all walls and blade families before fitting.
    splitters : sequence of mappings, optional
        Additional families with a ``blade`` curve path and ``blade_count``. Optional
        keys are ``name``, ``phase_rad`` (radians), ``tip_gap_m`` and ``hub_gap_m``
        (metres). Omitted clearances inherit the main row's values.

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
        The count, length scale, closure policy, axial inversion or splitter settings
        are invalid.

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
    if closure not in ("strict", "linear"):
        raise SettingsError("Choose closure='strict' or closure='linear'.")
    if closure == "strict" and max_closure_gap_m is not None:
        raise SettingsError("Set closure='linear' when supplying max_closure_gap_m.")
    if closure == "linear" and (
        isinstance(max_closure_gap_m, bool)
        or not isinstance(max_closure_gap_m, Real)
        or not np.isfinite(max_closure_gap_m)
        or max_closure_gap_m <= 0
    ):
        raise SettingsError("Supply a finite positive max_closure_gap_m for linear closure.")
    if not isinstance(invert_axial, bool):
        raise SettingsError("Set invert_axial to True or False.")
    splitter_settings = _splitter_settings(splitters, hub_gap_m, tip_gap_m)
    blade = Path(blade)
    walls = {
        key: _wall(Path(path), unit_scale, invert_axial=invert_axial)
        for key, path in (("hub", hub), ("shroud", shroud))
    }
    options = dict(closure=closure, max_closure_gap_m=max_closure_gap_m, invert_axial=invert_axial)
    profiles, records, closure_warnings = _profiles(blade, unit_scale, **options)
    metadata = dict(**options, section_closures=records, warnings=closure_warnings)
    row = dict(
        name=name or blade.stem,
        count=blade_count,
        rpm=float(rpm),
        tip_gap=tip_gap_m,
        hub_gap=hub_gap_m,
        extensions=(_DEFAULT_EXTENSION, _DEFAULT_EXTENSION),
        **_ordered_sides(profiles),
    )
    if splitters is not None:
        row["splitters"] = []
        splitter_closures = {}
        for path, spec in splitter_settings:
            profiles, records, closure_warnings = _profiles(path, unit_scale, **options)
            row["splitters"].append(dict(**spec, **_ordered_sides(profiles)))
            splitter_closures[spec["name"]] = records
            metadata["warnings"] += closure_warnings
        metadata["splitter_closures"] = splitter_closures
    source = ({"pressure": tuple(row["pressure"]), "suction": tuple(row["suction"])},)
    return AxialMachine(
        name or blade.stem, walls, (prepare_row(row, walls),), {"turbogrid": metadata}, source
    )
