# SPDX-License-Identifier: MIT
"""Read sectional geomTurbo metal and TurboGeom manifests in SI units."""

from __future__ import annotations

import csv
import hashlib
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from paraturbo.errors import GeometryError, ParaTurboError, ReadError, SettingsError
from paraturbo.geometry.fit import TrailingEdge
from paraturbo.geometry.model import AxialMachine, Wall, prepare_row, sample_wall
from paraturbo.geometry.source import GeometrySource, SourceBody, SourceRow, WallSegment

_LENGTH = {"m": 1.0, "mm": 0.001, "cm": 0.01, "in": 0.0254}
_YAML_SUFFIXES = {".yaml", ".yml"}
_READ_FAILURES = (
    OSError, KeyError, ValueError, TypeError, IndexError, AttributeError, yaml.YAMLError,
)
_ROW_SCHEMA = (
    "row_id", "role", "blade_family", "periodicity", "phase_rad", "suction_side_override",
)
_TrailingEdgeOverride = TrailingEdge | Sequence[TrailingEdge] | Mapping[int | str, TrailingEdge]


def _blocks(text, name):
    pattern = rf"^\s*NI_BEGIN[ \t]+{name}\b([^\n]*)\n(.*?)^\s*NI_END[ \t]+{name}\b[^\n]*"
    return re.findall(pattern, text, re.I | re.M | re.S)


def _value(text, key, default=None):
    match = re.search(rf"^[ \t]*{key}[ \t]+([^\r\n]+)", text, re.M | re.I)
    if match:
        return match[1].strip().strip('"')
    if default is not None:
        return default
    raise GeometryError(f"Missing geomTurbo field {key}. Check the selected record.")


def _points(lines, dim, scale):
    n = int(lines[0])
    data = np.asarray([line.split() for line in lines[1 : 1 + n]], dtype=float)
    if data.shape != (n, dim) or n < 2 or not np.isfinite(data).all():
        raise GeometryError(f"Expected {n} finite points with {dim} coordinates each.")
    return data * scale


def _wall_segments(text, scale):
    curves = {}
    for _, body in _blocks(text, "basic_curve"):
        name = _value(body, "NAME")
        match = re.search(r"^\s*(ZR|RZ)([^\n]*)\n", body, re.M | re.I)
        if match is None:
            raise GeometryError(f"Wall curve {name} needs ZR or RZ coordinates.")
        coords = _points(body[match.end() :].splitlines(), 2, scale)
        curves[name] = (
            coords if match[1].upper() == "ZR" else coords[:, ::-1],
            "polyline" in match[2].lower(),
        )
    walls = {}
    for label, body in _blocks(text, "channel_curve"):
        name = label.strip().lower()
        if name not in {"hub", "shroud"}:
            continue
        refs = re.findall(r"VERTEX\s+CURVE_P\s+(\S+)\s+(\S+)", body, re.I)
        pieces = []
        for (a, start), (b, end) in zip(refs[:-1], refs[1:], strict=True):
            if a != b:
                continue
            if {float(start), float(end)} != {0, 1}:
                raise GeometryError(f"{name} uses a partial wall curve. Supply full segments.")
            points, linear = curves[a]
            directed = points if float(start) == 0 else points[::-1]
            if pieces and not np.allclose(pieces[-1].points[-1], directed[0], atol=1e-12, rtol=0):
                raise GeometryError(f"Wall segments do not meet on {name}.")
            pieces.append(WallSegment(a, directed, linear))
        if not pieces:
            raise GeometryError(f"No complete wall segment on {name}.")
        if name in walls:
            raise GeometryError(f"Duplicate channel curve {name}.")
        walls[name] = tuple(pieces)
    if set(walls) != {"hub", "shroud"}:
        raise GeometryError("Both hub and shroud channel curves are required.")
    return walls


def _gap(body, name, scale):
    blocks = _blocks(body, name)
    if not blocks:
        return None
    return tuple(
        scale * float(_value(blocks[0][1], "WIDTH_AT_" + k + "_EDGE"))
        for k in ("LEADING", "TRAILING")
    )


def _sectional(body, scale):
    sections = {}
    matches = list(
        re.finditer(r"^\s*(suction|pressure)\s*\n\s*SECTIONAL\s*\n\s*(\d+)", body, re.I | re.M)
    )
    for i, m in enumerate(matches):
        region = body[m.end() : matches[i + 1].start() if i + 1 < len(matches) else len(body)]
        groups = re.split(r"^\s*#\s*section\s+[^\n]+\n", region, flags=re.I | re.M)[1:]
        if len(groups) != int(m[2]):
            raise GeometryError(f"{m[1]} declares {m[2]} sections and contains {len(groups)}.")
        points = []
        for group in groups:
            lines = group.strip().splitlines()
            if lines[0].strip().upper() != "XYZ":
                raise GeometryError(f"Expected Cartesian XYZ sections, found {lines[0]}.")
            points.append(_points(lines[1:], 3, scale))
        side = m[1].lower()
        if side in sections:
            raise GeometryError(f"Duplicate {side} SECTIONAL record on a blade body.")
        sections[side] = points
    if set(sections) != {"suction", "pressure"}:
        raise GeometryError("Supply suction and pressure SECTIONAL records with XYZ points.")
    return sections


def _scale_and_axis(path, text):
    scale = 1.0
    for key, default in (("UNITS-FACTOR", None), ("SCALE-GEOMETRY-FACTOR", "1.0")):
        raw = _value(text, key, default)
        try:
            factor = float(raw)
        except ValueError as exc:
            raise GeometryError(f"{path.name}: set {key} to a positive finite number.") from exc
        if not np.isfinite(factor) or factor <= 0:
            raise GeometryError(f"{path.name}: set {key} to a positive finite number, got {raw!r}.")
        scale *= factor
    if not np.isfinite(scale) or scale <= 0:
        raise GeometryError(f"{path.name}: combined geometry scale must be positive and finite.")
    for alias in ("AXIS_AXIAL_DIR", "AXIS_DIRECTION", "DIRECTION", "ORIGIN", "AXIS_ORIGIN"):
        default = [0, 0, 0] if "ORIGIN" in alias else [0, 0, 1]
        for _, axis in _blocks(text, "NITurbomachineryAxis"):
            actual = np.fromstring(_value(axis, alias, " ".join(map(str, default))), sep=" ")
            if not np.array_equal(actual, default):
                raise GeometryError("Transform the geometry to a +z axis at the origin in metres.")
    return scale


def _raw_row(block: str, scale: float) -> SourceRow:
    header = re.split(r"^\s*NI_BEGIN\b", block, maxsplit=1, flags=re.I | re.M)[0]
    name = _value(header, "NAME")
    count = int(_value(header, "PERIODICITY"))
    speed = _value(header, "ROTATION_SPEED", "")
    rpm = float(speed) if speed else None
    if count < 1 or (rpm is not None and not np.isfinite(rpm)):
        raise GeometryError(f"{name}: supply positive periodicity and finite RPM.")
    bodies = []
    for _, body in _blocks(block, "niblade") or [("", block)]:
        records = _blocks(body, "nibladegeometry")
        if len(records) != 1:
            raise GeometryError(f"{name}: supply one sectional geometry for each blade body.")
        geom = records[0][1]
        topology = re.search(r"^[ \t]*#[ \t]*paraturbo_te_type[ \t]+(\S+)", geom, re.M)
        sections = _sectional(geom, scale)
        bodies.append(SourceBody(
            id=f"b{len(bodies)}",
            name=_value(body, "NAME", f"body{len(bodies)}"),
            suction=tuple(sections["suction"]), pressure=tuple(sections["pressure"]),
            tip_gap_m=_gap(body, "NITipGap", scale), hub_gap_m=_gap(body, "NIHubGap", scale),
            extensions=tuple(float(_value(geom, "blade_expansion_factor_" + k, "0.01"))
                             for k in ("hub", "shroud")),
            te_hint=topology[1] if topology else None,
        ))
    return SourceRow(name, count, rpm, None if rpm is None else rpm * np.pi / 30,
                     "pending" if rpm is None else "file", tuple(bodies))


def _read_geometry(path: Path, expected: str | None = None) -> GeometrySource:
    return _parse_geometry(path, path.read_bytes(), expected)


def _parse_geometry(path: Path, blob: bytes, expected: str | None = None) -> GeometrySource:
    digest = hashlib.sha256(blob).hexdigest()
    if expected is not None and digest != expected:
        raise ReadError(f"{path.name}: geometry SHA-256 mismatch. Check the selected revision.")
    text = blob.decode("utf-8-sig").replace("\r\n", "\n")
    scale = _scale_and_axis(path, text)
    walls = _wall_segments(text, scale)
    rows = tuple(_raw_row(block, scale) for _, block in _blocks(text, "nirow"))
    if not rows:
        raise GeometryError(f"{path.name} needs a rotor or stator with a positive blade count.")
    return GeometrySource(path.stem, rows, walls["hub"], walls["shroud"], digest, _template=blob)


def _manifest(path: Path) -> GeometrySource:
    from ..sectional import _resolve_shafts

    cfg = _resolve_shafts(tomllib.loads(path.read_text(encoding="utf-8-sig")))
    if cfg.get("axis") != "+Z" or cfg.get("length_unit") != "m":
        raise ReadError("Declare axis='+Z' and length_unit='m' in the case manifest.")
    publish, confidential = cfg.get("publish", False), cfg.get("confidential", False)
    if (type(publish) is not bool or type(confidential) is not bool
            or (publish and confidential)):
        raise ReadError("Use Boolean publish and confidential flags, never both true.")
    expected = cfg.get("geometry_sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ReadError("Specify geometry_sha256 as a 64-digit SHA-256 hex string.")
    source = _read_geometry(path.parent / cfg["geometry"], expected.lower())
    spec = cfg.get("rows")
    if not isinstance(spec, list) or len(spec) != len(source.rows):
        raise ReadError("Specify exactly one entry in rows for each geometry row.")
    rows = []
    for row, meta in zip(source.rows, spec, strict=True):
        if not isinstance(meta, Mapping) or meta.get("row_id") != row.name:
            raise ReadError(f"Expected row_id {row.name!r} in file order.")
        if type(meta.get("blade_count")) is not int or meta["blade_count"] != row.blade_count:
            raise ReadError(f"{row.name}: blade_count differs from the geometry periodicity.")
        omega = meta.get("omega_z_rad_s", "pending")
        if omega == "pending":
            rows.append(replace(row, omega_rad_s=None, motion_source="pending"))
        else:
            if cfg.get("omega_unit") != "rad/s":
                raise ReadError("Declare omega_unit='rad/s' when specifying angular speeds.")
            if type(omega) not in (int, float) or not np.isfinite(float(omega)):
                raise ReadError(f"{row.name}: supply a finite omega_z_rad_s or 'pending'.")
            rows.append(replace(row, omega_rad_s=float(omega), motion_source="manifest"))
    name = cfg.get("case_id", path.parent.name)
    if not isinstance(name, str) or not name.strip():
        raise ReadError("Set case_id to a non-empty string.")
    return replace(source, name=name, rows=tuple(rows), publish=publish, confidential=confidential)


def read(path: str | os.PathLike) -> GeometrySource:
    """Read source geometry without fitting, closing edges or trimming to endwalls.

    Parameters
    ----------
    path : str or path-like
        A SECTIONAL geomTurbo file, a TOML case manifest or its directory.
        A manifest must identify the geometry by SHA-256. Motion marked
        ``pending`` stays unresolved even if the geometry file specifies zero.

    Returns
    -------
    GeometrySource
        Immutable geometry in metres, with the file's side labels and every
        blade body. Call ``source.build()`` for the axial representation.

    Examples
    --------
    >>> import paraturbo as pt
    >>> src = pt.read(pt.data_path("rotor67/rotor67.geomTurbo"))
    >>> src.row(0).blade_count
    22
    >>> side = src.row(0).body().surface("pressure")
    >>> side([0.0, 0.5, 1.0], 0.5).shape
    (3, 3)
    """
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "case.toml"
    try:
        if path.suffix.lower() == ".toml":
            return _manifest(path)
        return _read_geometry(path)
    except ParaTurboError:
        raise
    except (*_READ_FAILURES, OverflowError) as exc:
        raise ReadError(f"Cannot read source geometry from {path}: {exc}") from exc


def _geomturbo(path):
    source = _read_geometry(path)
    return source._axial_walls(), [row._description() for row in source.rows]

def _inline(data, base, scale):
    def points(name, dim):
        table = np.genfromtxt(base / name, delimiter=",", names=True)
        return scale * np.column_stack([table[k] for k in dim])

    walls = {}
    for k in ("hub", "shroud"):
        chunks = [
            sample_wall(points(entry["file"], "zr"), entry["interpolation"] == "polyline")
            for entry in data["endwalls"][k]
        ]
        walls[k] = Wall(np.concatenate([v if i == 0 else v[1:] for i, v in enumerate(chunks)]))
    rows = []
    for entry in data["rows"]:
        if len(entry["blades"]) != 1:
            raise GeometryError("Supply one sectional main blade per row.")
        blade = entry["blades"][0]
        ext = blade.get("span_extension", {})
        rows.append(
            dict(
                name=entry["name"],
                count=int(entry["blade_count"]),
                rpm=entry["rpm"],
                extensions=(ext.get("hub", 0.01), ext.get("shroud", 0.01)),
                hub_gap=None,
                tip_gap=None,
                te_type=blade.get("te_type", "round"),
                **{
                    side: [points(sec[side], "xyz") for sec in blade["sections"]]
                    for side in ("suction", "pressure")
                },
            )
        )
    return walls, rows


def _experiment(path):
    """Read independently sampled pressure-ratio and efficiency observations in kg/s."""
    aliases = {
        "mass_flow_kg_s": "corrected_mass_flow_kg_s",
        "pressure_ratio": "pressure_ratio_tt",
        "efficiency": "efficiency_tt",
    }
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(aliases.values()) <= set(reader.fieldnames or []):
            raise ReadError(
                f"{path.name} needs corrected_mass_flow_kg_s, pressure_ratio_tt and efficiency_tt."
            )
        table = {key: [] for key in aliases}
        for line, row in enumerate(reader, 2):
            for key, col in aliases.items():
                item = float(row[col]) if row[col] else None
                if item is not None and not np.isfinite(item):
                    raise ReadError(
                        f"{path.name} line {line}: nonfinite {col}. Leave missing readings empty."
                    )
                table[key].append(item)
            if table["mass_flow_kg_s"][-1] is None or all(
                table[k][-1] is None for k in ("pressure_ratio", "efficiency")
            ):
                raise ReadError(
                    f"{path.name} line {line} needs a flow and at least one measured value."
                )
    return table


def _yaml_mapping(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as stream:
        data = yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if not isinstance(data, dict):
        raise ReadError(f"{path.name} needs a YAML mapping describing the machine geometry.")
    return data


def _te_overrides(rows, te_type):
    if te_type is None:
        return
    if isinstance(te_type, str):
        overrides = dict.fromkeys(range(len(rows)), te_type)
    elif isinstance(te_type, Mapping):
        overrides = {}
        for key, value in te_type.items():
            matches = [
                i for i, row in enumerate(rows)
                if (type(key) is int and key == i)
                or (isinstance(key, str) and key in (row["name"], row.get("row_id")))
            ]
            if len(matches) != 1 or matches[0] in overrides:
                raise SettingsError(f"te_type key {key!r} must select one distinct blade row.")
            overrides[matches[0]] = value
    elif isinstance(te_type, Sequence) and len(te_type) == len(rows):
        overrides = dict(enumerate(te_type))
    else:
        raise SettingsError("Supply one te_type, one per row, or a mapping by row index/name/ID.")
    for index, value in overrides.items():
        row = rows[index]
        if not isinstance(value, str) or value not in ("round", "sharp", "cut"):
            raise SettingsError(f"{row['name']}: choose te_type='round', 'sharp' or 'cut'.")
        row["te_type"] = value


def _inputs(path, data=None, *, ancestors=frozenset(), te_type=None):
    if data is None and path.suffix.lower() not in _YAML_SUFFIXES:
        walls, rows = _geomturbo(path)
        _te_overrides(rows, te_type)
        return path.stem, walls, rows, {}
    resolved = path.resolve()
    if resolved in ancestors:
        raise ReadError(f"{path.name} refers back to itself. Check legacy geometry paths.")
    if data is None:
        data = _yaml_mapping(path)
    if data.get("experiment"):
        data["experiment_values"] = _experiment(path.parent / data["experiment"])
    if "geometry" in data and "turbogeom" not in data:
        _, walls, rows, _ = _inputs(
            path.parent / data["geometry"], ancestors=ancestors | {resolved}
        )
        overrides = data.get("rows", [])
        if overrides and len(overrides) != len(rows):
            raise GeometryError(
                f"{path.name} has {len(overrides)} row settings for {len(rows)} rows."
            )
        for row, spec in zip(rows, overrides, strict=False):
            row.update({key: spec[key] for key in _ROW_SCHEMA if key in spec})
            if "te_type" in spec:
                row["te_type"] = spec["te_type"]
            for k in ("tip_gap", "hub_gap"):
                if k + "_mm" in spec:
                    v = spec[k + "_mm"]
                    row[k] = None if v is None else (v * 0.001,) * 2
        if "grid_recipe" in data:
            from paraturbo.geometry.readers.curves import read_position_curves

            table = read_position_curves(path.parent / data["grid_recipe"])
            for group in ("walls", "edge"):
                table[group] = {k: v.tolist() for k, v in table[group].items()}
            data["position_curves"] = table
        _te_overrides(rows, te_type)
        return data["name"], walls, rows, data
    if data.get("turbogeom") != 1 or data.get("units") not in _LENGTH:
        raise GeometryError(f"{path.name} must declare turbogeom: 1 and its length units.")
    scale = _LENGTH[data["units"]]
    if "source" in data:
        walls, rows = _geomturbo(path.parent / data["source"]["path"])
    else:
        walls, rows = _inline(data, path.parent, scale)
    for row, spec in zip(rows, data["rows"], strict=True):
        if row["name"].casefold() != spec["name"].casefold():
            raise GeometryError(f"Row {spec['name']} does not match geometry row {row['name']}.")
        row.update({key: spec[key] for key in _ROW_SCHEMA if key in spec})
        if "te_type" in spec:
            row["te_type"] = spec["te_type"]
        for k in ("tip_gap", "hub_gap"):
            if k in spec:
                gap = spec[k]
                row[k] = None if gap is None else tuple(scale * gap[e] for e in ("le", "te"))
    _te_overrides(rows, te_type)
    return data["name"], walls, rows, data


def _machine(name, walls, rows, data) -> AxialMachine:
    source = tuple({side: tuple(row[side]) for side in ("pressure", "suction")} for row in rows)
    return AxialMachine(name, walls, tuple(prepare_row(row, walls) for row in rows), data, source)


def read_case(
    path: str | os.PathLike, *, te_type: _TrailingEdgeOverride | None = None
) -> AxialMachine:
    """Load a SECTIONAL geomTurbo case or a ParaTurbo/TurboGeom YAML machine.

    Parameters
    ----------
    path : str or os.PathLike
        Geometry file, with YAML detected by the .yaml or .yml suffix.
    te_type : {"round", "sharp", "cut"}, sequence or mapping, optional
        Override the sectional topology for all rows, in downstream order, or by
        zero-based row index, name or ID. Unspecified rows retain file settings.
        Fitted ParaTurbo snapshots store their topology and cannot be overridden.

    Returns
    -------
    Machine
        Fitted rows and passage walls in metres.

    Examples
    --------
    >>> import paraturbo as pt
    >>> read_case(pt.data_path("rotor37/rotor37.geomTurbo")).rows[0].blade_count
    36
    """
    try:
        path = Path(path).expanduser()
        if path.is_dir() or path.suffix.lower() == ".toml":
            return read(path).build(te_type=te_type)
        if path.suffix.lower() in _YAML_SUFFIXES:
            from paraturbo.geometry.readers.yaml import read_yaml

            if te_type is None:
                return read_yaml(path)
            data = _yaml_mapping(path)
            if "paraturbo" in data:
                raise SettingsError("te_type cannot override a fitted ParaTurbo snapshot. "
                                    "Load its original sectional geometry to change topology.")
            return _machine(*_inputs(path, data, te_type=te_type))
        return _machine(*_inputs(path, te_type=te_type))
    except ParaTurboError:
        raise
    except _READ_FAILURES as exc:
        raise ReadError(
            f"Cannot read geometry from {path}: {exc}. Check the input records."
        ) from exc


def read_sections(path: str | os.PathLike, *, row: int = 0) -> dict[str, tuple[np.ndarray, ...]]:
    """Read the raw section polylines of one row without fitting them.

    Unlike :func:`paraturbo.load`, open leading or trailing edges are accepted.

    Parameters
    ----------
    path : str or os.PathLike
        A geomTurbo file, TurboGeom manifest or ParaTurbo snapshot.
    row : int, optional
        Zero-based row index.

    Returns
    -------
    dict
        ``{"pressure": (...), "suction": (...)}``, tuples of (n, 3) XYZ arrays in metres.

    Examples
    --------
    >>> import paraturbo as pt
    >>> sections = read_sections(pt.data_path("rotor37/rotor37.geomTurbo"))
    >>> len(sections["pressure"])
    15
    """
    try:
        path = Path(path)
        if path.is_dir() or path.suffix.lower() not in _YAML_SUFFIXES:
            raw = read(path)
            if type(row) is not int or not 0 <= row < len(raw.rows):
                raise SettingsError(f"Select a source section row in [0, {len(raw.rows) - 1}].")
            body = raw.row(row).body()
            return {k: tuple(x.copy() for x in getattr(body, k)) for k in ("pressure", "suction")}
        data = _yaml_mapping(path)
        if data is not None and "paraturbo" in data:
            return AxialMachine.from_yaml(path).source_sections(row)
        _, _, rows, _ = _inputs(path, data)
        if type(row) is not int or not 0 <= row < len(rows):
            raise SettingsError(f"Select a source section row in [0, {len(rows) - 1}]; got {row}.")
        return {side: tuple(rows[row][side]) for side in ("pressure", "suction")}
    except ParaTurboError:
        raise
    except _READ_FAILURES as exc:
        raise ReadError(
            f"Cannot read sections from {path}: {exc}. Check the input points."
        ) from exc
