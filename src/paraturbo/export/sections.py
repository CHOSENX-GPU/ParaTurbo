# SPDX-License-Identifier: MIT
"""Round-trip sectional coordinates while preserving the native geometry template."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from paraturbo.errors import ExportError, SettingsError
from paraturbo.geometry.machine import Machine as GeometrySource
from paraturbo.geometry.readers.geomturbo import _parse_geometry, _scale_and_axis, read

# Locate records in the original bytes so all non-coordinate lines (including
# the author's line endings, named curves and family metadata) remain intact.
_SIDE = re.compile(
    rb"^[ \t]*(suction|pressure)\s*?\n\s*SECTIONAL\s*?\n\s*(\d+)[ \t]*\r?\n", re.I | re.M
)
_TABLE = re.compile(
    rb"^[ \t]*#[ \t]*section[^\n]*\n\s*XYZ[ \t]*\r?\n[ \t]*(\d+)[ \t]*\r?\n", re.I | re.M
)


def _encode_points(original: bytes, target: np.ndarray, scale: float) -> bytes:
    records = original.splitlines(keepends=True)
    before = np.asarray([line.split() for line in records], dtype=float) * scale
    if before.shape != target.shape:
        raise ExportError("Keep the original section point count for template export.")
    change = np.flatnonzero(np.any(before != target, axis=1))
    for i in change:
        row = records[i]
        line = row.rstrip(b"\r\n")
        prefix = line[: len(line) - len(line.lstrip())]
        text = " ".join(f"{value:.17g}" for value in target[i] / scale)
        records[i] = prefix + text.encode("ascii") + row[len(line) :]
    return b"".join(records)


def _replace_sections(source: GeometrySource, path: Path) -> bytes:
    blob = source._template
    if not blob or hashlib.sha256(blob).hexdigest() != source.sha256:
        raise ExportError("Use the unaltered template of a geometry returned by read().")
    scale = _scale_and_axis(path, blob.decode("utf-8-sig"))
    bodies = [b for row in source.rows for b in row.bodies]
    matches = list(_SIDE.finditer(blob))
    if len(matches) != 2 * len(bodies):
        raise ExportError("The source body count differs from its geomTurbo template.")
    parts = []
    cursor = 0
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(blob)
        tables = list(_TABLE.finditer(blob, match.end(), end))
        side = match[1].lower().decode("ascii")
        points = getattr(bodies[i // 2], side)
        if len(tables) != len(points) or len(points) != int(match[2]):
            raise ExportError(f"Keep the original {side} section count for template export.")
        for table, xyz in zip(tables, points, strict=True):
            start = stop = table.end()
            if int(table[1]) != len(xyz):
                raise ExportError("The modified section and source have different point counts.")
            for _ in xyz:
                stop = blob.find(b"\n", stop, end) + 1
                if stop == 0:
                    raise ExportError(f"Truncated {side} coordinate table.")
            parts.append(blob[cursor:start])
            parts.append(_encode_points(blob[start:stop], xyz, scale))
            cursor = stop
    parts.append(blob[cursor:])
    return b"".join(parts)


def _verify_coordinates(source: GeometrySource, back: GeometrySource) -> None:
    # Check supplied body identity and topology. A speed from an operating
    # manifest is deliberately kept separate from the native file RPM.
    for row, raw in zip(source.rows, back.rows, strict=True):
        if (row.name, row.blade_count, row.file_rpm) != (
            raw.name,
            raw.blade_count,
            raw.file_rpm,
        ) or len(row.bodies) != len(raw.bodies):
            raise ExportError("Only original sectional coordinates may change in this writer.")
        for blade, hit in zip(row.bodies, raw.bodies, strict=True):
            keys = ("name", "extensions", "hub_gap_m", "tip_gap_m", "te_hint")
            if any(getattr(blade, k) != getattr(hit, k) for k in keys):
                raise ExportError("The blade metadata differs from the native source.")
            for side in ("pressure", "suction"):
                for a, b in zip(getattr(blade, side), getattr(hit, side), strict=True):
                    if not np.allclose(a, b, rtol=4 * np.finfo(float).eps, atol=0):
                        raise ExportError(f"{row.name}/{side}: section verification failed.")
    for name in ("hub", "shroud"):
        for a, b in zip(getattr(source, name), getattr(back, name), strict=True):
            if a.name != b.name or a.linear != b.linear or not np.array_equal(a.points, b.points):
                raise ExportError("Only section vertices can change. The wall template is fixed.")


def write_sections(source: GeometrySource, path: str | os.PathLike) -> Path:
    """Write the source's XYZ sections into its native geomTurbo template.

    Parameters
    ----------
    source : GeometrySource
        Result of paraturbo.read, optionally transformed with shift_azimuth.
        Curves, gaps, file RPM, units, family order and section sizes are fixed.
        Motion overrides in an operating manifest are not written to the file.
    path : str or path-like
        Output file. Use a separate file to retain the original input.

    Returns
    -------
    pathlib.Path
        Output path. The geometry is parsed and checked before writing.

    Examples
    --------
    >>> import tempfile
    >>> import paraturbo as pt
    >>> src = pt.read(pt.data_path("rotor67/rotor67.geomTurbo"))
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     p = write_sections(src.shift_azimuth(0.001), Path(folder) / "edited.geomTurbo")
    ...     pt.read(p).row().blade_count
    22
    """
    if not isinstance(source, GeometrySource):
        raise SettingsError("Supply pt.read(path) geometry or use write_geomturbo for a Machine.")
    dest = Path(path)
    try:
        encoded = _replace_sections(source, dest)
        _verify_coordinates(source, _parse_geometry(dest, encoded))
        _write_atomic(dest, encoded)
    except ExportError:
        raise
    except (OSError, ValueError) as exc:
        raise ExportError(f"Cannot write sectional geometry to {dest}: {exc}") from exc
    return dest


def _write_atomic(path: Path, payload: bytes) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / "payload"
        temp.write_bytes(payload)
        os.replace(temp, path)


@dataclass(frozen=True)
class ExportReport:
    """Readback errors in metres on the serialized physical blade."""

    path: Path
    sha256: str
    max_error_m: float
    rms_error_m: float
    gap_error_m: float
    chord_nodes: int


def write_physical(strip, x, template, path):
    """Replace the selected physical blade, allowing a new section layout.

    Preserve the original file units, extensions, gaps, channel and other
    blade records. The output contains the sampled physical strip without
    adding metal inside either wall. Return the verified file path.
    """
    return export_physical(strip, x, path, template=template).path


def _native_template(machine):
    """Materialize a single-family sectional input with all native points intact."""
    from types import SimpleNamespace

    from .geomturbo import _blade, _channel

    walls = {}
    for name in ("hub", "shroud"):
        segments = getattr(machine, name)
        if len(segments) != 1 or not segments[0].linear:
            raise ExportError("A segmented or curved wall needs its original template.")
        walls[name] = SimpleNamespace(export_points=segments[0].points)
    lines = [
        "GEOMETRY TURBO",
        "VERSION 5.9",
        "UNITS Meters",
        "UNITS-FACTOR 1",
        "NI_BEGIN NITurbomachineryAxis",
        "NI_END NITurbomachineryAxis",
    ]
    for line in _channel(SimpleNamespace(walls=walls), 1.0):
        for name in walls:
            if line.strip() == "NAME " + name or "VERTEX CURVE_P " + name + " " in line:
                line = line.replace(name, getattr(machine, name)[0].name)
        lines.append(line)
    for row in machine.rows:
        b = row.body()
        if len(row.bodies) != 1 or not b.extensions or b.extensions[0] != b.extensions[1]:
            raise ExportError("This blade family requires its original template.")
        meta = SimpleNamespace(
            name=row.name,
            blade_count=row.periodicity,
            rpm=row.file_rpm,
            require_rpm=lambda r=row: r.file_rpm,
            tip_gap_m=b.tip_gap_m,
            hub_gap_m=b.hub_gap_m,
            te_type=b.te_hint,
        )
        lines.extend(
            _blade(
                meta,
                dict(suction=b.suction, pressure=b.pressure),
                1.0,
                b.extensions[0],
                omit_unknown=True,
                explicit_hint=True,
            )
        )
    lines += ["NI_END GEOMTURBO", "", "NI_BEGIN GEOMETRY", "NI_END GEOMETRY"]
    return ("\n".join(lines) + "\n").encode("utf8")


def export_physical(strip, x, path, *, template=None, gap_tolerance_m=None):
    """Write a physical blade, reopen the file and audit nodes and wall gaps."""
    dest = Path(path)
    if dest.exists():
        raise FileExistsError(dest)
    machine = strip.design.machine
    generated = template is None and not machine._template
    if template is None:
        source = _parse_geometry(dest, machine._template or _native_template(machine))
    else:
        source = read(template)
    if (not generated and source.sha256 != machine.origin_sha256) or len(
        strip.design.bindings
    ) != 1:
        raise ExportError("Supply the original template and exactly one selected blade.")
    # A modified Machine can retain its parent's hash. Check the actual
    # reference coordinates before borrowing an original file as a template.
    _verify_coordinates(machine.to_source(), source)
    ri, bi, _ = strip.design.parts[strip.key]
    row = source.rows[ri]
    blade = row.bodies[bi]
    if gap_tolerance_m is not None:
        # Reserve 20% for the interleaved check on the reloaded curve.
        # Passing the refinement stencil alone does not certify the output.
        strip = strip.refine(x, tolerance_m=0.8 * gap_tolerance_m, probes=15, rounds=12)
    result = strip(x)
    if not np.isfinite(result.xyz).all():
        raise ExportError("Nonfinite physical vertices.")
    sides = dict(pressure=tuple(result.xyz[:, 0]), suction=tuple(result.xyz[:, 1]))
    expected = source._with_bodies({(ri, bi): sides})
    rows = expected.rows
    blob = source._template
    scale = _scale_and_axis(dest, blob.decode("utf-8-sig"))
    nl = b"\r\n" if b"\r\n" in blob else b"\n"
    matches = list(_SIDE.finditer(blob))
    if len(matches) != 2 * sum(len(r.bodies) for r in rows):
        raise ExportError("Unexpected number of sectional sides.")
    index = 2 * (sum(len(r.bodies) for r in rows[:ri]) + bi)
    for i in (index + 1, index):
        match = matches[i]
        side = match[1].lower().decode("ascii")
        old = getattr(blade, side)
        points = sides[side]
        stop = matches[i + 1].start() if i + 1 < len(matches) else len(blob)
        tables = list(_TABLE.finditer(blob, match.end(), stop))
        if not tables or len(tables) != len(old):
            raise ExportError("Missing native section tables.")
        end = tables[-1].end()
        for _ in old[-1]:
            end = blob.find(b"\n", end, stop) + 1
            if not end:
                raise ExportError("Truncated coordinate table.")
        lines = [str(len(points))]
        for j, trace in enumerate(points, 1):
            lines.extend((f"# section {j}", "XYZ", str(len(trace))))
            lines.extend(" ".join(format(v, ".17g") for v in xyz) for xyz in trace / scale)
        blob = blob[: match.start(2)] + nl.join(t.encode("ascii") for t in lines) + nl + blob[end:]
    # Keep the input template immutable. Write the selected operating point.
    headers = list(re.finditer(rb"(?im)^[ \t]*NI_BEGIN[ \t]+nirow[ \t]*\r?\n", blob))
    for header, operating, raw in reversed(list(zip(headers, machine.rows, rows, strict=True))):
        if operating.motion_source != "manifest" or operating.rpm == raw.file_rpm:
            continue
        start = header.end()
        end = re.search(rb"(?im)^[ \t]*NI_(?:BEGIN|END)\b", blob[start:]).start() + start
        section = blob[start:end]
        record = b" ROTATION_SPEED " + format(operating.rpm, ".17g").encode()
        section, count = re.subn(rb"(?im)^[ \t]*ROTATION_SPEED[ \t]+[^\r\n]*", record, section)
        if not count:
            section += record + nl
        blob = blob[:start] + section + blob[end:]
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        staged = Path(folder) / "blade.geomTurbo"
        staged.write_bytes(blob)
        back = read(staged)
        for operating, restored in zip(machine.rows, back.rows, strict=True):
            if operating.rpm is not None and not (
                restored.file_rpm is not None
                and np.isclose(operating.rpm, restored.file_rpm, rtol=1e-14, atol=0)
            ):
                raise ExportError(f"Operating speed mismatch for {operating.id}")
        _verify_coordinates(replace(expected, rows=tuple(
            replace(row, source_rpm=actual.file_rpm)
            for row, actual in zip(rows, back.rows, strict=True)
        )), back)
        body = back.rows[ri].bodies[bi]
        xyz = np.stack((body.pressure, body.suction), axis=1)
        err = np.linalg.norm(xyz - result.xyz, axis=-1)
        skin = replace(result, xyz=xyz).skin()
        u = strip.u
        probes = u[:-1, None] + np.diff(u)[:, None] * np.arange(1, 32, 2) / 32
        gap = strip.gap_errors(skin, probes.ravel())
        peak = float(abs(gap).max())
        if not np.isfinite(peak) or (gap_tolerance_m is not None and peak > gap_tolerance_m):
            raise ExportError(f"Readback gap residual {peak:.9g} m failed the sampled check.")
        report = ExportReport(
            dest,
            back.sha256,
            float(err.max()),
            float(np.sqrt(np.mean(err**2))),
            peak,
            len(u),
        )
        if os.name == "nt" or sys.platform == "emscripten":
            os.rename(staged, dest)
        else:
            os.link(staged, dest)
    return report


def _case_manifest(source: GeometrySource, name: str, digest: str) -> bytes:
    def quote(s):
        return json.dumps(s, ensure_ascii=False)

    lines = [
        f"case_id = {quote(name)}",
        'geometry = "geometry.geomTurbo"',
        f'geometry_sha256 = "{digest}"',
        f'parent_geometry_sha256 = "{source.sha256}"',
        'axis = "+Z"',
        'length_unit = "m"',
        'omega_unit = "rad/s"',
        "publish = false",
        "confidential = " + str(source.confidential).lower(),
    ]
    for row in source.rows:
        speed = '"pending"' if row.omega_rad_s is None else repr(float(row.omega_rad_s))
        lines.extend(
            (
                "",
                "[[rows]]",
                f"row_id = {quote(row.name)}",
                f"blade_count = {row.blade_count}",
                f"omega_z_rad_s = {speed}",
            )
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_case(
    source: GeometrySource, directory: str | os.PathLike, *, name: str | None = None
) -> Path:
    """Write a verified geometry and operating-speed manifest together.

    Parameters
    ----------
    source : GeometrySource
        Original or edited sectional geometry. The new manifest stores
        source and output SHA-256 hashes, row speeds, and confidentiality.
        It does not copy experiments or assign performance to a new design.
    directory : str or path-like
        Destination for case.toml and geometry.geomTurbo.
    name : str, optional
        New case identifier, defaulting to the source name.

    Returns
    -------
    pathlib.Path
        Path of the new case.toml. Open this file to recover the operating
        speeds, which may differ from those recorded by the CAD tool.

    Examples
    --------
    >>> import paraturbo as pt
    >>> src = pt.read(pt.data_path("rotor67/rotor67.geomTurbo"))
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = write_case(src.shift_azimuth(0.005), folder, name="trial")
    ...     pt.read(path).name
    'trial'
    """
    if not isinstance(source, GeometrySource):
        raise SettingsError("Supply a GeometrySource returned by pt.read().")
    case_id = source.name if name is None else name
    if not isinstance(case_id, str) or not case_id.strip():
        raise SettingsError("Supply a nonempty case name.")
    dest = Path(directory)
    try:
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest) as folder:
            staging = Path(folder)
            geom = write_sections(source, staging / "geometry.geomTurbo")
            manifest = staging / "case.toml"
            manifest.write_bytes(
                _case_manifest(source, case_id, hashlib.sha256(geom.read_bytes()).hexdigest())
            )
            back = read(manifest)
            if any(
                a.omega_rad_s != b.omega_rad_s for a, b in zip(source.rows, back.rows, strict=True)
            ):
                raise ExportError("Operating speeds changed during manifest verification.")
            # Publish the manifest last. A concurrent reader checks the hash
            # and cannot silently combine new geometry with stale motion.
            os.replace(geom, dest / geom.name)
            os.replace(manifest, dest / manifest.name)
    except ExportError:
        raise
    except (OSError, ValueError) as exc:
        raise ExportError(f"Cannot write case to {dest}: {exc}") from exc
    return dest / "case.toml"
