# SPDX-License-Identifier: MIT
"""Lossless sectional geometry and versioned CSV exchange."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import tomllib
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from paraturbo.errors import ParaTurboError, ReadError, SettingsError

from .machine import SIDES, Blade, Machine, Row, Segment, _number, _positive, _require, _safe

SCHEMA = "paraturbo.geometry/1"
_DRAFT = "paraturbo.geometry/1-draft"

WALL = "segment_id,point_id,z,r"
BLADE = "body_id,section_id,side,point_id,x,y,z"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _layout(m):
    def fields(**kw):
        return {k: v for k, v in kw.items() if v is not None}

    def wall(v):
        return [dict(name=q.name, linear=q.linear, count=len(q.points)) for q in v]

    def body(b):
        return fields(
            id=b.id,
            name=b.name,
            tip_gap_m=b.tip_gap_m,
            hub_gap_m=b.hub_gap_m,
            extensions=b.extensions,
            te_hint=b.te_hint,
            pressure_counts=list(map(len, b.pressure)),
            suction_counts=list(map(len, b.suction)),
        )

    return dict(
        schema=SCHEMA,
        id=m.id,
        length_unit="m",
        axis="+Z",
        handedness="right",
        origin_m=[0, 0, 0],
        publish=m.publish,
        confidential=m.confidential,
        origin_sha256=m.origin_sha256,
        hub=wall(m.hub),
        shroud=wall(m.shroud),
        rows=[
            fields(
                id=r.id,
                label=r.label,
                periodicity=r.periodicity,
                omega_z_rad_s=r.omega_z_rad_s,
                source_rpm=r.source_rpm,
                motion_source=r.motion_source,
                bodies=[body(b) for b in r.bodies],
            )
            for r in m.rows
        ],
    )


def _arrays(m):
    for k in ("hub", "shroud"):
        for i, w in enumerate(getattr(m, k)):
            yield f"{k}/{i}", w.points
    for r in m.rows:
        for b in r.bodies:
            for j in range(len(b.pressure)):
                for s in SIDES:
                    yield f"{r.id}/{b.id}/{j}/{s}", getattr(b, s)[j]


def _fingerprint(m):
    # The v1 record layout is unchanged. Keep historical design IDs stable.
    h = hashlib.sha256(json.dumps(dict(_layout(m), schema=_DRAFT), sort_keys=True).encode())
    for _, a in _arrays(m):
        h.update(a.tobytes())
    return h.hexdigest()


def _manifest(m):
    obj = _layout(m)
    lines = []

    def emit(q):
        for k, v in q.items():
            if k not in ("hub", "shroud", "rows", "bodies"):
                lines.append(k + " = " + json.dumps(v, ensure_ascii=False, allow_nan=False))

    emit(obj)
    for key in ("hub", "shroud", "rows"):
        for item in obj[key]:
            lines.append("\n[[" + key + "]]")
            emit(item)
            for b in item.get("bodies", []):
                lines.append("\n[[rows.bodies]]")
                emit(b)
    return "\n".join(lines) + "\n"


def _write(m, directory):
    """Write to a new directory only. Use shortest binary64 round-trip decimals."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    (root / "geometry.toml").write_text(_manifest(m), encoding="utf8", newline="\n")
    for name in ["hub", "shroud", *[r.id for r in m.rows]]:
        with (root / (name + ".csv")).open("x", encoding="utf8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")

            def emit(pre, a, writer=w):
                for j, p in enumerate(a):
                    writer.writerow((*pre, j, *[repr(float(x)) for x in p]))

            if name in ("hub", "shroud"):
                w.writerow(WALL.split(","))
                for i, v in enumerate(getattr(m, name)):
                    emit((i,), v.points)
            else:
                w.writerow(BLADE.split(","))
                for b in m.row(name).bodies:
                    for i in range(len(b.pressure)):
                        for side in SIDES:
                            emit((b.id, i, side), getattr(b, side)[i])
    (root / "SHA256SUMS").write_text(
        "".join(_sha(p) + "  " + p.name + "\n" for p in sorted(root.iterdir())),
        encoding="utf8",
        newline="\n",
    )
    return root


def _resolve_shafts(manifest):
    """Resolve signed operating RPM once per shaft, leaving file RPM untouched."""
    shafts = manifest.get("shafts", {})
    for row in manifest["rows"]:
        if "shaft" not in row:
            continue
        key = row["shaft"]
        if key not in shafts or "omega_z_rad_s" in row:
            raise ValueError(f"Unknown shaft or conflicting speed: {key}")
        rpm = shafts[key]["rpm"]
        if type(rpm) not in (int, float) or not np.isfinite(rpm):
            raise ValueError(f"Invalid signed RPM for {key}")
        row["omega_z_rad_s"] = rpm * np.pi / 30
    return manifest


def _read(directory, *, verify=True):
    """Validate exact record keys in canonical order. No sorting or healing."""
    root = Path(directory)
    fp = root / "geometry.toml"
    _require(not fp.is_symlink(), "Manifest link rejected")
    t = _resolve_shafts(tomllib.loads(fp.read_text(encoding="utf-8-sig")))
    _require(
        t["schema"] in (SCHEMA, _DRAFT)
        and t["axis"] == "+Z"
        and t["handedness"] == "right"
        and t["length_unit"] == "m"
        and t["origin_m"] == [0, 0, 0],
        "Unsupported geometry frame",
    )

    names = ["hub", "shroud"] + [_safe(r["id"]) for r in t["rows"]]
    expected = {n + ".csv" for n in names} | {"geometry.toml"}
    _require(
        {p.name for p in root.glob("*.csv")} == expected - {"geometry.toml"},
        "CSV set differs from manifest",
    )
    for name in expected | ({"SHA256SUMS"} if verify else set()):
        _require(
            not (root / name).is_symlink() and (root / name).is_file(), f"{name}: missing or linked"
        )
    if verify:
        lines = (root / "SHA256SUMS").read_text(encoding="utf8").splitlines()
        _require(len(lines) == len(expected), "Incomplete checksums")
        csv_bytes = {n: (root / (n + ".csv")).read_bytes() for n in names}
        _require(
            _sha(fp) + "  geometry.toml" in lines, "geometry.toml: SHA-256 mismatch"
        )
        for n in names:
            digest = hashlib.sha256(csv_bytes[n]).hexdigest()
            _require(digest + "  " + n + ".csv" in lines, n + ".csv: SHA-256 mismatch")
    else:
        csv_bytes = {n: (root / (n + ".csv")).read_bytes() for n in names}

    @contextmanager
    def table(name, header):
        text = csv_bytes[name].decode("utf-8-sig")
        header_cols = header.split(",")
        if '"' not in text and "\r\r" not in text:
            rows_txt = text.splitlines()
            _require(bool(rows_txt) and rows_txt[0] == header, name + ": invalid header")
            pos = 1

            def fast_block(prefix, count, dim):
                nonlocal pos
                _require(_positive(count) >= 2, name + ": insufficient points")
                pre_base = ",".join(map(str, prefix)) + "," if prefix else ""
                flat: list[float] = []
                total = len(rows_txt)
                for i in range(count):
                    head = f"{pre_base}{i},"
                    if pos >= total or not rows_txt[pos].startswith(head):
                        raise ValueError(f"{name}.csv line {pos + 1}, expected {prefix}/{i}")
                    tail = rows_txt[pos][len(head) :].split(",")
                    pos += 1
                    if len(tail) != dim:
                        raise ValueError(f"{name}.csv line {pos}, expected {prefix}/{i}")
                    try:
                        flat.extend(map(float, tail))
                    except ValueError:
                        raise ValueError(f"{name}.csv line {pos}, invalid number") from None
                return np.asarray(flat, dtype=float).reshape(count, dim)

            yield fast_block
            _require(pos == len(rows_txt), f"{name}.csv extra rows at {pos + 1}")
            return

        with io.StringIO(text, newline="") as f:
            data = csv.reader(f, strict=True)
            _require(next(data, None) == header_cols, name + ": invalid header")

            def block(prefix, count, dim):
                _require(_positive(count) >= 2, name + ": insufficient points")
                a = []
                for i in range(count):
                    v = next(data, None)
                    where = f"{name}.csv line {data.line_num}, expected {prefix}/{i}"
                    _require(
                        v is not None
                        and len(v) == len(prefix) + 1 + dim
                        and v[:-dim] == [*map(str, prefix), str(i)],
                        where,
                    )
                    try:
                        q = [float(x) for x in v[-dim:]]
                    except ValueError:
                        raise ValueError(where + " invalid number") from None
                    a.append(q)
                return a

            yield block
            _require(next(data, None) is None, f"{name}.csv extra rows at {data.line_num}")

    def wall(k):
        with table(k, WALL) as get:
            return tuple(
                Segment(x["name"], get([i], x["count"], 2), x["linear"]) for i, x in enumerate(t[k])
            )

    rows = []
    for r in t["rows"]:
        bodies = []
        with table(r["id"], BLADE) as get:
            for b in r["bodies"]:
                q = {k: [] for k in SIDES}
                for j, counts in enumerate(
                    zip(b["pressure_counts"], b["suction_counts"], strict=True)
                ):
                    for s, n in zip(SIDES, counts, strict=True):
                        q[s].append(get([b["id"], j, s], n, 3))
                bodies.append(
                    Blade(
                        b["id"],
                        b["name"],
                        **q,
                        tip_gap_m=b.get("tip_gap_m"),
                        hub_gap_m=b.get("hub_gap_m"),
                        extensions=b.get("extensions"),
                        te_hint=b.get("te_hint"),
                    )
                )
        rows.append(
            Row(
                r["id"],
                r["periodicity"],
                bodies,
                r.get("omega_z_rad_s"),
                r.get("source_rpm"),
                r["motion_source"],
                r.get("label"),
            )
        )
    m = Machine(
        t["id"],
        wall("hub"),
        wall("shroud"),
        rows,
        t.get("origin_sha256", ""),
        t["publish"],
        t["confidential"],
    )

    return m


def _yaml(path):
    from paraturbo.geometry.readers.geomturbo import _LENGTH, _yaml_mapping

    t = _yaml_mapping(path)
    _require(t.get("turbogeom") == 1 and "source" not in t, "Use pt.load for fitted snapshots")
    scale = _LENGTH[t["units"]]

    def points(file, header):
        file = (path.parent / file).resolve()
        _require(file.is_relative_to(path.parent.resolve()), "Use local CSV files")
        with file.open(encoding="utf-8-sig") as stream:
            _require(stream.readline().strip() == header, "Unexpected coordinate header")
            return np.loadtxt(stream, delimiter=",", comments=None) * scale

    def wall(k):
        return tuple(
            Segment(f"{k}{i}", points(v["file"], "z,r"), v["interpolation"] == "polyline")
            for i, v in enumerate(t["endwalls"][k])
        )

    def gap(v):
        return None if v is None else tuple(scale * _number(v[e]) for e in ("le", "te"))

    def blade(i, b, r):
        ext = b.get("span_extension", {})
        sides = {s: tuple(points(v[s], "x,y,z") for v in b["sections"]) for s in SIDES}
        return Blade(
            f"b{i}",
            b["name"],
            **sides,
            tip_gap_m=gap(r.get("tip_gap")),
            hub_gap_m=gap(r.get("hub_gap")),
            extensions=(ext.get("hub", 0.01), ext.get("shroud", 0.01)),
            te_hint=b.get("te_type", "round"),
        )

    rows = []
    for key, r in zip(_ids([v["name"] for v in t["rows"]]), t["rows"], strict=True):
        rpm = r.get("rpm")
        rows.append(
            Row(
                key,
                r["blade_count"],
                tuple(blade(i, b, r) for i, b in enumerate(r["blades"])),
                None if rpm is None else _number(rpm) * np.pi / 30,
                rpm,
                "pending" if rpm is None else "file",
                r["name"] if key != r["name"] else None,
            )
        )
    return Machine(t["name"], wall("hub"), wall("shroud"), tuple(rows))


def _ids(names):
    try:
        if len(set(_safe(n).lower() for n in names)) == len(names):
            return names
    except ValueError:
        pass
    return [f"row{i + 1}" for i in range(len(names))]


def _bundled(path, name, *, verify=True):
    """Read native CSV, preserving the verified export template when available."""
    folder = path.parent.parent
    if path.parent.name != "source" or folder.name != name:
        return read_machine(path, verify=verify)
    machine = read_machine(folder / "geometry.toml", verify=verify)
    case = path.with_name("case.toml")
    source = read_machine(case if case.exists() else path, verify=verify)
    if _fingerprint(machine) != _fingerprint(source):
        raise ReadError(f"{name}: bundled CSV differs from source")
    return replace(machine, _template=source._template)


def _registered(name, *, verify=True, allow_yaml=True):
    """Resolve a verified name without losing the private registry boundary."""
    from paraturbo.cases import info

    entry = info(name)
    path = entry.path()
    if not allow_yaml and path.suffix.lower() in (".yaml", ".yml"):
        raise SettingsError("This case uses a YAML model. Use info or sample --frame trimmed.")
    if entry.tier == "bundled":
        return _bundled(path, name, verify=verify)
    source = read_machine(path, verify=verify)
    return replace(source, publish=False, confidential=True) if entry.tier == "private" else source


def read_machine(path, *, verify=True) -> Machine:
    """Read native geometry without fitting an axial model.

    Parameters
    ----------
    path : path-like or GeometrySource
        Case identifier, sectional directory, geometry.toml, geomTurbo, case.toml,
        inline TurboGeom YAML or an existing Machine.
    verify : bool
        Verify the CSV checksum list. Structural checks always apply.

    Examples
    --------
    >>> import paraturbo as pt
    >>> pt.read_machine(pt.data_path("rotor67/rotor67.geomTurbo")).row().periodicity
    22
    """
    from paraturbo.geometry.readers.geomturbo import read

    try:
        if isinstance(path, Machine):
            return path
        p = Path(path).expanduser()
        if isinstance(path, str) and path.isidentifier() and not p.exists():
            return _registered(path, verify=verify)
        if p.is_dir():
            p = p / ("geometry.toml" if (p / "geometry.toml").is_file() else "case.toml")
        if p.name == "geometry.toml":
            return _read(p.parent, verify=verify)
        if p.suffix.lower() in (".yaml", ".yml"):
            return _yaml(p)
        return read(p)
    except ParaTurboError:
        raise
    except (OSError, KeyError, ValueError, TypeError, OverflowError, csv.Error) as exc:
        raise ReadError(f"Cannot read sectional geometry: {exc}") from exc
