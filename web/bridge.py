"""Browser adapter. Only local, bounded geometry inputs enter the virtual filesystem."""

import io
import json
import tempfile
import tomllib
import zipfile
from pathlib import Path

import numpy as np

import paraturbo as pt

LIMIT = 64 * 1024**2
machines = {}
viewer = None


def prepare():
    """Keep SciPy and the optimizer off the file validation path."""
    global viewer
    if viewer is None:
        from paraturbo.visualization.server import Viewer

        viewer = Viewer(machines=machines)


def preview(payload):
    """Expose the contiguous double buffer directly to the browser worker."""
    args = json.loads(payload)
    strip = viewer.strip(args["name"], args["row"], args["body"])
    return np.ascontiguousarray(strip.coordinates(args["x"]), dtype=np.float64)


def unpack(raw, folder):
    """Only extract regular members beneath a fresh temporary directory."""
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        if len(entries) > 256 or sum(i.file_size for i in entries) > LIMIT:
            raise ValueError("ZIP limit: 256 files, 64 MiB uncompressed.")
        for item in entries:
            if item.is_dir():
                continue
            path = folder / item.filename
            if not path.resolve().is_relative_to(folder) or "\\" in item.filename:
                raise ValueError("Invalid ZIP path")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(archive.read(item))


def read_input(raw, kind):
    """Load a native archive or one standalone SECTIONAL file."""
    if len(raw) > LIMIT:
        raise ValueError("Maximum file size: 64 MiB")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if kind == "geomturbo":
            path = folder / "blade.geomTurbo"
            path.write_bytes(raw)
            if b"NI_BEGIN" not in raw.upper():
                raise ValueError("Expected a SECTIONAL geomTurbo file.")
            return pt.read(path)
        unpack(raw, folder)
        paths = list(folder.rglob("geometry.toml"))
        if len(paths) != 1:
            raise ValueError("Expected exactly one geometry.toml and its CSV files.")
        path = paths[0]
        machine = pt.read(path, verify=(path.parent / "SHA256SUMS").exists())
        source = path.parent / "source"
        templates = list(source.glob("*.geomTurbo"))
        if templates:
            from dataclasses import replace

            case = source / "case.toml"
            if case.exists():
                name = tomllib.loads(case.read_text("utf8"))["geometry"]
                if name != templates[0].name:
                    raise ValueError("Template name differs from source/case.toml")
            if len(templates) != 1:
                raise ValueError("Use one source template per ZIP.")
            template = pt.read(case if case.exists() else templates[0])
            if template.origin_sha256 != machine.origin_sha256:
                raise ValueError("CSV and template have different origins.")
            machine = replace(machine, _template=template._template)
        return machine


def summary(m):
    """Produce a compact meridional outline for each body."""

    def zr(side):
        return [[float(v[2]), float(np.hypot(*v[:2]))] for v in side]

    rows = []
    for r in m.rows:
        bodies = []
        for b in r.bodies:
            bodies.append(zr([s[0] for s in b.pressure] + [s[-1] for s in b.pressure[::-1]]))
        rows.append([r.id, r.periodicity, bodies])
    walls = [zrwall.points.tolist() for segments in (m.hub, m.shroud) for zrwall in segments]
    return {"geometry": {"rows": rows, "walls": walls}, "rpm": {r.id: r.rpm for r in m.rows}}


def register(name, kind, buf):
    """Validate the import before replacing the previous local machine."""
    machine = read_input(bytes(buf.to_py()), kind)
    result = summary(machine)
    machines[name] = machine
    return json.dumps(result, allow_nan=False)


def evaluate(action, payload):
    """Use the same numerical entry point as the local viewer."""
    if action == "accept":
        if viewer is not None:
            viewer.strip.cache_clear()
        machines["local"] = machines.pop("candidate")
        return "true"
    return json.dumps(viewer.evaluate("/" + action, json.loads(payload)), allow_nan=False)
