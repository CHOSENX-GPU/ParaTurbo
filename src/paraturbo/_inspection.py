# SPDX-License-Identifier: MIT
"""Small, versioned data records for notebooks, scripts and the CLI."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from paraturbo import __version__
from paraturbo.errors import ExportError, SettingsError
from paraturbo.geometry.fit import SIDES
from paraturbo.geometry.machine import Machine as GeometrySource
from paraturbo.geometry.model import AxialMachine


def _finite(obj):
    """Represent undefined diagnostic numbers by JSON null, never NaN or Infinity."""
    if isinstance(obj, Mapping):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [_finite(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _finite(obj.tolist())
    if isinstance(obj, np.generic):
        return _finite(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def json_record(kind, /, **data):
    """Encode a machine-readable command result without a dependency on a web stack."""
    payload = dict(schema="paraturbo/1", version=__version__, kind=kind, **data)
    return json.dumps(_finite(payload), ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def describe(source: GeometrySource | AxialMachine) -> dict:
    """Describe the available row identifiers, families and speed evidence."""
    if isinstance(source, GeometrySource):
        rows = []
        for r in source.rows:
            bodies = [
                dict(
                    name=b.name,
                    sections=len(b.pressure),
                    tip_gap_m=b.tip_gap_m,
                    hub_gap_m=b.hub_gap_m,
                    points=sum(len(p) for p in (*b.suction, *b.pressure)),
                )
                for b in r.bodies
            ]
            rows.append(
                dict(
                    row_id=r.name,
                    blade_count=r.blade_count,
                    omega_z_rad_s=r.omega_rad_s,
                    file_rpm=r.file_rpm,
                    motion_source=r.motion_source,
                    bodies=bodies,
                )
            )
        return dict(
            name=source.name,
            sha256=source.sha256,
            rows=rows,
            unit="m",
            publish=source.publish,
            confidential=source.confidential,
            representation="source",
            axis="+Z",
        )
    return dict(
        name=source.name,
        representation="trimmed",
        unit="m",
        axis="+Z",
        sha256=source.metadata.get("geometry_sha256"),
        publish=source.metadata.get("publish", False),
        confidential=source.metadata.get("confidential", False),
        rows=[
            dict(
                row_id=r.row_id,
                name=r.name,
                role=r.role,
                blade_count=r.blade_count,
                rpm=r.rpm,
                hub_gap_m=r.hub_gap_m,
                tip_gap_m=r.tip_gap_m,
                bodies=[
                    dict(name=b.name, blade_count=b.blade_count, topology=b.te_type)
                    for b in r.blade_families
                ],
            )
            for r in source.rows
        ],
    )


def sample_record(
    model: GeometrySource | AxialMachine,
    row,
    body,
    span,
    n_chord,
    path: Path,
    *,
    overwrite: bool,
) -> dict:
    """Save a non-pickled Cartesian grid in metres with explicit coordinate semantics."""
    if path.suffix.lower() != ".npz":
        raise ExportError("Use a .npz destination for Cartesian samples.")
    if n_chord < 2:
        raise SettingsError("Use at least two chord stations including the endpoints.")
    s = np.asarray(span, dtype=float)
    u = np.linspace(0.0, 1.0, n_chord)
    if isinstance(model, GeometrySource):
        source_row = model.row(row)
        profile = source_row.body(0 if body is None else body)
        if s.ndim != 1 or not len(s):
            raise SettingsError("Choose a nonempty list of span stations.")
        xyz = np.stack([profile.surface(k)(u[None, :], s[:, None]) for k in SIDES])
        name, blade, frame = source_row.name, profile.name, "source"
        station_name = "section_center_distance"
        chord_name = "source_side_arc"
    else:
        if body is not None:
            raise SettingsError("Use source sampling to select a separate body.")
        xyz = model.xyz(row, span=s, chord=u)
        name, blade, frame = model.row(row).row_id, model.row(row).blade_family, "trimmed"
        station_name = "physical_span"
        chord_name = "material_chord"
    info = describe(model)
    meta = dict(
        name=model.name,
        row=name,
        body=blade,
        frame=frame,
        unit="m",
        axis="+Z",
        sides=SIDES,
        axes=["side", "span", "chord", "xyz"],
        shape=list(xyz.shape),
        span_parameter=station_name,
        chord_parameter=chord_name,
        sha256=info["sha256"],
        publish=info["publish"],
        confidential=info["confidential"],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("wb" if overwrite else "xb") as file:
            np.savez_compressed(
                file,
                xyz_m=xyz,
                span=s,
                chord=u,
                sides=np.asarray(SIDES),
                metadata=json_record("sample", **meta),
            )
    except FileExistsError as exc:
        raise ExportError(f"{path} already exists. Use --overwrite to replace it.") from exc
    return dict(**meta, output=str(path))
