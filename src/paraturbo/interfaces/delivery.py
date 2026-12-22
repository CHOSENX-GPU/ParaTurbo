# SPDX-License-Identifier: MIT
"""Validate geometry and deliver solver inputs with actual-file readback."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Literal
from uuid import uuid4

import numpy as np
from scipy.interpolate import CubicSpline

from paraturbo import fields, grid
from paraturbo.design.checks import CheckReport, check
from paraturbo.errors import ExportError, ParaTurboError, SettingsError
from paraturbo.export import write_cturbobfm, write_geomturbo
from paraturbo.export.cturbobfm import COLUMNS, cturbobfm_columns
from paraturbo.export.geomturbo import _sample_row
from paraturbo.geometry._cuts import SIDES, span_cut
from paraturbo.geometry.meridional import _domain
from paraturbo.geometry.model import AxialMachine, sample_wall
from paraturbo.geometry.readers.geomturbo import read_case

_WALL_TOL_M = 1e-8
_NORMAL_TOL = 1e-12


@dataclass(frozen=True)
class DomainContract:
    """Required axial coverage of every streamwise line, in metres along +Z.

    Examples
    --------
    >>> DomainContract(-0.2, 0.35).tolerance_m
    1e-06
    """

    z_inlet_m: float
    z_outlet_m: float
    name: str = "custom"
    tolerance_m: float = 1e-6

    def __post_init__(self) -> None:
        """Validate and normalize the axial contract in metres."""
        values = (self.z_inlet_m, self.z_outlet_m, self.tolerance_m)
        if (not all(isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(v)
                    for v in values)
                or self.z_inlet_m >= self.z_outlet_m or self.tolerance_m < 0):
            raise SettingsError(
                "Supply increasing finite axial limits and a nonnegative tolerance."
            )
        if not isinstance(self.name, str) or not self.name.strip():
            raise SettingsError("Supply a nonempty domain contract name.")
        for name in ("z_inlet_m", "z_outlet_m", "tolerance_m"):
            object.__setattr__(self, name, float(getattr(self, name)))


@dataclass(frozen=True)
class ExportReport:
    """Published artifact paths, SHA-256 by filename and verification evidence.

    Geometric lengths in diagnostics are in SI unless a key specifies another unit.

    Examples
    --------
    >>> ExportReport("TurboBFM", (), {}, (), {}, False).readback_verified
    False
    """

    target: str
    files: tuple[Path, ...]
    sha256: Mapping[str, str]
    geometry: tuple[CheckReport, ...]
    diagnostics: Mapping[str, object]
    readback_verified: bool


def _validate_machine(machine):
    if not isinstance(machine, AxialMachine) or not machine.rows:
        raise ExportError("Supply a Machine with at least one fitted blade row.")


def _geometry(machine):
    reports = []
    for i, row in enumerate(machine.rows):
        try:
            report = check(machine, i)
        except ParaTurboError as exc:
            raise ExportError(f"{row.name}: geometry check could not run. {exc}") from exc
        if not report.valid:
            errors = {issue.code: issue.remedy for issue in report.issues
                      if issue.severity == "error"}
            details = "; ".join(f"{code}: {remedy}" for code, remedy in errors.items())
            raise ExportError(f"{row.name}: failed geometry checks {report.failed}. {details}")
        reports.append(report)
    return tuple(reports)


def _wall_domain(machine):
    return (max(w.points[0, 0] for w in machine.walls.values()),
            min(w.points[-1, 0] for w in machine.walls.values()))


def _coverage(bounds, domain, subject):
    inlet, outlet = map(float, bounds)
    result = {"z_inlet_m": inlet, "z_outlet_m": outlet}
    if domain is not None:
        upstream = float(max(0., inlet - domain.z_inlet_m))
        downstream = float(max(0., domain.z_outlet_m - outlet))
        result.update(upstream_deficit_mm=1e3 * upstream, downstream_deficit_mm=1e3 * downstream)
        if max(upstream, downstream) > domain.tolerance_m:
            raise ExportError(
                f"{domain.name}: {subject} has {1e3 * upstream:.4f} mm upstream deficit and "
                f"{1e3 * downstream:.4f} mm downstream deficit. Available [{inlet:.16g}, "
                f"{outlet:.16g}] m, required [{domain.z_inlet_m:.16g}, {domain.z_outlet_m:.16g}] m."
            )
    return result


def _mesh_coordinates(machine, mesh):
    if not isinstance(mesh, grid.MeridionalMesh):
        raise ExportError("Supply a single-block MeridionalMesh in +Z axial and +X radial.")
    try:
        z, r = np.asarray(mesh.z, dtype=float), np.asarray(mesh.r, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ExportError("Use numeric meridional mesh coordinates in metres.") from exc
    if (z.ndim != 2 or z.shape != r.shape or min(z.shape) < 2
            or not np.isfinite(z).all() or not np.isfinite(r).all() or np.any(r < 0)
            or np.any(np.diff(z, axis=0) <= 0)):
        raise ExportError("Use finite meridional mesh coordinates increasing along +Z with r >= 0.")
    lo, hi = _wall_domain(machine)
    if z.min() < lo - _WALL_TOL_M or z.max() > hi + _WALL_TOL_M:
        raise ExportError("Keep the meridional mesh inside the common axial endwall coverage.")
    hub, tip = (wall(np.clip(z, *wall.points[[0, -1], 0]))
                for wall in (machine.hub, machine.shroud))
    if (np.any(r < hub - _WALL_TOL_M) or np.any(r > tip + _WALL_TOL_M)
            or np.max(abs(r[:, 0] - hub[:, 0])) > _WALL_TOL_M
            or np.max(abs(r[:, -1] - tip[:, -1])) > _WALL_TOL_M):
        raise ExportError("Align the meridional mesh boundaries with the machine hub and shroud.")
    with np.errstate(invalid="ignore", divide="ignore"):
        quality = grid.s2m_quality(mesh)
    if not np.isfinite(quality.min_scaled_jacobian) or quality.min_scaled_jacobian <= 0:
        raise ExportError("Repair folded or collapsed meridional cells before export.")
    return z, quality


def _hash_arrays(arrays):
    digest = hashlib.sha256()
    for values in arrays:
        values = np.asarray(values, dtype="<f8")
        digest.update(np.asarray((values.ndim, *values.shape), dtype="<i8").tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _source(machine):
    metadata = {key: machine.metadata[key] for key in (
        "machine_type", "kind", "units", "turbogeom", "description",
    ) if key in machine.metadata and isinstance(machine.metadata[key], (str, int, float, bool))}
    return {
        "name": machine.name,
        "metadata": metadata,
        "endwall_sha256": {name: _hash_arrays((wall.points,))
                           for name, wall in machine.walls.items()},
        "input_sections_sha256": [
            _hash_arrays(points for side in SIDES for points in sections.get(side, ()))
            if sections else None for sections in machine._input_sections
        ],
        "fitted_geometry_sha256": hashlib.sha256(json.dumps(
            machine.to_dict()["rows"], sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest(),
    }


def _row_evidence(machine, orientation):
    evidence = []
    for row in machine.rows:
        rpm = row.require_rpm()
        if not np.isfinite(rpm) or (row.role == "stator" and rpm != 0):
            raise ExportError(f"{row.name}: verify signed RPM and the declared rotor/stator role.")
        if orientation == "positive_theta":
            sign = 1
        else:
            # Label evidence identifies the azimuth of the named suction side.
            # The explicit override can resolve a known source convention.
            suction = row.suction_side_override or row.label_side
            sign = suction * (-1 if orientation == "ss_to_ps" else 1)
        warnings = row.orientation_warnings(
            compressor="turbine" not in str(machine.metadata.get(
                "machine_type", machine.metadata.get("kind", "compressor"),
            )).lower(),
        )
        if row.label_side != row.geometric_side:
            warnings += ("Named-side ordering differs from the geometric camber sign.",)
        evidence.append({
            "name": row.name, "row_id": row.row_id, "rpm": rpm, "rotation": row.rotation,
            "role": row.role, "label_side": row.label_side, "geometric_side": row.geometric_side,
            "orientation_confidence_rad": row.orientation_confidence,
            "side_override": row.suction_side_override, "normal_sign": sign,
            "resolved_suction_side": row.suction_side_override or row.label_side,
            "orientation_warnings": warnings,
            "families": [{"name": f.name, "blade_count": int(f.blade_count)}
                         for f in row.blade_families],
        })
    return evidence


def _edge_reconstruction(chart):
    rebuilt = fields.reconstruct_edge_normals(chart)
    changed = np.any(rebuilt != chart.normal, axis=-1)
    half = np.arange(chart.normal.shape[1]) < chart.normal.shape[1] / 2
    return {"leading": int(changed[:, half].sum()), "trailing": int(changed[:, ~half].sum())}


def _clearance_diagnostics(sampled):
    gap = sampled.clearance_present & ~sampled.blade_present
    result = {"gap_nodes": int(gap.sum()), "bladeless_nodes": int((~sampled.blade_present).sum())}
    for axis, label in enumerate(("streamwise", "spanwise")):
        a, b = np.moveaxis(gap, axis, 0)[:-1], np.moveaxis(gap, axis, 0)[1:]
        metal = np.moveaxis(sampled.blade_present, axis, 0)
        interface = (a & metal[1:]) | (b & metal[:-1])
        jump = np.moveaxis(abs(np.diff(sampled.blockage_factor, axis=axis)), axis, 0)[interface]
        distance = np.hypot(np.diff(sampled.z, axis=axis), np.diff(sampled.r, axis=axis))
        distance = np.moveaxis(distance, axis, 0)[interface]
        result[label] = {
            "interface_edges": int(interface.sum()),
            "max_blockage_jump": float(jump.max(initial=0.)),
            "max_blockage_gradient_per_m": float((jump / distance).max(initial=0.)),
        }
    return result


def _read_grid(path, sampled, theta):
    ni, nj = sampled.z.shape
    nk = len(theta)
    expected = (f"NI={ni}", f"NJ={nj}", f"NK={nk}", ",".join(("x", "y", "z", *COLUMNS)))
    try:
        with path.open(encoding="ascii") as stream:
            header = tuple(stream.readline().rstrip("\r\n") for _ in expected)
            if header != expected:
                raise ExportError("GRID_FILE readback has incorrect dimensions or column order.")
            data = np.loadtxt(stream, delimiter=",", ndmin=2)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ExportError(f"Cannot read the written GRID_FILE: {exc}") from exc
    if data.shape != (ni * nj * nk, len(COLUMNS) + 3) or not np.isfinite(data).all():
        raise ExportError("GRID_FILE readback has a wrong node count or non-finite columns.")
    data = data.reshape(ni, nj, nk, -1)
    xyz = (sampled.z[..., None], sampled.r[..., None] * np.cos(theta),
           sampled.r[..., None] * np.sin(theta))
    coord_error = max(float(abs(data[..., i] - values).max()) for i, values in enumerate(xyz))
    columns = cturbobfm_columns(sampled)
    column_error = max(float(abs(data[..., i] - columns[key][..., None]).max())
                       for i, key in enumerate(COLUMNS, 3))
    if coord_error > _NORMAL_TOL or column_error != 0:
        raise ExportError("GRID_FILE readback changed the mapped coordinates or field columns.")
    present = data[..., 3 + COLUMNS.index("bladePresent")] == 1
    normals = data[..., 4:7]
    normal_error = float(abs(np.linalg.norm(normals[present], axis=-1) - 1).max(initial=0.))
    if (normal_error > _NORMAL_TOL or np.any(normals[~present] != 0)
            or np.any(data[..., 3][~present] != 1)):
        raise ExportError("GRID_FILE normals or bladeless values violate the BFM support contract.")
    return {
        "NI": ni, "NJ": nj, "NK": nk, "nodes": ni * nj * nk,
        "coordinate_max_error_m": coord_error, "column_max_error": column_error,
        "unit_normal_max_deviation": normal_error, "blade_nodes": int(present.sum()),
        "bladeless_nodes": int((~present).sum()),
    }


def _destination(paths, overwrite):
    if type(overwrite) is not bool:
        raise SettingsError("Set overwrite=True or overwrite=False.")
    for path in paths:
        if path.is_symlink() or (path.exists() and (not overwrite or not path.is_file())):
            raise ExportError(f"Output {path.name} already exists. Choose a new destination "
                              "or set overwrite=True for a regular file.")


def _publish(staged, paths, overwrite):
    # Publish only after readback. Hard links give an atomic no-clobber create
    # in the default mode; back up replaced files until the set is complete.
    lock = paths[0].parent / ".paraturbo-publish"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ExportError(
            "Another export is publishing to this directory. Retry after it ends."
        ) from exc
    written, backups = [], {}
    try:
        _destination(paths, overwrite)
        for source, path in zip(staged, paths, strict=True):
            if overwrite and path.exists():
                backup = source.with_name(source.name + ".backup")
                os.link(path, backup)
                backups[path] = backup
                os.replace(source, path)
            else:
                os.link(source, path)
            written.append(path)
    except OSError as exc:
        for path in reversed(written):
            if path in backups:
                os.replace(backups[path], path)
            else:
                path.unlink()
        raise ExportError(f"Cannot publish verified output files: {exc}") from exc
    finally:
        lock.rmdir()


@contextmanager
def _staging(directory, names):
    directory.mkdir(parents=True, exist_ok=True)
    folder = directory / f".paraturbo-{uuid4().hex}"
    folder.mkdir()
    staged = tuple(folder / name for name in names)
    try:
        yield staged
    finally:
        for file in staged:
            file.unlink(missing_ok=True)
            file.with_name(file.name + ".backup").unlink(missing_ok=True)
        folder.rmdir()


def _report(target, paths, staged, reports, diagnostics, overwrite):
    hashes = {path.name: hashlib.sha256(file.read_bytes()).hexdigest()
              for path, file in zip(paths, staged, strict=True)}
    _publish(staged, paths, overwrite)
    return ExportReport(
        target, paths, MappingProxyType(hashes), reports, MappingProxyType(diagnostics), True,
    )


def export_turbobfm(
    machine: AxialMachine,
    directory: str | os.PathLike,
    *,
    mesh: grid.MeridionalMesh | None = None,
    domain: DomainContract | None = None,
    normal_orientation: Literal["positive_theta", "ss_to_ps", "ps_to_ss"] = "positive_theta",
    topology: Literal["axisymmetric", "periodic"] = "axisymmetric",
    pitch_nodes: int = 2,
    sector_angle_rad: float | None = None,
    overwrite: bool = False,
) -> ExportReport:
    """Export a CTurboBFM GRID_FILE and diagnostics.json after readback.

    The S2m mesh is generated when omitted. Domain limits are in machine +Z
    metres. Periodic angles are in radians. Normal orientation applies to
    all active nodes of each row, including its secondary families.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> from paraturbo.cases import load
    >>> with TemporaryDirectory() as folder:
    ...     export_turbobfm(load("rotor67"), folder).readback_verified
    True
    """
    _validate_machine(machine)
    if domain is not None and not isinstance(domain, DomainContract):
        raise SettingsError("Supply a DomainContract with axial limits in metres.")
    if normal_orientation not in ("positive_theta", "ss_to_ps", "ps_to_ss"):
        raise SettingsError("Choose positive_theta, ss_to_ps or ps_to_ss normal orientation.")
    directory = Path(directory)
    paths = (directory / "GRID_FILE", directory / "diagnostics.json")
    _destination(paths, overwrite)
    try:
        coverage = {"contract": asdict(domain) if domain is not None else None,
                    "endwalls": _coverage(_wall_domain(machine), domain, "machine endwalls"),
                    "machine": _coverage(_domain(machine), domain, "machine domain")}
        reports = _geometry(machine)
        evidence = _row_evidence(machine, normal_orientation)
        generated = mesh is None
        if generated:
            closed_edge = any(
                gap is not None and min(gap) == 0 < max(gap)
                for row in machine.rows for gap in (row.hub_gap_m, row.tip_gap_m)
            )
            mesh = grid.s2m(machine, gap_cells=0 if closed_edge else 3)
        z, quality = _mesh_coordinates(machine, mesh)
        coverage["mesh"] = _coverage((z[0].max(), z[-1].min()), domain, "mesh")
        charts = {i: fields.family_blade_fields(machine, i) for i in range(len(machine.rows))}
        sampled = fields.sample_on_mesh(machine, charts, mesh)
        for i, data in enumerate(evidence):
            use = sampled.row_index == i
            if not use.any():
                raise ExportError(f"{data['name']}: the mesh has no nodes in the blade support.")
            for family, chart in zip(data["families"], charts[i], strict=True):
                if (z[0].max() > chart.z.min() + _WALL_TOL_M
                        or z[-1].min() < chart.z.max() - _WALL_TOL_M):
                    raise ExportError(f"{data['name']}/{family['name']}: extend the mesh through "
                                      "the full axial extent of the metal.")
                family["edge_normal_reconstruction"] = _edge_reconstruction(chart)
            if np.any(sampled.rpm[use] != data["rpm"]) or np.any(sampled.normal[use, 1] <= 0):
                raise ExportError(f"{data['name']}: sampled RPM or +theta normal sign is invalid.")
            sampled.normal[use] *= data["normal_sign"]
            data.update(b_min=float(sampled.blockage_factor[use].min()),
                        b_max=float(sampled.blockage_factor[use].max()), nodes=int(use.sum()),
                        unit_normal_max_deviation=float(
                            abs(np.linalg.norm(sampled.normal[use], axis=-1) - 1).max(),
                        ))
        diagnostics = {
            "source": _source(machine),
            "coordinate_mapping": {"machine_axial": "+Z", "machine_radial_at_theta_zero": "+X",
                                   "cturbobfm_xyz": ["z", "r*cos(theta)", "r*sin(theta)"],
                                   "normal_columns": ["axial", "radial", "tangential"]},
            "normal_orientation": normal_orientation, "topology": topology, "rows": evidence,
            "b_min": float(sampled.blockage_factor.min()),
            "b_max": float(sampled.blockage_factor.max()),
            "clearance": _clearance_diagnostics(sampled), "domain_coverage": coverage,
            "mesh": {"generated": generated, **asdict(quality)},
        }
        with _staging(directory, tuple(path.name for path in paths)) as staged:
            write_cturbobfm(staged[0], sampled, topology=topology, pitch_nodes=pitch_nodes,
                            sector_angle_rad=sector_angle_rad)
            theta = (np.zeros(1) if topology == "axisymmetric"
                     else np.linspace(0, sector_angle_rad, pitch_nodes))
            diagnostics["readback"] = _read_grid(staged[0], sampled, theta)
            diagnostics["unit_normal_max_deviation"] = diagnostics["readback"][
                "unit_normal_max_deviation"
            ]
            diagnostics["grid_file_sha256"] = hashlib.sha256(staged[0].read_bytes()).hexdigest()
            staged[1].write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n",
                                 encoding="utf-8")
            return _report("TurboBFM", paths, staged, reports, diagnostics, overwrite)
    except (ParaTurboError, OSError) as exc:
        if isinstance(exc, ExportError):
            raise
        raise ExportError(f"Cannot export TurboBFM geometry. {exc}") from exc


def _physical_side(row, side, eta, u):
    xyz = span_cut(row, side, u, eta)[0]
    sections = []
    for section in xyz:
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(section, axis=0), axis=-1))]
        keep = np.r_[True, np.diff(distance) > 0]
        if np.count_nonzero(keep) < 2:
            raise ExportError(f"{row.name}: a geomTurbo readback section has zero side length.")
        sections.append(CubicSpline(distance[keep], section[keep])(distance[-1] * u))
    return np.stack(sections)


def _read_geomturbo(path, machine, sections, points):
    restored = read_case(path)
    if len(restored.rows) != len(machine.rows) or any(
        not np.array_equal(
            restored.walls[name].points, sample_wall(wall.export_points, linear=True)
        )
        for name, wall in machine.walls.items()
    ):
        raise ExportError("geomTurbo readback changed the row count or physical endwalls.")
    eta = np.linspace(0, 1, 21)[:, None]
    u = .5 * (1 - np.cos(np.linspace(0, np.pi, 501)))
    metrics = []
    for i, (original, loaded) in enumerate(zip(machine.rows, restored.rows, strict=True)):
        for key in ("name", "blade_count", "rpm", "te_type", "tip_gap_m", "hub_gap_m"):
            if getattr(loaded, key) != getattr(original, key):
                raise ExportError(f"{original.name}: geomTurbo readback changed {key}.")
        expected = _sample_row(machine, original, sections, points)
        actual = {side: np.asarray(xyz) for side, xyz in restored.source_sections(i).items()}
        if any(actual[side].shape != expected[side].shape for side in SIDES):
            raise ExportError(f"{original.name}: geomTurbo readback changed the sectional counts.")
        raw_error = max(
            float(np.linalg.norm(actual[s] - expected[s], axis=-1).max()) for s in SIDES
        )
        if raw_error > 1e-12:
            raise ExportError(f"{original.name}: geomTurbo sectional coordinates failed readback.")
        # Reader arc-length parameterization can change material chord labels.
        # Compare the same fraction of each physical side trace after trimming.
        a, b = [np.stack([_physical_side(row, side, eta, u) for side in SIDES])
                for row in (original, loaded)]
        error = np.linalg.norm(a - b, axis=-1)
        chord = np.linalg.norm(a[:, :, -1] - a[:, :, 0], axis=-1).min()
        tolerance = min(1e-4, 0.005 * chord)
        if error.max() > tolerance:
            raise ExportError(f"{original.name}: fitted geomTurbo readback differs by "
                              f"{error.max():.6g} m (limit {tolerance:.6g} m). Increase sections "
                              "or points.")
        metrics.append({
            "name": original.name, "blade_count": original.blade_count, "rpm": original.rpm,
            "hub_gap_m": original.hub_gap_m, "tip_gap_m": original.tip_gap_m,
            "sectional_xyz_max_error_m": raw_error,
            "fitted_surface_max_error_m": float(error.max()),
            "fitted_surface_rms_error_m": float(np.sqrt(np.mean(error**2))),
            "le_max_error_m": float(error[..., 0].max()),
            "te_max_error_m": float(error[..., -1].max()),
            "fitted_tolerance_m": float(tolerance),
        })
    return restored, {"row_count": len(metrics), "rows": metrics}


def export_turboautomesh(
    machine: AxialMachine,
    path: str | os.PathLike,
    *,
    sections: int | None = None,
    points: int | None = None,
    check_flow_path: bool = False,
    overwrite: bool = False,
) -> ExportReport:
    """Write and verify Cartesian SECTIONAL geomTurbo geometry (metres).

    Each geomTurbo row represents one blade family. Optional flow-path
    checking uses the actual readback geometry and the lazy grid adapter.
    Fitted surface parity uses physical arc-length stations and an error
    limit of 0.1 mm or 0.5% of the shortest section chord, whichever is less.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> from paraturbo.cases import load
    >>> with TemporaryDirectory() as folder:
    ...     report = export_turboautomesh(load("rotor67"), Path(folder) / "rotor.geomTurbo")
    ...     report.readback_verified
    True
    """
    _validate_machine(machine)
    for row in machine.rows:
        if row.splitters:
            names = ", ".join(family.name for family in row.blade_families)
            raise ExportError(f"{row.name}: geomTurbo supports one blade family per row. "
                              f"Found {names}. Export YAML to retain all families.")
    path = Path(path)
    paths = (path,)
    _destination(paths, overwrite)
    if type(check_flow_path) is not bool:
        raise SettingsError("Set check_flow_path=True or check_flow_path=False.")
    try:
        _coverage(_wall_domain(machine), DomainContract(*_domain(machine)), "machine endwalls")
        reports = _geometry(machine)
        # The writer checks axial coverage of both physical extension sections.
        diagnostics = {"source": _source(machine), "endwalls_axial_m": _wall_domain(machine)}
        with _staging(path.parent, ("machine.geomTurbo",)) as (staged,):
            write_geomturbo(machine, staged, sections=sections, points=points)
            restored, diagnostics["readback"] = _read_geomturbo(staged, machine, sections, points)
            if check_flow_path:
                status = {"status": "passed"}
                try:
                    grid.flow_path_tam(restored)
                except Exception as exc:
                    cause = exc.__cause__ or exc
                    unavailable = isinstance(cause, ModuleNotFoundError) and (
                        cause.name == "turboautomesh"
                    )
                    status = {"status": "unavailable" if unavailable else "failed",
                              "details": str(exc)}
                diagnostics["flow_path_tam"] = status
            return _report("TurboAutoMesh", paths, (staged,), reports, diagnostics, overwrite)
    except (ParaTurboError, OSError) as exc:
        if isinstance(exc, ExportError):
            raise
        raise ExportError(f"Cannot export TurboAutoMesh geometry. {exc}") from exc
