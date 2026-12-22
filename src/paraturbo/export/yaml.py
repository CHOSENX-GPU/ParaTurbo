# SPDX-License-Identifier: MIT
"""Write fitted machine snapshots and portable TurboGeom manifests."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import yaml

from paraturbo.errors import ExportError, SettingsError
from paraturbo.export.geomturbo import _sample_row, _sampling_settings
from paraturbo.geometry.model import AxialMachine


def _write_turbogeom(
    machine: AxialMachine, path: Path, sections: int | None, points: int | None, units: str
) -> None:
    scale = _sampling_settings(sections, points, units)
    if not machine.rows:
        raise ExportError("Supply a machine with at least one blade row.")
    samples = [_sample_row(machine, row, sections, points) for row in machine.rows]
    folder = Path(mkdtemp(prefix=f"{path.stem}-sections-", dir=path.parent))

    def write_csv(name: str, values: np.ndarray, header: str) -> str:
        target = folder / f"{name}.csv"
        np.savetxt(target, values / scale, fmt="%.17g", delimiter=",", header=header, comments="")
        return target.relative_to(path.parent).as_posix()

    data = {
        "turbogeom": 1,
        "name": machine.name,
        "units": units,
        "endwalls": {
            name: [{"file": write_csv(name, wall.points, "z,r"), "interpolation": "polyline"}]
            for name, wall in machine.walls.items()
        },
        "rows": [],
    }
    for i, (row, skin) in enumerate(zip(machine.rows, samples, strict=True), 1):
        record = {
            "name": row.name,
            "blade_count": int(row.blade_count),
            "rpm": row.require_rpm(),
            "row_id": row.row_id,
            "role": row.role,
            "blade_family": row.blade_family,
            "periodicity": int(row.periodicity),
            "phase_rad": float(row.phase_rad),
        }
        if row.suction_side_override is not None:
            record["suction_side_override"] = int(row.suction_side_override)
        for name, gap in (("tip_gap", row.tip_gap_m), ("hub_gap", row.hub_gap_m)):
            record[name] = None if gap is None else {
                edge: float(width / scale) for edge, width in zip(("le", "te"), gap, strict=True)
            }
        records = [
            {
                side: write_csv(f"row{i}_s{j:02d}_{side}", xyz[j - 1], "x,y,z")
                for side, xyz in skin.items()
            }
            for j in range(1, len(skin["pressure"]) + 1)
        ]
        record["blades"] = [
            {
                "name": "Main Blade",
                "kind": "main",
                "le_treatment": "as_given",
                "te_treatment": "as_given",
                "te_type": row.te_type,
                "sections": records,
            }
        ]
        data["rows"].append(record)
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(data, stream, sort_keys=False, allow_unicode=True)


def write_yaml(
    machine: AxialMachine,
    path: str | os.PathLike,
    *,
    format: str = "paraturbo",
    sections: int | None = None,
    points: int | None = None,
    units: str = "m",
) -> Path:
    """Write a fitted machine in ParaTurbo or TurboGeom YAML format.

    Parameters
    ----------
    machine : Machine
        Current fitted geometry in metres.
    path : str or os.PathLike
        UTF-8 YAML output path. Parent directories are created.
    format : {"paraturbo", "turbogeom"}, optional
        A self-contained fitted snapshot, or a manifest with adjacent section and
        endwall CSV files. Keep the CSV directory with the TurboGeom manifest.
    sections, points : int, optional
        TurboGeom section count (including two sections outside the endwalls) and
        chord points per side. Defaults match :func:`write_geomturbo`.
        A ParaTurbo snapshot uses the original fitted axes and displacement layers.
    units : {"m", "mm", "cm", "in"}, optional
        TurboGeom lengths and clearances use these units. ParaTurbo snapshots use metres.

    Returns
    -------
    pathlib.Path
        The written YAML file.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> import paraturbo as pt
    >>> with TemporaryDirectory() as folder:
    ...     path = write_yaml(pt.load_case("rotor37"), Path(folder) / "r37.yaml")
    ...     pt.load(path).rows[0].tip_gap_m
    (0.00036, 0.00036)
    """
    if format not in ("paraturbo", "turbogeom"):
        raise SettingsError("Choose YAML format 'paraturbo' or 'turbogeom'.")
    if format == "paraturbo" and (units != "m" or sections is not None or points is not None):
        raise SettingsError("Use units='m' and omit sampling counts for a ParaTurbo snapshot.")
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if format == "paraturbo":
            machine.to_yaml(path)
        else:
            _write_turbogeom(machine, path, sections, points, units)
    except (OSError, yaml.YAMLError) as exc:
        raise ExportError(f"Cannot write {path}. Check the YAML destination and geometry.") from exc
    return path
