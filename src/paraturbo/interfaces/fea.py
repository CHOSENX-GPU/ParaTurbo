# SPDX-License-Identifier: MIT
"""Lightweight external FEA exchange adapter (no structural solver included)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from paraturbo.errors import SettingsError
from paraturbo.interfaces.adjoint import _digest


@dataclass(frozen=True)
class FEAMeshSurface:
    """Labeled SI blade surface nodes and quad elements for structural exchange."""

    nodes_xyz: np.ndarray
    elements: np.ndarray
    node_sets: dict[str, np.ndarray]
    nodal_area_m2: np.ndarray
    nodal_normal: np.ndarray


def build_fea_surface(xyz: np.ndarray) -> FEAMeshSurface:
    """Build a labeled quad shell surface from a ``(n_span, 2, n_chord, 3)`` grid."""
    grid = np.asarray(xyz, dtype=float)
    if grid.ndim != 4 or grid.shape[1] != 2 or grid.shape[-1] != 3:
        raise SettingsError("Expected blade grid shaped (span, 2, chord, 3).")
    ns, _, nc, _ = grid.shape
    nodes = grid.reshape(-1, 3)
    ids = np.arange(ns * 2 * nc).reshape(ns, 2, nc)
    quads = []
    areas = np.zeros(len(nodes))
    normals = np.zeros_like(nodes)
    for side in (0, 1):
        sign = 1.0 if side == 0 else -1.0
        for i in range(ns - 1):
            for j in range(nc - 1):
                n0, n1, n2, n3 = (
                    ids[i, side, j],
                    ids[i + 1, side, j],
                    ids[i + 1, side, j + 1],
                    ids[i, side, j + 1],
                )
                quads.append([n0, n1, n2, n3])
                vec = 0.5 * np.cross(nodes[n2] - nodes[n0], nodes[n3] - nodes[n1]) * sign
                a = float(np.linalg.norm(vec))
                for nid in (n0, n1, n2, n3):
                    areas[nid] += 0.25 * a
                    normals[nid] += 0.25 * vec
    mags = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, mags, out=np.zeros_like(normals), where=mags > 0.0)
    node_sets = {
        "ROOT_FIX": np.unique(ids[0].ravel()),
        "TIP_FREE": np.unique(ids[-1].ravel()),
        "PRESSURE_SIDE": np.unique(ids[:, 0, :].ravel()),
        "SUCTION_SIDE": np.unique(ids[:, 1, :].ravel()),
        "LEADING_EDGE": np.unique(ids[:, :, 0].ravel()),
        "TRAILING_EDGE": np.unique(ids[:, :, -1].ravel()),
    }
    return FEAMeshSurface(
        nodes_xyz=nodes,
        elements=np.asarray(quads, dtype=np.int64),
        node_sets=node_sets,
        nodal_area_m2=areas,
        nodal_normal=normals,
    )


def export_fea_exchange(
    surface,
    directory: str | Path,
    *,
    pressure_pa: np.ndarray | None = None,
    write_inp: bool = True,
) -> Path:
    """Export SI surface mesh, boundary sets, pressure loads and optional CalculiX .inp."""
    xyz = surface.xyz if hasattr(surface, "xyz") else np.asarray(surface, dtype=float)
    mesh = build_fea_surface(xyz)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "nodes_xyz.npy", mesh.nodes_xyz, allow_pickle=False)
    np.save(root / "elements.npy", mesh.elements, allow_pickle=False)
    forces = None
    if pressure_pa is not None:
        p = np.asarray(pressure_pa, dtype=float).ravel()
        if p.shape != (len(mesh.nodes_xyz),):
            raise SettingsError("pressure_pa must supply one value per surface node.")
        # Pressure acts inward along -normal.
        forces = -p[:, None] * mesh.nodal_area_m2[:, None] * mesh.nodal_normal
        np.save(root / "nodal_forces_n.npy", forces, allow_pickle=False)

    meta = {
        "schema": "paraturbo.fea/1",
        "length_unit": "m",
        "force_unit": "N",
        "node_count": len(mesh.nodes_xyz),
        "element_count": len(mesh.elements),
        "grid_shape": list(xyz.shape),
        "nodes_sha256": _digest(mesh.nodes_xyz),
        "node_sets": {k: v.tolist() for k, v in mesh.node_sets.items()},
        "has_forces": forces is not None,
        "publish": False,
        "confidential": True,
    }
    (root / "fea_request.json").write_text(json.dumps(meta, indent=2), encoding="utf8")

    if write_inp:
        lines = ["** ParaTurbo SI CalculiX/Abaqus surface deck (m, N)", "*NODE"]
        for i, (x, y, z) in enumerate(mesh.nodes_xyz, start=1):
            lines.append(f"{i}, {x:.12g}, {y:.12g}, {z:.12g}")
        lines.append("*ELEMENT, TYPE=S4, ELSET=BLADE_SURF")
        for i, (a, b, c, d) in enumerate(mesh.elements, start=1):
            lines.append(f"{i}, {a + 1}, {b + 1}, {c + 1}, {d + 1}")
        for name, nids in mesh.node_sets.items():
            lines.append(f"*NSET, NSET={name}")
            vals = [str(int(k) + 1) for k in nids]
            for s in range(0, len(vals), 12):
                lines.append(", ".join(vals[s : s + 12]))
        (root / "blade_surface.inp").write_text("\n".join(lines) + "\n", encoding="ascii")
    return root


def import_fea_displacement(surface, directory: str | Path) -> tuple[np.ndarray, dict]:
    """Read and validate structural nodal displacements [m] matching the request."""
    root = Path(directory)
    meta = json.loads((root / "fea_request.json").read_text(encoding="utf8"))
    xyz = surface.xyz if hasattr(surface, "xyz") else np.asarray(surface, dtype=float)
    if meta.get("nodes_sha256") != _digest(xyz.reshape(-1, 3)):
        raise SettingsError("FEA displacement metadata does not match this blade geometry.")
    disp = np.load(root / "displacement_m.npy", allow_pickle=False)
    if disp.shape != (xyz.size // 3, 3) or not np.isfinite(disp).all():
        raise SettingsError("Invalid finite nodal displacement array.")
    return disp.reshape(xyz.shape), meta


def pullback_fea_sensitivity(surface, nodal_dJ_dxyz: np.ndarray) -> np.ndarray:
    """Pull structural objective sensitivities [per m] back to design variables."""
    g = np.asarray(nodal_dJ_dxyz, dtype=float)
    if g.shape != surface.xyz.shape:
        if g.shape == (surface.xyz.size // 3, 3):
            g = g.reshape(surface.xyz.shape)
        else:
            raise SettingsError("Sensitivity array shape does not match surface grid.")
    return surface.vjp(g)
