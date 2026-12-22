# SPDX-License-Identifier: MIT
"""Exchange solver coordinates and return wall derivatives in design order."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator
from scipy.spatial import cKDTree

from paraturbo.errors import SettingsError


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def pullback(surface, load):
    """Contract objective derivatives per metre at matching XYZ samples."""
    return surface.vjp(load)


def _exchange(surface, transfer):
    xyz = surface.xyz
    if transfer is None:
        return (
            xyz,
            None,
            dict(
                schema="paraturbo.cfd/1",
                axes=["span", "side", "chord", "xyz"],
                sides=["pressure", "suction"],
            ),
        )
    # A fixed interpolation has one scalar weight per node pair. The same
    # map acts on each Cartesian component, with translation preserved.
    W = csr_matrix(transfer, copy=True)
    if W.dtype.kind not in "fiu" or not W.shape[0] or W.shape[1] != xyz.size // 3:
        raise ValueError("Expected a real (solver nodes, physical nodes) matrix.")
    W = W.astype(float)
    W.sum_duplicates()
    W.eliminate_zeros()
    W.sort_indices()
    if not np.allclose(W.sum(axis=1), 1, rtol=0, atol=1e-12):
        raise ValueError("Interpolation rows must preserve translations.")
    meta = dict(
        schema="paraturbo.cfd/2",
        axes=["node", "xyz"],
        source_sha256=_digest(xyz),
        source_shape=list(xyz.shape),
        transfer_sha256=[_digest(a) for a in (W.indptr, W.indices, W.data)],
    )
    return W @ xyz.reshape(-1, 3), W, meta


def _metadata(xyz, layout):
    return dict(**layout, sample_sha256=_digest(xyz), shape=list(xyz.shape), length="m")


def request(surface, directory, *, transfer=None):
    """Write a solver grid in metres. Optionally map nodes with a fixed sparse matrix."""
    xyz, _, layout = _exchange(surface, transfer)
    meta = dict(**_metadata(xyz, layout), publish=False, confidential=True)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    np.save(root / "xyz.npy", xyz, allow_pickle=False)
    (root / "request.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return root


def response(surface, directory, *, transfer=None):
    """Validate the solver layout, then apply the transfer and geometry transposes."""
    root = Path(directory)
    data = json.loads((root / "response.json").read_text(encoding="utf8"))
    xyz, W, layout = _exchange(surface, transfer)
    expected = _metadata(xyz, layout)
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("Response geometry, units or layout mismatch.")
    value = float(data["value"])
    if not np.isfinite(value):
        raise ValueError("Nonfinite external objective.")
    load = np.load(root / "dJ_dxyz.npy", allow_pickle=False)
    if load.shape != xyz.shape or load.dtype.kind not in "fiu" or not np.isfinite(load).all():
        raise ValueError("Supply finite XYZ derivatives on the requested solver grid.")
    if W is not None:
        load = (W.T @ load).reshape(surface.xyz.shape)
    return value, surface.vjp(load)


def external(run, *, transfer=None, directory=None):
    """Adapt a synchronous run(folder) to Problem.solve(objective=...).

    The callback must finish writing the solver response before it returns.
    Use request and response directly for persistent or asynchronous jobs.
    """

    def objective(x, surface):
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            folder = request(surface, Path(tmp) / "job", transfer=transfer)
            run(folder)
            return response(surface, folder, transfer=transfer)

    return objective


def build_surface_transfer(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
    *,
    periodicity: int | None = None,
    unit_scale: float = 1.0,
) -> csr_matrix:
    """Project solver wall nodes onto a PhysicalBlade mesh as a row-sum-1 sparse map.

    Each row contains barycentric weights over the closest triangle (or nearest
    node fallback when ``periodicity`` wrapping is active) so ``Y = W @ X``
    preserves rigid translations identically.
    """
    src = np.asarray(source_xyz, dtype=float)
    if src.ndim == 4:
        n_s, _, n_c, _ = src.shape
        pts = src.reshape(-1, 3)
        # Map (span, side, chord) flat indices into triangles on both sides.
        ids = np.arange(n_s * 2 * n_c).reshape(n_s, 2, n_c)
        tris = []
        for side in (0, 1):
            a = ids[:-1, side, :-1].ravel()
            b = ids[1:, side, :-1].ravel()
            c = ids[1:, side, 1:].ravel()
            d = ids[:-1, side, 1:].ravel()
            tris.append(np.column_stack((a, b, c)))
            tris.append(np.column_stack((a, c, d)))
        faces = np.vstack(tris)
    elif src.ndim == 2 and src.shape[1] == 3:
        pts = src
        faces = None
    else:
        raise SettingsError("source_xyz must have shape (span, 2, chord, 3) or (N, 3).")

    tgt = np.asarray(target_xyz, dtype=float) * float(unit_scale)
    if tgt.ndim != 2 or tgt.shape[1] != 3:
        raise SettingsError("target_xyz must have shape (M, 3).")

    n_src = len(pts)
    n_tgt = len(tgt)
    tree = cKDTree(pts)
    if periodicity is not None and periodicity > 1:
        pitch = 2.0 * np.pi / periodicity
        best_d, best_idx = tree.query(tgt)
        best_tgt = tgt.copy()
        for k in (-1, 1):
            ang = k * pitch
            c_s, s_s = np.cos(ang), np.sin(ang)
            cand = np.column_stack(
                [tgt[:, 0] * c_s - tgt[:, 1] * s_s, tgt[:, 0] * s_s + tgt[:, 1] * c_s, tgt[:, 2]]
            )
            dk, ik = tree.query(cand)
            better = dk < best_d
            best_d[better] = dk[better]
            best_idx[better] = ik[better]
            best_tgt[better] = cand[better]
        tgt = best_tgt
        nn_idx = best_idx
    else:
        _, nn_idx = tree.query(tgt)
    if faces is None:
        return csr_matrix((np.ones(n_tgt), (np.arange(n_tgt), nn_idx)), shape=(n_tgt, n_src))

    # Build vertex-to-face adjacency for fast local triangle projection.
    adj: list[list[int]] = [[] for _ in range(n_src)]
    for fi, tri in enumerate(faces):
        for v in tri:
            adj[int(v)].append(fi)

    rows, cols, data = [], [], []
    for i in range(n_tgt):
        p = tgt[i]
        v0 = int(nn_idx[i])
        cand = adj[v0]
        if not cand:
            rows.append(i)
            cols.append(v0)
            data.append(1.0)
            continue
        best_d2 = np.inf
        best_tri = None
        best_w = None
        for fi in cand:
            tri = faces[fi]
            a, b, c = pts[tri[0]], pts[tri[1]], pts[tri[2]]
            ab, ac, ap = b - a, c - a, p - a
            d1, d2 = float(ab @ ap), float(ac @ ap)
            if d1 <= 0.0 and d2 <= 0.0:
                w = (1.0, 0.0, 0.0)
            else:
                bp = p - b
                d3, d4 = float(ab @ bp), float(ac @ bp)
                if d3 >= 0.0 and d4 <= d3:
                    w = (0.0, 1.0, 0.0)
                else:
                    vc = d1 * d4 - d3 * d2
                    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
                        t = d1 / (d1 - d3)
                        w = (1.0 - t, t, 0.0)
                    else:
                        cp = p - c
                        d5, d6 = float(ab @ cp), float(ac @ cp)
                        if d6 >= 0.0 and d5 <= d6:
                            w = (0.0, 0.0, 1.0)
                        else:
                            vb = d5 * d2 - d1 * d6
                            if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
                                t = d2 / (d2 - d6)
                                w = (1.0 - t, 0.0, t)
                            else:
                                va = d3 * d6 - d5 * d4
                                if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
                                    t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
                                    w = (0.0, 1.0 - t, t)
                                else:
                                    denom = va + vb + vc
                                    v_b = vb / denom
                                    w_b = vc / denom
                                    w = (1.0 - v_b - w_b, v_b, w_b)
            q = w[0] * a + w[1] * b + w[2] * c
            dist2 = float((p - q) @ (p - q))
            if dist2 < best_d2:
                best_d2 = dist2
                best_tri = tri
                best_w = w
        for v, wt in zip(best_tri, best_w, strict=True):
            if wt != 0.0:
                rows.append(i)
                cols.append(int(v))
                data.append(float(wt))
    W = csr_matrix((data, (rows, cols)), shape=(n_tgt, n_src))
    W.sum_duplicates()
    W.sort_indices()
    return W


def normal_to_cartesian_load(
    normals: np.ndarray,
    areas: np.ndarray,
    normal_sens: np.ndarray,
    *,
    sign: float = 1.0,
    sectors: int = 1,
) -> np.ndarray:
    """Convert scalar surface normal sensitivities into nodal Cartesian dJ/dY."""
    n = np.asarray(normals, dtype=float)
    a = np.asarray(areas, dtype=float)
    s = np.asarray(normal_sens, dtype=float)
    if n.ndim != 2 or n.shape[1] != 3 or a.shape != (len(n),) or s.shape != (len(n),):
        raise SettingsError("Supply (M, 3) normals and (M,) areas and sensitivities.")
    mag = np.linalg.norm(n, axis=1, keepdims=True)
    if np.any(mag <= 0.0):
        raise SettingsError("Surface normals must be nonzero.")
    unit = n / mag
    return (float(sign) * float(sectors)) * unit * (a * s)[:, None]


def idw_deformation_transfer(
    surface_xyz: np.ndarray,
    volume_xyz: np.ndarray,
    *,
    power: float = 3.0,
    k_neighbors: int = 16,
) -> LinearOperator:
    """Build a matrix-free IDW mesh deformation operator and exact adjoint transpose."""
    surf = np.asarray(surface_xyz, dtype=float).reshape(-1, 3)
    vol = np.asarray(volume_xyz, dtype=float).reshape(-1, 3)
    k = min(int(k_neighbors), len(surf))
    tree = cKDTree(surf)
    dists, idx = tree.query(vol, k=k)
    if k == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    weights = np.zeros_like(dists)
    exact = dists[:, 0] == 0.0
    if exact.any():
        weights[exact, 0] = 1.0
    if (~exact).any():
        inv = 1.0 / np.maximum(dists[~exact], 1e-30) ** float(power)
        weights[~exact] = inv / np.sum(inv, axis=1, keepdims=True)
    rows = np.repeat(np.arange(len(vol)), k)
    cols = idx.ravel()
    W = csr_matrix((weights.ravel(), (rows, cols)), shape=(len(vol), len(surf)))

    def _matvec(dx):
        return (W @ np.asarray(dx, float).reshape(len(surf), 3)).ravel()

    def _rmatvec(gv):
        return (W.T @ np.asarray(gv, float).reshape(len(vol), 3)).ravel()

    return LinearOperator(
        shape=(3 * len(vol), 3 * len(surf)),
        matvec=_matvec,
        rmatvec=_rmatvec,
        dtype=np.dtype(float),
    )
