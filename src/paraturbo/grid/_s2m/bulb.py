# SPDX-License-Identifier: MIT
"""Build a local nose collar, inlet core, casing passage and annulus transition."""

from dataclasses import dataclass

import numpy as np

from paraturbo.geometry._cuts import row_edges
from paraturbo.grid._s2m.mesh import MeridionalMesh


@dataclass(frozen=True, eq=False)
class BulbMesh:
    """Meridional mesh with a five-block inlet nose partition.

    Attributes
    ----------
    blocks : dict of str to numpy.ndarray
        ``C`` (collar around the nose), ``H1`` (below the casing), ``H2`` (inlet core
        on the axis), ``D`` (transition) and ``annulus``; each an array of shape
        (i, j, 2) holding (z, r) in metres.
    annulus : MeridionalMesh
        The blade-row annulus downstream of ``D``, with row interfaces.
    stations : dict of str to float
        Named survey planes at axial position z in metres.
    """

    blocks: dict
    annulus: MeridionalMesh
    stations: dict

    def locate(self, z, r):
        """Find the block and cell containing a probe at (z, r) in metres.

        Returns
        -------
        (block, i, j) : tuple
            Block name and lower-left node of the containing cell.
        weights : numpy.ndarray, shape (4,)
            Bilinear weights as in :meth:`MeridionalMesh.locate`.
        """
        for name, p in self.blocks.items():
            grid = MeridionalMesh(p[..., 0], p[..., 1], 0, 0)
            try:
                (i, j), weights = grid.locate(z, r)
            except ValueError as exc:
                if "outside" not in str(exc):
                    raise
                continue
            return (name, i, j), weights
        raise ValueError(f"Probe (z={z}, r={r}) m lies outside the bulb passage.")

    def station(self, name):
        """Return the (z, r) points in metres where a named survey plane cuts the grid lines."""
        z = self.stations[name]
        hits = []
        for p in self.blocks.values():
            for g in (p, p.swapaxes(0, 1)):
                a, b = g[:-1], g[1:]
                dz = b[..., 0] - a[..., 0]
                active = (dz != 0) & ((a[..., 0] - z) * (b[..., 0] - z) <= 0)
                a, b = a[active], b[active]
                if len(a):
                    hits.extend(
                        a[:, 1]
                        + (z - a[:, 0]) * (b[:, 1] - a[:, 1]) / (b[:, 0] - a[:, 0])
                    )
        r = np.unique(hits)
        return np.column_stack((np.full_like(r, z), r))

    def validate(self):
        """Check the five complete or partial interfaces and every oriented cell corner."""
        c, h1, h2, d, a = (self.blocks[k] for k in ("C", "H1", "H2", "D", "annulus"))
        joints = [
            (h2[-1], c[:, -1]),
            (h2[:, -1], h1[:, 0]),
            (c[-1], d[0, : c.shape[1]]),
            (h1[-1], d[0, c.shape[1] - 1 :]),
            (d[-1], a[0]),
        ]
        if any(x.shape != y.shape or not np.array_equal(x, y) for x, y in joints):
            raise ValueError(
                "A C/H1/H2/D/annulus interface has different node coordinates."
            )
        minima = {}
        for name, p in self.blocks.items():
            if not np.isfinite(p).all() or (p[..., 1] < 0).any():
                raise ValueError(
                    f"Nonfinite point or negative radius in bulb block {name}."
                )
            cell = np.stack((p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]), axis=-2)
            e = np.roll(cell, -1, axis=-2) - cell
            v = np.roll(e, 1, axis=-2)
            area = v[..., 0] * e[..., 1] - v[..., 1] * e[..., 0]
            minima[name] = float(area.min())
            if minima[name] <= 0:
                raise ValueError(
                    f"Bulb block {name} folds at (i,j,corner)="
                    f"{np.unravel_index(area.argmin(), area.shape)}."
                )
        if np.any(c[0, :, 1] != 0) or np.any(h2[:, 0, 1] != 0):
            raise ValueError(
                "The upstream core and nose collar must share the rotation axis."
            )
        # Account for every exterior edge, including the two parts of r=0.
        ids = {}
        _, inv = np.unique(
            np.concatenate([p.reshape(-1, 2) for p in self.blocks.values()]),
            axis=0,
            return_inverse=True,
        )
        cursor = 0
        for k, p in self.blocks.items():
            size = p.shape[0] * p.shape[1]
            ids[k] = inv[cursor : cursor + size].reshape(p.shape[:2])
            cursor += size
        cells = np.concatenate(
            [
                np.stack(
                    (v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, 1:]), axis=-1
                ).reshape(-1, 4)
                for v in ids.values()
            ]
        )
        faces = np.stack((cells, np.roll(cells, -1, axis=1)), axis=-1).reshape(-1, 2)
        unique, multiplicity = np.unique(
            np.sort(faces, axis=1), axis=0, return_counts=True
        )
        edges = [
            ids["H2"][0],
            ids["H1"][0],
            ids["annulus"][-1],
            ids["H2"][:, 0],
            ids["C"][0],
            *[ids[k][:, 0] for k in ("C", "D", "annulus")],
            *[ids[k][:, -1] for k in ("H1", "D", "annulus")],
        ]
        exterior = np.concatenate([np.column_stack((v[:-1], v[1:])) for v in edges])
        expected = np.unique(np.sort(exterior, axis=1), axis=0)
        if (
            multiplicity.max() > 2
            or not np.array_equal(expected, unique[multiplicity == 1])
            or len(expected) != len(exterior)
        ):
            raise ValueError(
                "The bulb mesh has a hanging, overlapping, or unclassified edge."
            )
        return {
            "shared_interfaces": len(joints),
            "boundary_edges": len(expected),
            "quads": len(cells),
            "min_corner_area_m2": minima,
        }


def _sample(a, n):
    old = np.linspace(0, 1, len(a))
    new = np.linspace(0, 1, n)
    return np.column_stack([np.interp(new, old, x) for x in a.T])


def _generate(hub, shroud, start, nose, le, nspan, axial_nodes, end):
    z = np.linspace(nose, le, 2049)
    r = hub(z)
    target = 0.72 * r[-1]
    reached = np.flatnonzero(r >= target)
    if target <= 0 or not len(reached) or reached[0] == 0:
        raise ValueError(
            "The inlet nose must grow from the axis before the first leading edge."
        )
    zcap = z[reached[0]]
    join = zcap + 0.68 * (le - zcap)
    z = np.linspace(nose, zcap, 2049)
    r = hub(z)
    arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(z), np.diff(r)))]
    columns = max(12, round(axial_nodes * arc[-1] / (end - start)))
    z = np.interp(np.linspace(0, arc[-1], columns + 1), arc, z)
    wall = np.column_stack((z, hub(z)))
    tang = np.gradient(wall, axis=0)
    tang /= np.linalg.norm(tang, axis=1)[:, None]
    normal = np.column_stack((-tang[:, 1], tang[:, 0]))
    normal[0] = [-1.0, 0.0]
    thickness = 0.22 * min(nose - start, r[-1], float(shroud(zcap)) - r[-1])
    if thickness <= 0:
        raise ValueError(
            "No space for a local C block between this nose, inlet and casing."
        )
    lower = max(3, min(nspan - 4, round(0.36 * (nspan - 1))))
    t = np.expm1(1.2 * np.linspace(0, 1, lower + 1)) / np.expm1(1.2)
    c = wall[:, None, :] + normal[:, None, :] * (thickness * t)[None, :, None]
    c[0, :, 1] = 0.0
    outer = c[:, -1]
    inlet = np.column_stack(
        (np.full(len(outer), start), np.linspace(0, outer[-1, 1], len(outer)))
    )
    nx = max(7, round(axial_nodes * (zcap - start) / (end - start)))
    u = np.linspace(0, 1, nx + 1)[:, None, None]
    # Hermite interpolation brings core lines into the cap along its outer normals.
    length = outer[:, 0] - start
    din = np.column_stack((length, np.zeros_like(length)))
    dout = -normal * np.minimum(length, 0.65 * length + thickness)[:, None]
    h2 = (
        (2 * u**3 - 3 * u**2 + 1) * inlet
        + (u**3 - 2 * u**2 + u) * din
        + (-2 * u**3 + 3 * u**2) * outer
        + (u**3 - u**2) * dout
    )
    h2[0] = inlet
    h2[-1] = outer
    h2[:, 0, 1] = 0.0
    casing_end = min(zcap + 0.3 * (join - zcap), join)
    # Keep the tilted H1 outlet ordered in passage height. A steeply
    # rising hub may overtake a downstream-leaning control line.
    v = np.linspace(0, 1, nspan - lower)[None, :, None]
    for _ in range(32):
        ztop = np.linspace(start, casing_end, nx + 1)
        top = np.column_stack((ztop, shroud(ztop)))
        h1 = (1 - v) * h2[:, -1, None, :] + v * top[:, None, :]
        face = h1[-1]
        ratio = (face[:, 1] - hub(face[:, 0])) / (shroud(face[:, 0]) - hub(face[:, 0]))
        if np.all(np.diff(ratio) > 0):
            break
        casing_end = 0.5 * (casing_end + outer[-1, 0])
    h1[:, 0] = h2[:, -1]
    return c, h1, h2, join


def bulb_passage(case, metal, options, seed):
    """Join a case-specific local C/H inlet to the blade-row annulus."""
    from paraturbo.grid._s2m.annulus import _mesh_annulus
    from paraturbo.grid._s2m.endwalls import grade_rays, strengths

    hub, shroud = (case.walls[name] for name in ("hub", "shroud"))
    nose, r0 = hub.points[0]
    start = shroud.points[0, 0]
    end = min(hub.points[-1, 0], shroud.points[-1, 0])
    if r0 != 0 or start >= nose:
        raise ValueError(
            "A bulb needs a measured hub nose at r=0 downstream of the casing inlet."
        )
    nspan = options["span_nodes"]
    axial = options["axial_nodes"]
    if type(nspan) is not int or type(axial) is not int or nspan < 8 or axial < 12:
        raise ValueError(
            "Use at least 8 span nodes and 12 axial nodes for the five-block bulb layout."
        )
    if metal is None:
        _, le, _ = row_edges(case.rows[0], np.linspace(0, 1, 33))
        first_le = le[:, 0].min()
    else:
        first = metal[0] if isinstance(metal, (tuple, list)) else metal
        first_le = first.lower_xyz[:, 0, 2].min()
    if seed is None:
        c, h1, h2, join = _generate(
            hub, shroud, start, nose, first_le, nspan, axial, end
        )
    else:
        src = {k: np.asarray(seed[k], float) for k in ("C", "H1", "H2", "D")}
        sc, sh, se, sd = (src[k] for k in ("C", "H1", "H2", "D"))
        if any(
            p.ndim != 3
            or p.shape[-1] != 2
            or min(p.shape[:2]) < 2
            or not np.isfinite(p).all()
            for p in src.values()
        ):
            raise ValueError(
                "Supply C, H1, H2 and D control arrays with shape (ni,nj,2) in metres."
            )
        if not np.allclose(sc[0, 0], [nose, 0], rtol=0, atol=1e-10) or not np.allclose(
            se[0, :, 0], start, rtol=0, atol=1e-10
        ):
            raise ValueError(
                "Bulb control curves must match this case's nose and inlet."
            )
        if not (
            np.array_equal(se[-1], sc[:, -1]) and np.array_equal(se[:, -1], sh[:, 0])
        ):
            raise ValueError("The supplied C/H2 or H1/H2 control faces do not match.")
        join = sd[-1, 0, 0]
        if not np.allclose(sd[-1, :, 0], join, atol=1e-10, rtol=0):
            raise ValueError(
                "The supplied downstream D interface must be at constant z."
            )
        nh = max(
            3,
            min(
                nspan - 4,
                round(
                    (nspan - 1) * (sc.shape[1] - 1) / (sc.shape[1] + sh.shape[1] - 2)
                ),
            ),
        )
        c = np.stack([_sample(ray, nh + 1) for ray in sc])
        h1 = np.stack([_sample(ray, nspan - nh) for ray in sh])
        h2 = se.copy()
    g = strengths(
        options["hub_strength"],
        options["shroud_strength"],
        options["gap_cells"] if seed is None else 0,
    )
    c = grade_rays(c, g[0], upper=False)
    h1 = grade_rays(h1, g[1], upper=True)
    if not nose < join < first_le:
        raise ValueError(
            f"The D outlet z={join} must lie between nose {nose} and first LE {first_le} m."
        )
    surveys = dict(options["stations"] or {})
    if any(
        not isinstance(k, str) or not k or not np.isfinite(z) or not start < z < end
        for k, z in surveys.items()
    ):
        raise ValueError(
            f"Supply named bulb survey positions inside ({start},{end}) m."
        )
    opts = {
        **options,
        "axial_nodes": max(12, round((axial - 1) * (end - join) / (end - start)) + 1),
        "stations": {k: z for k, z in surveys.items() if z > join},
    }
    annulus = _mesh_annulus(case, metal, start_z=join, **opts)
    a = np.stack((annulus.z, annulus.r), axis=-1)
    inlet = np.concatenate((c[-1], h1[-1, 1:]))
    if seed is not None:
        # Control blocks supply the upstream wall and casing, including the
        # D transition. Keep both ends conformal after spanwise resampling.
        old_lo = sc.shape[1] - 1
        lower = c.shape[1] - 1
        if sd.shape[1] != sc.shape[1] + sh.shape[1] - 1 or not np.array_equal(
            sd[0], np.vstack((sc[-1], sh[-1, 1:]))
        ):
            raise ValueError(
                "The supplied D inlet must concatenate the C and H1 exits."
            )
        scale = np.linalg.norm(sd[-1, -1] - sd[-1, 0])
        if (
            np.max(np.linalg.norm(sd[-1, [0, -1]] - a[0, [0, -1]], axis=1))
            > 1e-6 * scale
        ):
            raise ValueError("The seed and annulus endwalls disagree at the D outlet.")
        d = np.stack(
            [
                np.vstack(
                    (
                        _sample(ray[: old_lo + 1], lower + 1),
                        _sample(ray[old_lo:], nspan - lower)[1:],
                    )
                )
                for ray in sd
            ]
        )
        t = np.linspace(0, 1, len(d))[:, None, None]
        blend = t * t * (3 - 2 * t)
        d += (1 - blend) * (inlet - d[0]) + blend * (a[0] - d[-1])
    else:
        t = np.linspace(
            0, 1, max(5, round((join - inlet[:, 0].mean()) / (end - start) * axial)) + 1
        )[:, None]
        z = (1 - t) * inlet[:, 0] + t * a[0, :, 0]
        # Interpolate the two full faces in physical space. Add the true
        # hub/casing departures from the straight wall chords at each row.
        linear = (1 - t) * inlet[:, 1] + t * a[0, :, 1]
        eta = (inlet[:, 1] - inlet[0, 1]) / (inlet[-1, 1] - inlet[0, 1])
        hub_delta = (hub(z[:, 0]) - linear[:, 0])[:, None]
        casing_delta = (shroud(z[:, -1]) - linear[:, -1])[:, None]
        d = np.stack((z, linear + (1 - eta) * hub_delta + eta * casing_delta), axis=-1)
    d[0] = inlet
    d[-1] = a[0]
    mesh = BulbMesh(dict(C=c, H1=h1, H2=h2, D=d, annulus=a), annulus, surveys)
    mesh.validate()
    return mesh
