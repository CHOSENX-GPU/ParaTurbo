# SPDX-License-Identifier: MIT
"""Independent geometric forward map. The reference implementation is used only in validation."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry._cuts import _CutCap, row_edges, section_edges, sections
from paraturbo.geometry.fit import TrailingEdge

__all__ = [
    "Field",
    "chart_gradient",
    "forward",
    "forward_from_sections",
    "normal_angle",
    "normal_from_gradient",
    "root_values",
    "row_edges",
    "section_edges",
    "sections",
]


def normal_from_gradient(r, gradient):
    """Normalize the positive-circumferential surface gradient (mapping, Eq. 2)."""
    a = np.stack((-r * gradient[..., 0], np.ones_like(r), -r * gradient[..., 1]), axis=-1)
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def normal_angle(a, b):
    """Measure the unsigned angle between unit normals in degrees."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


def root_values(surface, side, u, s):
    """Differentiate the public XYZ evaluator locally on each surface patch."""
    p = surface.evaluate(side, s, u)
    if surface.te_type == "cut":
        du = surface.evaluate(side, s, u, du=1)
    else:
        # The published closed-metal map uses this centred chord difference.
        h = 1e-6
        left, right = np.maximum(0, u - h), np.minimum(1, u + h)
        du = (surface.evaluate(side, s, right) - surface.evaluate(side, s, left)) / (right - left)[
            :, None
        ]
    ds = surface.evaluate(side, s, u, ds=1)
    radius = np.hypot(p[:, 0], p[:, 1])

    def project(d):
        dr = (p[:, 0] * d[:, 0] + p[:, 1] * d[:, 1]) / radius
        dt = (p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0]) / radius**2
        return np.column_stack((d[:, 2], dr)), dt

    ju, tu = project(du)
    js, ts = project(ds)
    # Solve J-transpose g = (theta_u, theta_s) per root.
    try:
        g = np.linalg.solve(np.stack((ju, js), axis=1), np.stack((tu, ts), axis=1)[..., None])[
            ..., 0
        ]
    except np.linalg.LinAlgError as exc:
        raise GeometryError("Degenerate metal root. Check the axial cut and span trim.") from exc
    return p, np.arctan2(p[:, 1], p[:, 0]), g


@dataclass
class Field:
    """Store two angular metal roots and the fields sampled between them."""

    z: np.ndarray
    r: np.ndarray
    eta: np.ndarray
    chi: np.ndarray
    low: np.ndarray
    high: np.ndarray
    b: np.ndarray
    n: np.ndarray
    te_type: TrailingEdge = "round"
    te_endpoints: np.ndarray | None = None

    @property
    def theta(self):
        """Return the angular midpoint of both metal roots in radians."""
        return (self.low + self.high) / 2


def forward(row, eta, chi) -> tuple:
    """Intersect the trimmed metal with each span cut and compute b and n."""
    eta, chi = np.asarray(eta, float), np.asarray(chi, float)
    if (
        eta.ndim != 1
        or chi.ndim != 1
        or np.any(np.diff(eta) <= 0)
        or np.any(np.diff(chi) <= 0)
        or eta.size == 0
        or chi.size < 2
        or not np.isfinite(eta).all()
        or not np.isfinite(chi).all()
        or eta[0] < 0
        or eta[-1] > 1
        or chi[0] != 0
        or chi[-1] != 1
    ):
        raise SettingsError("Expected ordered span and a complete ordered chord [0,1].")
    shape = len(eta), len(chi)
    z, r, low, high = (np.empty(shape) for _ in range(4))
    g = np.full(shape + (2,), np.nan)
    defects = []
    max_residual = 0.0
    p0 = row.surface.evaluate("pressure", 0.5, 0.5)
    origin = np.arctan2(p0[1], p0[0])

    def lift(theta):
        return origin + np.angle(np.exp(1j * (theta - origin)))

    ends = np.empty((len(eta), 2, 3)) if row.te_type == "cut" else None
    for k, cuts in enumerate(sections(row, eta)):
        le, te = section_edges(cuts)
        z[k] = le[2] + chi * (te[2] - le[2])
        r[k] = row.radius(z[k], eta[k])
        for j, p in [(0, le), (-1, te)]:
            low[k, j] = high[k, j] = lift(np.arctan2(p[1], p[0]))
        roots = [[] for _ in chi[1:-1]]
        for c in cuts:
            for js, u, s in c.intersections(z[k, 1:-1]):
                p, theta, grad = root_values(row.surface, c.side, u, s)
                residual = np.hypot(
                    p[:, 2] - z[k, js + 1], np.hypot(p[:, 0], p[:, 1]) - r[k, js + 1]
                )
                max_residual = max(max_residual, float(max(residual)))
                for j, angle, derivative in zip(js, lift(theta), grad, strict=True):
                    roots[j].append((angle, derivative))
        if ends is not None:
            cap = _CutCap(cuts, eta[k])
            ends[k] = cap.ends
            if not cap.flat:
                # The half-open interval matches SectionCut.intersections at shared vertices.
                js = np.flatnonzero((z[k, 1:-1] >= min(cap.z)) & (z[k, 1:-1] < max(cap.z)))
                angle, grad = cap.root(z[k, js + 1])
                for j, a, derivative in zip(js, lift(angle), grad, strict=True):
                    roots[j].append((a, derivative))
            # At a flat TE both side limits exist. At the downstream corner of
            # an oblique cap the side and the cap share a point but have distinct slopes.
            if abs(te[2] - max(cap.z)) <= 32 * np.finfo(float).eps * max(abs(te[2]), np.ptp(z[k])):
                indices = (0, 1) if cap.flat else (int(np.argmax(cap.z)),)
                derivatives = []
                for idx in indices:
                    c = cuts[idx]
                    _, _, grad = root_values(
                        row.surface, c.side, np.array([1.0]), np.array([c.span(1.0)])
                    )
                    derivatives.append(grad[0])
                if cap.flat:
                    angles = lift(cap.angle + np.array([0.0, cap.delta]))
                    low[k, -1], high[k, -1] = sorted(angles)
                else:
                    derivatives.append(cap.root(max(cap.z))[1])
                g[k, -1] = np.mean(derivatives, axis=0)
        for j, pair in enumerate(roots, 1):
            if len(pair) != 2:
                defects.append((k, j, len(pair), z[k, j], r[k, j]))
                continue
            lower, upper = sorted(pair, key=lambda item: item[0])
            low[k, j], high[k, j] = lower[0], upper[0]
            g[k, j] = 0.5 * (lower[1] + upper[1])
    if defects:
        raise GeometryError(
            f"{row.name}: {len(defects)} ambiguous nodes (k,j,roots,z,r): {defects[:12]}"
        )
    b = 1 - row.blade_count * (high - low) / (2 * np.pi)
    if not np.all((b > 0) & (b <= 1)) or not np.isfinite(g[:, 1:-1]).all():
        raise GeometryError(f"{row.name}: invalid metal thickness or interior normal")
    return Field(
        z, r, eta, chi, low, high, b, normal_from_gradient(r, g), row.te_type, ends
    ), max_residual


def chart_gradient(z, r, scalar, eta, chi) -> np.ndarray:
    """Differentiate a scalar chart on (eta,chi) then transform to physical (z,r)."""

    def derivative(x, axis):
        return np.stack([CubicSpline(x, arr, axis=axis)(x, 1) for arr in (z, r, scalar)], axis=-1)

    h, v = derivative(chi, 1), derivative(eta, 0)
    return np.linalg.solve(
        np.stack((h[..., :2], v[..., :2]), axis=-2),
        np.stack((h[..., 2], v[..., 2]), axis=-1)[..., None],
    )[..., 0]


def forward_from_sections(z, r, eta, chi, side_a_xyz, side_b_xyz, count, *, te_type="round"):
    """Re-cut the represented two-sided angular graph at its common physical nodes."""
    angles = []
    for xyz in (side_a_xyz, side_b_xyz):
        if not (
            np.allclose(xyz[..., 2], z, atol=2e-13, rtol=0)
            and np.allclose(np.hypot(xyz[..., 0], xyz[..., 1]), r, atol=2e-13, rtol=0)
        ):
            raise GeometryError(
                "Re-forward expects side coordinates on the supplied physical chart."
            )
        angle = np.unwrap(np.unwrap(np.arctan2(xyz[..., 1], xyz[..., 0]), axis=1), axis=0)
        angles.append(angle)
    delta = np.angle(np.exp(1j * (angles[1] - angles[0])))
    b = 1 - count * abs(delta) / (2 * np.pi)
    mid = angles[0] + delta / 2
    n = normal_from_gradient(r, chart_gradient(z, r, mid, eta, chi))
    n[:, 0] = np.nan
    if te_type != "cut":
        n[:, -1] = np.nan
    return b, n
