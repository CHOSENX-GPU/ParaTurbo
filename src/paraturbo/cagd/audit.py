# SPDX-License-Identifier: MIT
"""Independent exact-rational checks for a frozen ring-intersection differential."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import fsum

import numpy as np
from scipy.spatial import cKDTree

from paraturbo.errors import SettingsError

from .spline import SurfaceMap


def _dot(x, y):
    return fsum(np.ravel(x * y))


def _lift(x):
    # Every finite IEEE binary64 coefficient has an exact rational value.
    return np.frompyfunc(Fraction.from_float, 1, 1)(np.asarray(x, dtype=float))


def _times(a, b):
    return (a @ b[..., None])[..., 0]


def _transpose(a):
    return a.swapaxes(-1, -2)


def _project(n, h):
    return n[..., 1:2] * (h - n * (n * h).sum(-1, keepdims=True))


@dataclass(frozen=True, slots=True)
class Pairing:
    """Report the two binary64 products and the exact frozen-coefficient products.

    Parameters
    ----------
    forward, reverse
        Computed using the public binary64 JVP and VJP, with compensated summation.
    exact_forward, exact_reverse
        Independent rational contractions. Only the *linearization* is lifted.
    """

    forward: float
    reverse: float
    exact_forward: Fraction
    exact_reverse: Fraction

    @property
    def relative_error(self):
        """Raw relative error. A vanishing forward product has no relative scale."""
        if self.forward == 0:
            return np.nan
        return abs(self.forward - self.reverse) / abs(self.forward)

    @property
    def exact(self):
        """Whether the lifted rational products agree, with no tolerance."""
        return self.exact_forward == self.exact_reverse


def audit_pairing(ring, control, b, normal, *, weights=None, query=None) -> Pairing:
    """Check both contractions independently, with exact rational intermediates.

    Parameters
    ----------
    ring : Ring
        Regular intrinsic surface intersection. Rigid pose compositions
        are outside this independent reference implementation.
    control, weights, query
        Perturbations of controls, weights and physical query coordinates.
    b, normal
        Loads on circumferential opening and the camber unit normal.

    Notes
    -----
    Use small designs for this reference calculation. It identifies
    cancellation in a scalar duality test, without changing its denominator.
    It does not certify the root solve or the accuracy of the frozen coefficients.

    Examples
    --------
    >>> # proof = audit_pairing(ring, direction, b_load, normal_load)
    """
    step = ring.jvp(control, weights=weights, query=query)
    load = ring.vjp(b, normal)
    op = ring.mapping
    if not isinstance(op, SurfaceMap):
        raise SettingsError("Audit the base skin separately from its rigid pose.")
    X = np.zeros_like(ring.query) if query is None else np.asarray(query, float)
    W = np.zeros_like(op.surface.weights) if weights is None else np.asarray(weights, float)
    C = np.asarray(control, float)
    Gb, Gn = np.asarray(b, float), np.asarray(normal, float)
    lhs = fsum((_dot(Gb, step.b), _dot(Gn, step.normal)))
    rhs = fsum((_dot(load.control, C), _dot(load.weights, W), _dot(load.query, X)))

    # Work on the union of active poles only. Keep the original scatter order.
    active, ids = np.unique(op.indices.ravel(), return_inverse=True)
    ids = ids.reshape(op.indices.shape)
    poles = _lift(op.surface.control.reshape(-1, 3)[active])
    omega = _lift(op.surface.weights.ravel()[active])
    dc = _lift(C.reshape(-1, 3)[active])
    dw = _lift(W.ravel()[active])
    dx = _lift(X)
    g, h = _lift(Gb), _lift(Gn)
    y, tangent, hessian = (_lift(v) for v in (op.jet.value, op.jet.first, op.jet.second))
    shape, grad = _lift(op.basis), _lift(op.gradient)
    inverse, slope = _lift(ring.inverse), _lift(ring.gradient)
    radius, n = _lift(ring.query[..., 1:2]), _lift(ring.normal)
    pair = _lift(ring.orientation / ring.pitch)
    diff = poles[ids] - y[..., None, :]
    mean_slope = slope.sum(-2) / 2

    # Forward pass. Linearize the rational quotient, then eliminate
    # the two implicit root coordinates with the inverse of the local jet.
    ratio = (dw / omega)[ids]
    dlocal = dc[ids] + diff * ratio[..., None]
    dv = (shape[..., None] * dlocal).sum(-2)
    dt = _transpose(dlocal) @ grad - tangent * (shape * ratio).sum(-1)[..., None, None]
    ds = _times(inverse, dx[..., None, :] - dv[..., :2])
    da = dv[..., 2] + (tangent[..., 2, :] * ds).sum(-1)
    db = (da[..., 0] - da[..., 1]) * pair
    full = dt + (hessian * ds[..., None, None, :]).sum(-1)
    quotient = full[..., 2, :] - _times(_transpose(full[..., :2, :]), slope)
    dg = _times(_transpose(inverse), quotient).sum(-2) / 2
    vec = -radius * dg - dx[..., 1:] * mean_slope
    dn = _project(n, np.stack((vec[..., 0], np.zeros_like(vec[..., 0]), vec[..., 1]), axis=-1))
    forward = np.sum(g * db) + (h * dn).sum()

    # Reverse pass. Construct the two covectors in the opposite order,
    # then scatter values and rational-weight terms back to shared poles.
    ann = _project(n, h)[..., [0, 2]]
    u = _times(inverse, (-radius * ann / 2)[..., None, :])
    gt = np.concatenate((-slope[..., None] * u[..., None, :], u[..., None, :]), axis=-2)
    pa = np.asarray(g * pair, dtype=object)[..., None] * np.array([1, -1], dtype=object)
    gv = tangent[..., 2, :] * pa[..., None] + (gt[..., None] * hessian).sum((-3, -2))
    mu = _times(_transpose(inverse), gv)
    gradq = mu.sum(-2)
    gradq[..., 1] -= (ann * mean_slope).sum(-1)
    gy = np.concatenate((-mu, pa[..., None]), axis=-1)
    block = shape[..., None] * gy[..., None, :] + grad @ _transpose(gt)
    weight = (block * diff).sum(-1) - shape * (gt * tangent).sum((-2, -1))[..., None]
    pc = np.zeros_like(poles)
    pw = np.zeros_like(omega)
    np.add.at(pc, ids, block)
    np.add.at(pw, ids, weight)
    reverse = (dc * pc).sum() + (dw * pw / omega).sum() + (dx * gradq).sum()
    return Pairing(lhs, rhs, forward, reverse)


@dataclass(frozen=True)
class ReconstructionReport:
    """Nine-category audit distinguishing interpolation, fit and exchange errors."""

    body_id: str
    te_topology: str
    native_max_error_m: float
    native_rms_error_m: float
    independent_max_error_m: float
    independent_rms_error_m: float
    hausdorff_m: float
    normal_angle_max_deg: float
    normal_angle_rms_deg: float
    curvature_rel_diff: float
    le_max_error_m: float
    te_max_error_m: float
    section_area_rel_error: float
    surface_area_m2: float
    enclosed_volume_m3: float
    span_degree: int
    chord_degree: int
    le_seam_error_m: float
    min_area_density: float
    is_nondegenerate: bool
    exchange_error_m: float | None = None

    def to_dict(self) -> dict:
        """Return a JSON-serializable summary of all reconstruction metrics."""
        return {
            "body_id": self.body_id,
            "te_topology": self.te_topology,
            "native_max_error_m": self.native_max_error_m,
            "native_rms_error_m": self.native_rms_error_m,
            "independent_max_error_m": self.independent_max_error_m,
            "independent_rms_error_m": self.independent_rms_error_m,
            "hausdorff_m": self.hausdorff_m,
            "normal_angle_max_deg": self.normal_angle_max_deg,
            "normal_angle_rms_deg": self.normal_angle_rms_deg,
            "curvature_rel_diff": self.curvature_rel_diff,
            "le_max_error_m": self.le_max_error_m,
            "te_max_error_m": self.te_max_error_m,
            "section_area_rel_error": self.section_area_rel_error,
            "surface_area_m2": self.surface_area_m2,
            "enclosed_volume_m3": self.enclosed_volume_m3,
            "span_degree": self.span_degree,
            "chord_degree": self.chord_degree,
            "le_seam_error_m": self.le_seam_error_m,
            "min_area_density": self.min_area_density,
            "is_nondegenerate": self.is_nondegenerate,
            "exchange_error_m": self.exchange_error_m,
        }

    def _repr_html_(self) -> str:
        """Render a compact HTML table of reconstruction errors for notebooks."""
        ex = "n/a" if self.exchange_error_m is None else f"{self.exchange_error_m:.3e} m"
        return (
            "<table style='border-collapse:collapse;font-size:13px'>"
            f"<tr><th colspan='2' style='text-align:left;padding:3px 8px;"
            f"border-bottom:1px solid #bbb'>Reconstruction Audit · {self.body_id}</th></tr>"
            f"<tr><td style='padding:2px 8px'>Native max / RMS</td>"
            f"<td>{self.native_max_error_m:.3e} / {self.native_rms_error_m:.3e} m</td></tr>"
            f"<tr><td style='padding:2px 8px'>Independent max / RMS</td>"
            f"<td>{self.independent_max_error_m:.3e} / "
            f"{self.independent_rms_error_m:.3e} m</td></tr>"
            f"<tr><td style='padding:2px 8px'>Hausdorff</td><td>{self.hausdorff_m:.3e} m</td></tr>"
            f"<tr><td style='padding:2px 8px'>Normal max / RMS</td>"
            f"<td>{self.normal_angle_max_deg:.4f}° / {self.normal_angle_rms_deg:.4f}°</td></tr>"
            f"<tr><td style='padding:2px 8px'>LE / TE max</td>"
            f"<td>{self.le_max_error_m:.3e} / {self.te_max_error_m:.3e} m</td></tr>"
            f"<tr><td style='padding:2px 8px'>Curvature rel diff</td>"
            f"<td>{self.curvature_rel_diff:.3e}</td></tr>"
            f"<tr><td style='padding:2px 8px'>Area / Volume</td>"
            f"<td>{self.surface_area_m2:.6f} m² / {self.enclosed_volume_m3:.3e} m³</td></tr>"
            f"<tr><td style='padding:2px 8px'>LE seam / TE</td>"
            f"<td>{self.le_seam_error_m:.3e} m / {self.te_topology}</td></tr>"
            f"<tr><td style='padding:2px 8px'>Exchange error</td><td>{ex}</td></tr></table>"
        )


def _section_area(p: np.ndarray, s: np.ndarray) -> float:
    """Compute projected polygon area of a closed section contour in local 2D plane."""
    loop = np.vstack([p, s[-1:0:-1]])
    origin = loop[0]
    u = loop[len(p) - 1] - origin
    un = np.linalg.norm(u)
    if un == 0:
        return 0.0
    u = u / un
    # Pick chord-normal axis spanning the section width.
    rel = loop - origin
    perp = rel - np.outer(rel @ u, u)
    idx = int(np.argmax(np.linalg.norm(perp, axis=1)))
    vn = np.linalg.norm(perp[idx])
    if vn == 0:
        return 0.0
    v = perp[idx] / vn
    x, y = rel @ u, rel @ v
    return 0.5 * float(abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def audit_reconstruction(
    body,
    skin=None,
    *,
    n_span_check: int = 37,
    n_chord_check: int = 129,
    exchange_error_m: float | None = None,
) -> ReconstructionReport:
    """Audit a continuous Skin against measured blade sections across nine metrics."""
    from .skin import Skin

    fit_skin = Skin.fit(body) if skin is None else skin
    ref_skin = Skin.fit(body) if skin is not None else fit_skin
    native_errs = []
    le_errs = []
    te_errs = []
    area_rel = []
    for side in ("pressure", "suction"):
        orig = getattr(body, side)
        rec = fit_skin.native(side)
        for p, q in zip(orig, rec, strict=True):
            d = np.linalg.norm(q - p, axis=-1)
            native_errs.append(d)
            le_errs.append(d[0])
            te_errs.append(d[-1])
    for p0, s0, p1, s1 in zip(
        body.pressure, body.suction, fit_skin.native("pressure"), fit_skin.native("suction"),
        strict=True,
    ):
        a0 = _section_area(p0, s0)
        a1 = _section_area(p1, s1)
        if a0 > 0:
            area_rel.append(abs(a1 - a0) / a0)
    all_native = np.concatenate(native_errs)

    s_chk = np.linspace(0.0, 1.0, n_span_check)[:, None]
    u_chk = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n_chord_check))[None, :]
    ind_errs = []
    angle_errs = []
    curv_rel = []
    min_density = np.inf
    pts_a, pts_b = [], []
    for side in ("pressure", "suction"):
        xa = fit_skin.xyz(side, s_chk, u_chk)
        xb = ref_skin.xyz(side, s_chk, u_chk)
        ind_errs.append(np.linalg.norm(xa - xb, axis=-1).ravel())
        pts_a.append(xa.reshape(-1, 3))
        pts_b.append(xb.reshape(-1, 3))
        na = fit_skin.normal(side, s_chk, u_chk)
        nb = ref_skin.normal(side, s_chk, u_chk)
        cos_a = np.clip(np.sum(na * nb, axis=-1), -1.0, 1.0)
        angle_errs.append(np.degrees(np.arccos(cos_a)).ravel())
        # Evaluate interior chord curvature and surface Jacobian density.
        u_int = np.linspace(0.05, 0.95, max(9, n_chord_check // 4))[None, :]
        s_int = np.linspace(0.05, 0.95, max(7, n_span_check // 3))[:, None]
        ka = fit_skin.curvature(side, s_int, u_int)
        kb = ref_skin.curvature(side, s_int, u_int)
        denom = np.maximum(np.abs(kb), 1e-6)
        curv_rel.append(float(np.median(np.abs(ka - kb) / denom)))
        jet = fit_skin.jet(side, s_int, u_int, order=1)
        density = np.linalg.norm(np.cross(jet.first[..., 0], jet.first[..., 1]), axis=-1)
        min_density = min(min_density, float(np.min(density)))

    ind_all = np.concatenate(ind_errs)
    ang_all = np.concatenate(angle_errs)
    cloud_a = np.vstack(pts_a)
    cloud_b = np.vstack(pts_b)
    d_ab = cKDTree(cloud_b).query(cloud_a)[0].max()
    d_ba = cKDTree(cloud_a).query(cloud_b)[0].max()
    hausdorff = float(max(d_ab, d_ba))

    # Compute enclosed volume via consistently oriented discrete divergence theorem.
    s_v = np.linspace(0.0, 1.0, 17)[:, None]
    u_v = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, 41))[None, :]
    p_g = fit_skin.xyz("pressure", s_v, u_v)
    s_g = fit_skin.xyz("suction", s_v, u_v)
    origin = 0.5 * (p_g.mean(axis=(0, 1)) + s_g.mean(axis=(0, 1)))
    dp = p_g[9, 20] - p_g[8, 20]
    du = p_g[8, 21] - p_g[8, 20]
    orient = 1.0 if float(np.dot(np.cross(dp, du), p_g[8, 20] - s_g[8, 20])) >= 0 else -1.0
    vol = 0.0
    for grid, sign in ((p_g, orient), (s_g, -orient)):
        g0 = grid - origin
        a, b, c, d = g0[:-1, :-1], g0[1:, :-1], g0[1:, 1:], g0[:-1, 1:]
        vol += sign * (
            np.sum(a * np.cross(b, c, axis=-1)) + np.sum(a * np.cross(c, d, axis=-1))
        ) / 6.0
    for end, sign in ((0, orient), (-1, -orient)):
        loop = np.vstack([p_g[end], s_g[end, -1:0:-1]]) - origin
        vol += sign * np.sum(loop[0] * np.cross(loop[1:-1], loop[2:], axis=-1)) / 6.0
    if fit_skin.has_cap:
        pa, sa = p_g[:, -1] - origin, s_g[:, -1] - origin
        vol += orient * (
            np.sum(pa[:-1] * np.cross(sa[:-1], sa[1:], axis=-1))
            + np.sum(pa[:-1] * np.cross(sa[1:], pa[1:], axis=-1))
        ) / 6.0

    seam_err = float(
        np.max(
            np.linalg.norm(
                fit_skin.surface.control[:, 0] - fit_skin.surface.control[:, -1], axis=-1
            )
        )
    )
    return ReconstructionReport(
        body_id=body.id,
        te_topology="blunt_ruled" if fit_skin.has_cap else "pinched",
        native_max_error_m=float(np.max(all_native)),
        native_rms_error_m=float(np.sqrt(np.mean(all_native**2))),
        independent_max_error_m=float(np.max(ind_all)),
        independent_rms_error_m=float(np.sqrt(np.mean(ind_all**2))),
        hausdorff_m=hausdorff,
        normal_angle_max_deg=float(np.max(ang_all)),
        normal_angle_rms_deg=float(np.sqrt(np.mean(ang_all**2))),
        curvature_rel_diff=float(max(curv_rel)),
        le_max_error_m=float(np.max(le_errs)),
        te_max_error_m=float(np.max(te_errs)),
        section_area_rel_error=float(max(area_rel, default=0.0)),
        surface_area_m2=fit_skin.area(),
        enclosed_volume_m3=float(abs(vol)),
        span_degree=fit_skin.surface.span.degree,
        chord_degree=fit_skin.surface.chord.degree,
        le_seam_error_m=seam_err,
        min_area_density=min_density,
        is_nondegenerate=bool(min_density > 0.0),
        exchange_error_m=exchange_error_m,
    )
