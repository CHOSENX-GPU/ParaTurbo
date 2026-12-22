# SPDX-License-Identifier: MIT
"""Conformal section shape operators, derivatives and validation."""

from __future__ import annotations

from functools import cached_property
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline, PPoly
from scipy.spatial import cKDTree

from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.fields.sections import _BODY_STATIONS
from paraturbo.geometry._cuts import SIDES, span_cut
from paraturbo.geometry.model import AxialMachine, BladeRow
from paraturbo.geometry.stream import StreamSurface

from ._engineering_spec import KERNEL_LAWS, LOCAL_SHAPE_LAWS, SCALAR_CONTROLS

Stacking = Literal["centroid", "le", "te"] | float
Section = dict[str, NDArray]
_EXTENTS = tuple(name for name in SCALAR_CONTROLS if name.endswith("_extent"))


def _validate_engineering_settings(settings):
    if settings.nose_mode not in ("normal", "similarity", "fixed"):
        raise SettingsError("Choose nose mode 'normal', 'similarity' or 'fixed'.")
    if settings.lean_positive not in ("default", "rotation", "+theta"):
        raise SettingsError("Choose lean positive='default', 'rotation' or '+theta'.")
    for name in KERNEL_LAWS:
        law = getattr(settings, name)
        if not isinstance(law, SpanLaw) or np.iscomplexobj(law.values):
            raise SettingsError(f"Use a real SpanLaw for {name}.")
    pivot = settings.stacking
    if isinstance(pivot, str):
        valid_pivot = pivot in ("centroid", "le", "te")
    else:
        valid_pivot = isinstance(pivot, (int, float)) and 0 <= pivot <= 1
    if not valid_pivot:
        raise SettingsError("Use stacking='centroid', 'le', 'te', or a chord fraction [0, 1].")
    for name in _EXTENTS:
        extent = getattr(settings, name)
        if not isinstance(extent, Real) or not 0 < extent <= 0.5:
            raise SettingsError(f"Use {name} in (0, 0.5].")
    for name in ("camber", *SIDES):
        center, width = getattr(settings, f"{name}_center"), getattr(settings, f"{name}_width")
        low = 0.05 if name == "camber" else 0.0
        if not isinstance(center, Real) or not low < center < 1 - low:
            raise SettingsError(f"Use {name}_center in ({low:g}, {1 - low:g}).")
        if not isinstance(width, Real) or not 0.05 < width <= 1:
            raise SettingsError(f"Use {name}_width in (0.05, 1].")
    for side in SIDES:
        if getattr(settings, f"{side}_thickness_mode") not in ("fraction", "conformal"):
            raise SettingsError(f"Choose {side}_thickness_mode 'fraction' or 'conformal'.")
    if type(settings.edge_preserve_stagger) is not bool:
        raise SettingsError("Set edge_preserve_stagger to True or False.")
    for name in ("te_wedge", "thickness_shift"):
        law = getattr(settings, name)
        if type(law) is SpanLaw and any(law.values):
            # Check actual spline extrema, including those between material sections.
            roots = PPoly.from_spline(law._spline).derivative().roots(extrapolate=False)
            lo, hi = law.interval
            _check_local_law(name, law(np.r_[lo, roots[(lo < roots) & (roots < hi)], hi]))
    if not (np.isfinite(settings.min_thickness_m) and settings.min_thickness_m >= 0):
        raise SettingsError("Use a finite, nonnegative minimum thickness in metres.")


def _angles(cuts: Section) -> Section:
    angles = {
        side: np.unwrap(np.unwrap(np.arctan2(xyz[..., 1], xyz[..., 0]), axis=1), axis=0)
        for side, xyz in cuts.items()
    }
    # The named sides share the leading-edge seam, even if they cross the atan2 branch.
    delta = angles["suction"][0, 0] - angles["pressure"][0, 0]
    angles["suction"] -= 2 * np.pi * np.rint(delta / (2 * np.pi))
    return angles


def _ring(section: Section) -> NDArray:
    return np.concatenate((section["pressure"], section["suction"][:0:-1]))


def _stacking_point(ring: NDArray, stacking: Stacking) -> NDArray:
    if stacking == "centroid":
        p = ring - ring[0]
        nxt = np.roll(p, -1, axis=0)
        cross = _cross(p, nxt)
        if abs(cross.sum()) <= 64 * np.finfo(float).eps * np.ptp(p[:, :2], axis=0).prod():
            raise GeometryError("Section has zero area; use closed, nondegenerate metal.")
        return ring[0] + (cross @ (p + nxt)) / (3 * cross.sum())
    le, te = ring[np.argmin(ring[:, 0])], ring[np.argmax(ring[:, 0])]
    if stacking == "le":
        return le
    if stacking == "te":
        return te
    return le + stacking * (te - le)


def _stacking_tangent(ring, stacking, tangent):
    if stacking != "centroid":
        le, te = tangent[np.argmin(ring[:, 0])], tangent[np.argmax(ring[:, 0])]
        fraction = {"le": 0, "te": 1}[stacking] if isinstance(stacking, str) else stacking
        return le + fraction * (te - le)
    p, dp = ring - ring[0], tangent - tangent[0]
    nxt, dnxt = np.roll(p, -1, axis=0), np.roll(dp, -1, axis=0)
    area = _cross(p, nxt)
    da = _cross(dp.transpose(0, 2, 1), nxt[:, None, :])
    da += _cross(p[:, None, :], dnxt.transpose(0, 2, 1))
    offset = (area @ (p + nxt)) / (3 * area.sum())
    return tangent[0] + (
        np.einsum("i,icp->cp", area, dp + dnxt) + (p + nxt - 3 * offset).T @ da
    ) / (3 * area.sum())


def _cross(a: NDArray, b: NDArray) -> NDArray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _ray_bounds(
    ring: NDArray,
    origins: NDArray,
    directions: NDArray,
) -> tuple[NDArray, NDArray]:
    """Return all signed distances where the lines intersect the section polygon."""
    segment = np.roll(ring, -1, axis=0) - ring
    relative = ring[None, :, :] - origins[:, None, :]
    det = _cross(directions[:, None, :], segment)
    transverse = np.divide(
        _cross(relative, directions[:, None, :]),
        det,
        out=np.full_like(det, np.nan),
        where=det != 0,
    )
    along = np.divide(
        _cross(relative, segment),
        det,
        out=np.full_like(det, np.nan),
        where=(det != 0) & (transverse >= 0) & (transverse <= 1),
    )
    return along, transverse


class _CamberSplit:
    """Local normal-projection split of a sampled profile.

    NACA TR 824, Fig. 1, defines thickness ordinates normal to the mean line.
    Seed the inverse estimate with opposite-side midpoints on meridional cuts.
    The projection keeps the original correspondence of surface points.
    """

    def __init__(self, ring: NDArray) -> None:
        le, te = ring[np.argmin(ring[:, 0])], ring[np.argmax(ring[:, 0])]
        self.origin = le
        self.length = te[0] - le[0]
        if self.length <= 0:
            raise GeometryError("Section has zero conformal chord; check the baseline metal.")
        self.ring = (ring - le) / self.length
        # Avoid endpoint singularities in the thickness of a rounded nose.
        fraction = np.unique(np.r_[np.linspace(0.01, 0.99, 99), 0.005, 0.995])
        origins = np.column_stack((fraction, np.zeros_like(fraction)))
        hits, _ = _ray_bounds(self.ring, origins, np.tile((0, 1), (len(origins), 1)))
        if np.any(np.sum(np.isfinite(hits), axis=1) < 2):
            raise GeometryError("Cannot split camber and thickness; check the closed section.")
        mean = (np.nanmax(hits, axis=1) + np.nanmin(hits, axis=1)) / 2
        seed_x = np.r_[0, fraction, 1]
        seed_y = np.r_[0, mean, (te[1] - le[1]) / self.length]
        self.camber = CubicSpline(seed_x, seed_y)
        self.chord_slope = float(seed_y[-1])

    def edge_slope(self, end: int, extent: float) -> float:
        """Use the BFM blade-body stations, contracting them for a shorter support."""
        inward = 1 - 2 * end
        local = inward * _BODY_STATIONS * min(1, extent / 0.25)
        return float(np.polynomial.polynomial.polyfit(local, self.camber(end + local), 2)[1])

    def decompose(self, points: NDArray) -> tuple[NDArray, NDArray]:
        """Return local orthogonal feet and the original offsets in conformal coordinates."""
        scaled = (points - self.origin) / self.length
        grid = np.linspace(0, 1, 257)
        candidates = np.column_stack((grid, self.camber(grid)))
        _, index = cKDTree(candidates).query(scaled)
        x = grid[index]
        for _ in range(5):
            dy = self.camber(x) - scaled[:, 1]
            slope = self.camber(x, 1)
            gradient = x - scaled[:, 0] + dy * slope
            curvature = 1 + slope**2 + dy * self.camber(x, 2)
            step = gradient / np.maximum(curvature, 1)
            x = np.clip(x - np.clip(step, -0.025, 0.025), 0, 1)
        feet = self.origin + self.length * np.column_stack((x, self.camber(x)))
        return feet, points - feet

    def thickness(self, fraction: NDArray) -> NDArray:
        """Measure the nearest two polygon intersections along each camber normal."""
        camber = self.camber(fraction)
        slope = self.camber(fraction, 1)
        directions = np.column_stack((-slope, np.ones_like(slope))) / np.hypot(1, slope)[:, None]
        origins = np.column_stack((fraction, camber))
        hits, _ = _ray_bounds(self.ring, origins, directions)
        lower = np.max(np.where(hits < 0, hits, -np.inf), axis=1)
        upper = np.min(np.where(hits > 0, hits, np.inf), axis=1)
        return self.length * (upper - lower)

    @cached_property
    def thickness_profile(self) -> CubicSpline:
        x = np.linspace(0.01, 0.99, 99)
        thickness = self.thickness(x)
        valid = np.isfinite(thickness)
        return CubicSpline(np.r_[0, x[valid], 1], np.r_[0, thickness[valid], 0])

    def normal(self, x: NDArray) -> NDArray:
        slope = self.camber(x, 1)
        return np.column_stack((-slope, np.ones_like(slope))) / np.hypot(1, slope)[:, None]


def _edge_shear(
    q: NDArray,
    edge: float,
    width: float,
    inward: int,
    slope: float,
    change: float,
    q_p=None,
    change_p=None,
):
    angle = np.arctan(slope) + change
    if np.any(abs(angle) >= np.pi / 2):
        raise GeometryError("Recamber makes the metal angle leave (-pi/2, pi/2); reduce the law.")
    x = inward * (q - edge) / width
    # Integrate the slope increment from the unchanged interior towards the edge.
    # The plateau contains the blade-body angle stations. The tail is the integral
    # of the complementary quintic fade, Perlin (2002), doi:10.1145/566654.566636.
    v = np.clip((1 - x) / 0.4, 0, 1)
    integral = np.maximum(0.6 - x, 0) + 0.4 * v**4 * (2.5 - 3 * v + v**2)
    increment = np.tan(angle) - slope if change else 0.0
    shear = -inward * width * increment * integral
    if q_p is None:
        return shear
    return shear, (
        (increment * _smootherstep(v))[:, None] * q_p
        - (inward * width / np.cos(angle)**2 * integral)[:, None] * change_p
    )


def _smootherstep(u: NDArray) -> NDArray:
    u = np.clip(u, 0, 1)
    return u**3 * (10 + u * (-15 + 6 * u))


def _chord_window(x: NDArray, center: float, width: float) -> NDArray:
    left, right = min(width / 2, center), min(width / 2, 1 - center)
    return _smootherstep(1 - np.abs(x - center) / np.where(x <= center, left, right))


def _check_local_law(name, value):
    if name == "te_wedge" and np.any(np.abs(value) >= np.pi / 2):
        raise SettingsError("Set te_wedge angles strictly between -pi/2 and pi/2 radians.")
    if name == "thickness_shift" and np.any(np.abs(value) > 0.20 + 4 * np.spacing(0.20)):
        raise SettingsError("Set thickness_shift in [-0.20, 0.20].")


def _seam_window(x, seams):
    # A rounded edge's merged seam may sit slightly inboard of the axial
    # extremum. Blend opposite normal motions to zero there over the turnback.
    weight = np.ones_like(x)
    for end, stations in enumerate(seams):
        for seam in stations:
            width = min(2 * abs(seam - end), 0.02)
            distance = np.abs(x - seam)
            weight *= _smootherstep(distance / width) if width else distance != 0
    return weight


def _nose_weight(points, extent):
    """Blend in side arc, which stays regular through an axial turnback."""
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if length[-1] <= 0:
        raise GeometryError("Cannot blend a nose on a zero-length blade side.")
    return _smootherstep(2 * (length / length[-1]) / extent - 1)


def _local_shape(settings, split, side, points, x, increments, seams, cut_te, inc_p=None):
    def active(name):
        return increments[name] or (inc_p is not None and name in inc_p)

    side_name = f"{side}_thickness"
    scale = increments["thickness_scale"]
    le, te = increments["le_thickness"], increments["te_thickness"]
    wedge, shift = increments["te_wedge"], increments["thickness_shift"]
    side_value = increments[side_name]
    side_mode = getattr(settings, f"{side}_thickness_mode")
    center, width = getattr(settings, f"{side}_center"), getattr(settings, f"{side}_width")
    window = _chord_window(x, center, width) if active(side_name) else 0.0
    if inc_p is not None:
        n = len(next(iter(inc_p.values())))
        scale_p = np.broadcast_to(inc_p.get("thickness_scale", 0.0), (len(x), n)).astype(float)
        delta_p = np.zeros((*points.shape, n))
    if active(side_name) and side_mode == "fraction":
        shape = 1 if center == 0.5 and width >= 1 - 1e-12 else window
        shape = shape * _seam_window(x, seams[:1] if cut_te else seams)
        scale += side_value * shape
        if inc_p is not None:
            scale_p += shape[:, None] * inc_p.get(side_name, 0)
    if active("le_thickness"):
        shape = _smootherstep(1 - x / settings.le_thickness_extent)
        scale += le * shape
        if inc_p is not None:
            scale_p += shape[:, None] * inc_p.get("le_thickness", 0)
    if active("te_thickness"):
        shape = _smootherstep(1 - (1 - x) / settings.te_thickness_extent)
        scale += te * shape
        if inc_p is not None:
            scale_p += shape[:, None] * inc_p.get("te_thickness", 0)
    if np.any(1 + scale <= 0):
        raise GeometryError("Combined normal thickness factor must be positive; reduce thinning.")

    outward = active("te_wedge") or active("thickness_shift") or (
        active(side_name) and side_mode == "conformal"
    )
    blend = settings.nose_mode != "normal" and any(
        active(name) for name in ("thickness_scale", "le_thickness", "thickness_shift")
    )
    weight = _nose_weight(points, settings.nose_extent) if blend else None
    delta = np.zeros_like(points)
    if np.any(scale) or outward or (inc_p is not None and np.any(scale_p)):
        feet, offsets = split.decompose(points)
        delta += np.asarray(scale)[..., None] * offsets
        if inc_p is not None:
            delta_p += offsets[..., None] * scale_p[:, None, :]
        if blend and (active("thickness_scale") or active("le_thickness")):
            # Replace only the symmetric increment. A single linear map on
            # both sides avoids a jump when the nearest camber foot changes.
            edge = points - points[0] if settings.nose_mode == "similarity" else 0.0
            envelope = _smootherstep(1 - x / settings.le_thickness_extent)
            if settings.nose_mode == "similarity" and 1 + increments["thickness_scale"] + le <= 0:
                raise GeometryError("The leading-edge similarity factor must be positive.")
            for key, normal in (("thickness_scale", offsets),
                                ("le_thickness", envelope[:, None] * offsets)):
                correction = (1 - weight)[:, None] * (edge - normal)
                delta += increments[key] * correction
                if inc_p is not None and key in inc_p:
                    delta_p += correction[..., None] * inc_p[key]
    if outward:
        # Determine which side of the camber the named surface occupies. The
        # interior vote avoids endpoint projections that fall on the seam.
        feet_x = (feet[:, 0] - split.origin[0]) / split.length
        normal_offsets = np.sum(offsets * split.normal(feet_x), axis=1)
        interior = (x > 0.2) & (x < 0.8)
        sign = np.sign(np.sum(normal_offsets[interior] if interior.any() else normal_offsets))
        amount = np.zeros_like(x)
        if inc_p is not None:
            amount_p = np.zeros_like(scale_p)
        if active("thickness_shift"):
            shift = np.clip(shift, -0.20, 0.20)
            xi = x - 4 * shift * x * (1 - x)
            support = weight if blend else 1.0
            amount += 0.5 * support * (split.thickness_profile(xi) - split.thickness_profile(x))
            if inc_p is not None:
                shape = -2 * support * x * (1 - x) * split.thickness_profile(xi, 1)
                amount_p += shape[:, None] * inc_p.get("thickness_shift", 0)
        if side_mode == "conformal":
            amount += side_value * window
            if inc_p is not None:
                amount_p += np.asarray(window)[..., None] * inc_p.get(side_name, 0)
        seam_weight = _seam_window(x, seams)
        amount *= seam_weight
        if inc_p is not None:
            amount_p *= seam_weight[:, None]
        if active("te_wedge"):
            extent = settings.te_wedge_extent
            # An oblique cut has two different aft endpoints. Retain the
            # common merge station and zero wedge motion at each cap vertex.
            end = x[-1] if cut_te else 1.0
            support = end - (1 - extent)
            if support > 0:
                u = np.clip((end - x) / support, 0, 1)
                shape = split.length * support * u * (1 - u)**3
                shape *= _seam_window(x, seams[:1] if cut_te else seams)
                amount += np.tan(wedge / 2) * shape
                if inc_p is not None:
                    amount_p += (shape * (0.5 / np.cos(wedge / 2)**2))[:, None] * inc_p.get(
                        "te_wedge", 0
                    )
        normal = sign * split.normal(x)
        delta += amount[:, None] * normal
        if inc_p is not None:
            delta_p += normal[..., None] * amount_p[:, None, :]
    if active("camber_bump"):
        bump = increments["camber_bump"]
        window = _chord_window(x, settings.camber_center, settings.camber_width)
        window *= _seam_window(x, seams)
        slope = split.chord_slope
        shape = (split.length * window / np.hypot(1, slope))[:, None] * [-slope, 1]
        delta += bump * shape
        if inc_p is not None:
            delta_p += shape[..., None] * inc_p.get("camber_bump", 0)
    return delta if inc_p is None else (delta, delta_p)


def _shape_increment_with_jacobian(
    settings, section, pivot, increments, d_inc_dp, cut_te, section_p=None, pivot_p=None,
):
    return _shape_increment(
        settings, section, pivot, increments, cut_te, d_inc_dp, section_p, pivot_p
    )


def _shape_increment(
    settings, section, pivot, increments, cut_te, inc_p=None, section_p=None, pivot_p=None,
):
    def active(name):
        return increments[name] or (inc_p is not None and name in inc_p)

    stagger = increments["stagger"]
    scale = increments["thickness_scale"]
    dle, dte = increments["recamber_le"], increments["recamber_te"]
    if scale <= -1:
        raise GeometryError("Thickness factor 1 + thickness_scale must be positive.")
    for name in ("te_wedge", "thickness_shift"):
        _check_local_law(name, increments[name])
    local = any(active(name) for name in LOCAL_SHAPE_LAWS)
    le_shift, te_shift = increments["le_shift"], increments["te_shift"]
    shifting = active("le_shift") or active("te_shift")
    shearing = active("recamber_le") or active("recamber_te")
    ring = _ring(section) if local or shearing or shifting else None
    split = _CamberSplit(ring) if local or shearing else None
    if local:
        chord_x = {side: np.clip((p[:, 0] - split.origin[0]) / split.length, 0, 1)
                   for side, p in section.items()}
        seams = tuple(np.unique([x[i] for x in chord_x.values()]) for i in (0, -1))
    if shifting:
        le_idx, te_idx = np.argmin(ring[:, 0]), np.argmax(ring[:, 0])
        le, te = ring[le_idx], ring[te_idx]
        length = te[0] - le[0]
        if length <= 0:
            raise GeometryError("Section has zero conformal chord; check the baseline metal.")
        rise = te[1] - le[1]
        if settings.edge_preserve_stagger and abs(np.arctan2(rise, length)) >= np.pi / 2:
            raise GeometryError("Use a chord angle in (-pi/2, pi/2) for edge shifts.")
        if section_p is not None:
            le_p, te_p = _ring(section_p)[[le_idx, te_idx]]
            length_p, rise_p = te_p - le_p
    c, s = -2 * np.sin(stagger / 2) ** 2, np.sin(stagger)
    changes, tangent = {}, {}
    if inc_p is not None:
        n = len(next(iter(inc_p.values())))
        rotation = np.array([[np.cos(stagger), -s], [s, np.cos(stagger)]])
        rotation_p = np.array([[-s, -np.cos(stagger)], [np.cos(stagger), -s]])
    for side, points in section.items():
        delta = np.zeros_like(points)
        if inc_p is not None:
            dp = np.zeros((*points.shape, n))
        if split is not None:
            if local:
                shaped = _local_shape(settings, split, side, points, chord_x[side],
                                      increments, seams, cut_te, inc_p)
                if inc_p is None:
                    delta = shaped
                else:
                    delta, dp = shaped
            for end, (extent, angle) in enumerate(
                ((settings.le_extent, dle), (settings.te_extent, dte))
            ):
                name = ("recamber_le", "recamber_te")[end]
                if active(name):
                    edge = split.origin[0] + end * split.length
                    shear = _edge_shear(
                        points[:, 0] + delta[:, 0],
                        edge,
                        extent * split.length,
                        1 - 2 * end,
                        split.edge_slope(end, extent),
                        angle,
                        None if inc_p is None else dp[:, 0, :],
                        None if inc_p is None else inc_p.get(name, 0),
                    )
                    if inc_p is None:
                        delta[:, 1] += shear
                    else:
                        delta[:, 1] += shear[0]
                        dp[:, 1, :] += shear[1]
        lever = points + delta - pivot
        delta += np.column_stack(
            (c * lever[:, 0] - s * lever[:, 1], s * lever[:, 0] + c * lever[:, 1])
        )
        if inc_p is not None:
            dp = rotation @ dp + (lever @ rotation_p.T)[..., None] * inc_p.get("stagger", 0)
            if section_p is not None:
                r_minus_i = np.array([[c, -s], [s, c]])
                dp += r_minus_i @ (section_p[side] - pivot_p)
        if shifting:
            x = np.clip((points[:, 0] - le[0]) / length, 0, 1)
            edge = le_shift + x * (te_shift - le_shift)
            delta[:, 0] += edge
            if settings.edge_preserve_stagger:
                delta[:, 1] += edge * (rise / length)
            if inc_p is not None:
                edge_p = (1 - x[:, None]) * inc_p.get("le_shift", 0)
                edge_p = edge_p + x[:, None] * inc_p.get("te_shift", 0)
                if section_p is not None:
                    x_p = (section_p[side][:, 0, :] - le_p[0] - x[:, None] * length_p) / length
                    edge_p += (te_shift - le_shift) * x_p
                dp[:, 0, :] += edge_p
                if settings.edge_preserve_stagger:
                    dp[:, 1, :] += edge_p * (rise / length)
                    if section_p is not None:
                        dp[:, 1, :] += edge[:, None] * (rise_p - rise / length * length_p) / length
        changes[side] = delta.T
        if inc_p is not None:
            tangent[side] = dp
    return changes if inc_p is None else (changes, tangent)


def _self_intersects(ring: NDArray) -> bool:
    # Discard coincident adjacent vertices at rounded or closed seams.
    eps = 64 * np.finfo(float).eps * np.max(np.ptp(ring, axis=0))
    ring = ring[np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1) > eps]
    if len(ring) < 3:
        return True
    tip = np.roll(ring, -1, axis=0)
    low, high = np.minimum(ring, tip), np.maximum(ring, tip)
    overlap = (
        (low[:, None, 0] <= high[None, :, 0])
        & (low[None, :, 0] <= high[:, None, 0])
        & (low[:, None, 1] <= high[None, :, 1])
        & (low[None, :, 1] <= high[:, None, 1])
    )
    i, j = np.where(np.triu(overlap, k=2))
    keep = (i != 0) | (j != len(ring) - 1)
    a, b, c, d = ring[i[keep]], tip[i[keep]], ring[j[keep]], tip[j[keep]]
    return bool(
        np.any(
            (_cross(b - a, c - a) * _cross(b - a, d - a) <= 0)
            & (_cross(d - c, a - c) * _cross(d - c, b - c) <= 0)
        )
    )


def _validate_section(section: Section, stream: StreamSurface, minimum: float) -> None:
    ring = _ring(section)
    if _self_intersects(ring):
        raise GeometryError("Modified section self-intersects; reduce the shape increments.")
    _stacking_point(ring, "centroid")
    split = _CamberSplit(ring)
    fraction = np.linspace(0.05, 0.95, 21)
    z = stream.z_at_mprime(split.origin[0] + split.length * fraction)
    thickness = split.thickness(fraction) * np.interp(z, stream.z, stream.r)
    if not np.all(np.isfinite(thickness) & (thickness > 0) & (thickness >= minimum)):
        raise GeometryError(
            f"Section minimum normal thickness does not meet {minimum:.6g} m; "
            "reduce recamber or increase the thickness scale."
        )


def _validate_row(
    machine: AxialMachine,
    row: BladeRow,
    span: NDArray,
    chord: NDArray,
    minimum: float,
) -> None:
    # The material map uses these section operators. Resolve the row stream at call time.
    from ._clearances import _section_stream

    cuts = {s: span_cut(row, s, chord[None, :], span[:, None])[0] for s in SIDES}
    angles = _angles(cuts)
    tolerance_m = 1e-11  # Match the existing span-cut boundary bracket tolerance.
    for side, xyz in cuts.items():
        z, r = xyz[..., 2], np.hypot(xyz[..., 0], xyz[..., 1])
        if np.any(r < machine.hub(z) - tolerance_m) or np.any(r > machine.shroud(z) + tolerance_m):
            raise GeometryError(f"{row.name}/{side}: fitted section leaves the physical channel.")
    for i, eta in enumerate(span):
        try:
            stream = _section_stream(row, float(eta))
            section = {
                s: np.column_stack((stream.coordinates(cuts[s][i, :, 2])[1], angles[s][i]))
                for s in SIDES
            }
            _validate_section(section, stream, minimum)
        except GeometryError as exc:
            raise GeometryError(f"{row.name}, fitted span {eta:.6f}: {exc}") from exc
