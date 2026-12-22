# SPDX-License-Identifier: MIT
"""Angle-controlled restacking of two adjacent rows of an axial machine."""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import roots_legendre

from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry.machine import Machine as GeometrySource
from paraturbo.geometry.model import BladeRow


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise SettingsError(f"{name} must be a finite real scalar.")


def _ramp(t: NDArray) -> NDArray:
    """Cubic-flat join. Integral of the quintic smoothstep, linear past the wall."""
    q = np.clip(t, 0, 1)
    return q**4 * (2.5 + q * (q - 3)) + np.maximum(t - 1, 0)


def _span(x: ArrayLike) -> NDArray:
    """Do not clamp raw extension stations outside the running metal."""
    t = np.asarray(x)
    if t.dtype.kind not in "iuf" or not np.isfinite(t).all():
        raise SettingsError("Supply finite real relative heights.")
    return t.astype(float, copy=False)


@dataclass(frozen=True, slots=True)
class StackingLaw:
    """A sweep angle and two end bow angles on the baseline span scale.

    Parameters
    ----------
    sweep_deg : float
        Positive moves the first row tip upstream relative to midspan.
        tan(sweep_deg) is minus the added axial slope per reference height.
    bow_deg, tip_bow_deg : float
        Positive moves the second row ends towards its labelled suction side.
        The tip angle defaults to the hub angle. Angles are *increments*.
    sweep_span, bow_span : float
        Fractions of metal height at the tip and at each end, respectively.
    spacing : {'mean', 'matched', 'datum'}
        Remove the mean of the shift, also move the downstream row by the
        same shift at each height, or fix the first row below sweep onset.
        These are identities of the continuous map. Check re-lofted metal.

    Examples
    --------
    >>> law = StackingLaw(sweep_deg=15, bow_deg=-10)
    >>> bool(law.axial([0, 1], 0.08)[1] < 0)
    True
    """

    sweep_deg: float = 0
    bow_deg: float = 0
    tip_bow_deg: float | None = None
    sweep_span: float = 0.20
    bow_span: float = 0.30
    spacing: Literal["mean", "matched", "datum"] = "mean"

    def __post_init__(self):
        """Reject overlapping bow supports and singular angle conventions."""
        for name in ("sweep_deg", "bow_deg", "tip"):
            angle = getattr(self, name)
            _finite(angle, name)
            if abs(angle) >= 90:
                raise SettingsError(f"{name} must lie strictly between -90 and 90 degrees.")
        _finite(self.sweep_span, "sweep_span")
        _finite(self.bow_span, "bow_span")
        if not 0 < self.sweep_span <= 1 or not 0 < self.bow_span <= 0.5:
            raise SettingsError("Use sweep_span in (0, 1] and bow_span in (0, 0.5].")
        if self.spacing not in ("mean", "matched", "datum"):
            raise SettingsError("Choose spacing='mean', 'matched' or 'datum'.")

    @property
    def tip(self) -> float:
        """Resolved second-row tip angle, in degrees."""
        return self.bow_deg if self.tip_bow_deg is None else self.tip_bow_deg

    def axial(self, eta: ArrayLike, height_m: float) -> NDArray:
        """Return axial travel [m]. The integrated end ramp has mean width / 7."""
        _finite(height_m, "height_m")
        if height_m <= 0:
            raise SettingsError("Use a positive reference height in metres.")
        w = self.sweep_span
        f = _ramp((_span(eta) - (1 - w)) / w)
        datum = 0 if self.spacing == "datum" else w / 7
        return -height_m * w * np.tan(np.deg2rad(self.sweep_deg)) * (f - datum)

    def azimuth(self, eta: ArrayLike, radii_m: tuple[float, float], suction: int) -> NDArray:
        """Return signed rotation [rad] using the corresponding end radius at each end."""
        r0, r1 = radii_m
        for r in radii_m:
            _finite(r, "radius")
        if not 0 < r0 < r1 or isinstance(suction, bool) or suction not in (-1, 1):
            raise SettingsError("Use increasing positive reference radii and a +1/-1 side.")
        w = self.bow_span
        x = _span(eta)
        hub = np.tan(np.deg2rad(self.bow_deg)) * _ramp((w - x) / w) / r0
        tip = np.tan(np.deg2rad(self.tip)) * _ramp((x - (1 - w)) / w) / r1
        return suction * (r1 - r0) * w * (hub + tip)


@dataclass(frozen=True, slots=True, eq=False)
class _Frame:
    row: BladeRow
    radii: tuple[float, float]

    @property
    def height(self) -> float:
        return self.radii[1] - self.radii[0]

    def eta(self, xyz: NDArray) -> NDArray:
        z = xyz[..., 2]
        h = self.row.hub(z)
        return (np.hypot(xyz[..., 0], xyz[..., 1]) - h) / (self.row.casing(z) - h)


@dataclass(frozen=True, slots=True)
class Compensation:
    """Secondary changes to restore two aspect ratios and mean axial spacing.

    Parameters
    ----------
    offset_m : float
        Translate the downstream row at fixed metal height, in metres.
    slopes_rad_m, centers_m : pair of floats
        Add slope * (z - center) to azimuth for the respective row. This
        changes the metal angles and must be reported in a controlled study.

    Examples
    --------
    >>> Compensation().offset_m
    0.0
    """

    offset_m: float = 0.0
    slopes_rad_m: tuple[float, float] = (0.0, 0.0)
    centers_m: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        """Own the tuples and require finite SI values."""
        _finite(self.offset_m, "offset_m")
        for field in ("slopes_rad_m", "centers_m"):
            items = tuple(getattr(self, field))
            if len(items) != 2:
                raise SettingsError(f"Use one value per blade row for {field}.")
            for x in items:
                _finite(x, field)
            object.__setattr__(self, field, items)


def _reference_edges(model, index, span):
    # Prescribed stencils for repeatable restacking coefficients. Keep the
    # batch convention of previous design files. Use independent samples for
    # off-grid checks and comparisons between grids of different densities.
    return model.xyz(index, span=span, chord=[0, 1], independent=False)


def _dimensions(model, indices, rule):
    s, w = rule
    stats = []
    for i in indices:
        a, b = _reference_edges(model, i, s).mean(axis=0).transpose(1, 0, 2)
        ends = _reference_edges(model, i, [0, 1]).mean(axis=0)
        height = np.diff(np.hypot(ends[..., 0], ends[..., 1]).mean(axis=1)).item()
        chord = np.linalg.norm(b - a, axis=-1)
        if np.min(chord) <= 0 or height <= 0:
            raise GeometryError("Need distinct edges and positive blade height.")
        # A phase gradient k gives dc/dk = r0 r1 sin(theta1 - theta0) (z1 - z0) / c.
        rate = (a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]) * (b[:, 2] - a[:, 2]) / chord
        stats.append([height, w @ chord, w @ rate, w @ a[:, 2], w @ b[:, 2]])
    return np.asarray(stats).T


class StageStacking:
    """Prepare the metal-height coordinates of an axial stage once.

    Parameters
    ----------
    source : GeometrySource
        A template from pt.read with positive radii, unambiguous side labels,
        one body per selected row and constant LE/TE end clearances.
    rotor, stator : int or str
        Adjacent row indices or names, upstream first. The caller chooses the
        rows explicitly. No rotation speed is inferred or changed.

    Notes
    -----
    Heights use the running walls, offset by the specified clearances.
    Reference radii are the LE/TE averages on the trimmed baseline. An axial
    move retains metal height and follows the walls. An azimuthal move is a
    rotation about +Z. Offsets act on original vertices in SI units.

    Examples
    --------
    >>> import paraturbo as pt
    >>> source = pt.read(pt.data_path("stage35/stage35.geomTurbo"))
    >>> stage = StageStacking(source)
    >>> moved = stage.apply(StackingLaw(sweep_deg=15, bow_deg=-10))
    >>> [row.blade_count for row in moved.rows]
    [36, 46]
    """

    def __init__(self, source: GeometrySource, rotor: int | str = 0, stator: int | str = 1):
        """Cache the baseline machine for repeated independent trials."""
        if not isinstance(source, GeometrySource):
            raise SettingsError("Use a sectional source from pt.read().")
        pair = (source.row(rotor), source.row(stator))
        indices = tuple(source.rows.index(r) for r in pair)
        if indices[1] != indices[0] + 1:
            raise SettingsError("Select adjacent rows with the upstream row first.")
        for row in pair:
            if len(row.bodies) != 1:
                raise GeometryError("Select single-body rows for this stage transform.")
            for width in (row.body().hub_gap_m, row.body().tip_gap_m):
                if width and width[0] != width[1]:
                    raise GeometryError("This offset transport requires constant end gaps.")
        self.source = source
        self.indices = indices
        self.machine = source.build()

        def frame(i):
            row = self.machine.rows[i]
            p = _reference_edges(self.machine, i, [0, 1])
            a, b = np.hypot(p[..., 0], p[..., 1]).mean(axis=(0, 2))
            if not 0 < a < b:
                raise GeometryError("Expected positive, ordered metal radii.")
            return _Frame(row, (float(a), float(b)))

        self.rotor, self.stator = map(frame, indices)
        if self.stator.row.label_side != self.stator.row.suction_side:
            raise GeometryError("Resolve the stator suction-side label before prescribing bow.")

    def transform(
        self,
        points: ArrayLike,
        law: StackingLaw,
        *,
        downstream: bool = False,
        inverse: bool = False,
        correction: Compensation = Compensation(),
    ) -> NDArray:
        """Map points (..., 3) in metres on either row, including extension stations."""
        if not isinstance(law, StackingLaw):
            raise SettingsError("Use a StackingLaw.")
        p = np.asarray(points)
        if (
            p.dtype.kind not in "iuf"
            or p.shape[-1:] != (3,)
            or not np.isfinite(p).all()
            or np.any(np.hypot(p[..., 0], p[..., 1]) <= 0)
        ):
            raise GeometryError("Supply finite real XYZ points off the axis.")
        frame = self.stator if downstream else self.rotor
        sweep = law.sweep_deg != 0 and (not downstream or law.spacing == "matched")
        extra = correction.offset_m if downstream else 0.0
        index = int(downstream)
        shear = correction.slopes_rad_m[index]
        move = sweep or extra != 0
        turn = (downstream and (law.bow_deg != 0 or law.tip != 0)) or shear != 0
        q = p.astype(float, copy=True)
        if not (move or turn):
            return q
        eta = frame.eta(p)
        direction = -1 if inverse else 1
        if move:
            q[..., 2] += direction * ((law.axial(eta, self.rotor.height) if sweep else 0) + extra)
            z = q[..., 2]
            h = frame.row.hub(z)
            r = h + eta * (frame.row.casing(z) - h)
            if np.any(r <= 0):
                raise GeometryError("Shifted span reaches the axis. Reduce sweep.")
            q[..., :2] *= (r / np.hypot(p[..., 0], p[..., 1]))[..., None]
        if turn:
            z = p[..., 2] if inverse else q[..., 2]
            a = shear * (z - correction.centers_m[index])
            if downstream:
                a = a + law.azimuth(eta, frame.radii, frame.row.suction_side)
            a = direction * a
            x, y = q[..., 0].copy(), q[..., 1].copy()
            c, s = np.cos(a), np.sin(a)
            q[..., 0], q[..., 1] = c * x - s * y, s * x + c * y
        return q

    def apply(
        self, law: StackingLaw, *, correction: Compensation = Compensation()
    ) -> GeometrySource:
        """Restack native sections from the same baseline, without compounding edits."""
        if not isinstance(law, StackingLaw):
            raise SettingsError("Use a StackingLaw.")
        rows = list(self.source.rows)
        changed = False
        for i in self.indices:
            downstream = i == self.indices[1]
            active = law.sweep_deg and (not downstream or law.spacing == "matched")
            active = (
                active
                or correction.slopes_rad_m[int(downstream)]
                or (downstream and correction.offset_m)
            )
            if not active and not (downstream and (law.bow_deg or law.tip)):
                continue
            row = rows[i]
            b = row.body()
            parts = (*b.suction, *b.pressure)
            all_xyz = self.transform(
                np.concatenate(parts), law, downstream=downstream, correction=correction
            )
            blocks = np.split(all_xyz, np.cumsum([len(p) for p in parts[:-1]]))
            n = len(b.suction)
            new = replace(b, suction=tuple(blocks[:n]), pressure=tuple(blocks[n:]))
            rows[i] = replace(row, bodies=(new,))
            changed = True
        if not changed:
            return self.source
        return replace(self.source, rows=tuple(rows), modified=True)

    def compensate(self, law: StackingLaw, *, order: int = 96) -> Compensation:
        """Restore mean spacing and height / mean spatial chord on re-lofted rows.

        Parameters
        ----------
        law : StackingLaw
            Offset law. Use matched spacing to control local gaps as well.
        order : int
            Number of Gauss points across the metal height.

        Notes
        -----
        Treat this as a separate experiment. The correction can change
        stagger and metal angles. Re-evaluate the actual loft at every step
        because re-trimming is not part of the scalar chord derivative.
        """
        if not isinstance(law, StackingLaw):
            raise SettingsError("Supply a StackingLaw.")
        if isinstance(order, bool) or not isinstance(order, int) or order < 2:
            raise SettingsError("Use an integer integration order of at least two.")
        if not (law.sweep_deg or law.bow_deg or law.tip):
            return Compensation()
        s, w = roots_legendre(order)
        rule = ((s + 1) * 0.5, w * 0.5)
        height, chord, _, le, te = _dimensions(self.machine, self.indices, rule)
        gap = le[1] - te[0]
        target = height / chord
        control = Compensation(centers_m=tuple(0.5 * (le + te)))
        for _ in range(8):
            model = self.apply(law, correction=control).build()
            h, c, derivative, leading, trailing = _dimensions(model, self.indices, rule)
            dz = gap - (leading[1] - trailing[0])
            residual = h / c / target - 1
            if abs(dz) <= 1e-11 and np.max(np.abs(residual)) <= 1e-10:
                return control
            active = np.abs(residual) > 1e-12
            if np.any(active & (np.abs(derivative) <= np.finfo(float).eps * c**2)):
                raise GeometryError("Axial chord has no first-order response to angle correction.")
            step = np.divide(h / target - c, derivative, out=np.zeros(2), where=active)
            control = replace(
                control,
                offset_m=control.offset_m + dz,
                slopes_rad_m=tuple(control.slopes_rad_m + step),
            )
        raise GeometryError("Aspect and gap correction did not converge. Inspect stagger and gaps.")
