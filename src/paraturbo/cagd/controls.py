# SPDX-License-Identifier: MIT
"""Intrinsic control-net operations. The material parameterization stays fixed."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from paraturbo.errors import GeometryError, SettingsError

from .skin import Skin, _embed_jvp, _embed_vjp, cartesian
from .spline import _array, _frozen


@dataclass(frozen=True, eq=False)
class Net:
    """Coordinates of an intrinsic control cage and pole displacement generators.

    Parameters
    ----------
    skin : Skin
        The reference chart. Greville stations label physical control points,
        not necessarily interpolating surface points.

    Examples
    --------
    >>> # net = Net(skin)
    >>> # moved = skin.with_delta(net.translate(sweep=-.001*net.s**3))
    """

    skin: Skin

    @cached_property
    def s(self):
        """Greville material span fractions, shape (ns, 1)."""
        return _frozen(self.skin.surface.span.greville[:, None])

    @cached_property
    def t(self):
        """Greville contour coordinates, shape (1, nu)."""
        return _frozen(self.skin.surface.chord.greville[None, :])

    @cached_property
    def u(self):
        """Side fractions measured from the leading edge, clamped at the cap."""
        return _frozen(np.minimum(1, np.minimum(self.t, self.skin.end - self.t)))

    @property
    def poles(self):
        """Reference (z, r, theta) coordinates."""
        return self.skin.surface.control

    @cached_property
    def edges(self):
        """Spanwise leading poles and the midpoint of the two trailing traces."""
        chord = self.skin.surface.chord
        end = chord.matrix([1.0, self.skin.end - 1.0])
        w = self.skin.surface.weights
        edges = np.einsum("aj,ijd->iad", end, self.poles * w[..., None])
        edges /= (w @ end.T)[..., None]
        return self.poles[:, :1], _frozen(edges.mean(axis=1, keepdims=True))

    @cached_property
    def vector(self):
        """Trailing minus leading pole in the meridional plane, in metres."""
        a, b = self.edges
        return _frozen((b - a)[..., :2])

    @cached_property
    def chord(self):
        """Meridional chord magnitude in m at each span pole."""
        c = np.linalg.norm(self.vector, axis=-1)
        if np.any(c <= 0):
            raise GeometryError("Coincident projected edges need an explicit sweep direction.")
        return _frozen(c)

    @cached_property
    def direction(self):
        """Unit downstream meridional chord, including a radial outlet."""
        return _frozen(self.vector / self.chord[..., None])

    @cached_property
    def reference_radius(self):
        """Mean of the two edge radii, in m."""
        a, b = self.edges
        return _frozen(0.5 * (a + b)[..., 1])

    def _field(self, value):
        v = value(self.s, self.u) if callable(value) else value
        try:
            return np.broadcast_to(_array(v, "pole field"), self.poles.shape[:-1])
        except ValueError as exc:
            raise SettingsError("Broadcast a scalar or field to (span pole, chord pole).") from exc

    def translate(self, *, sweep=0.0, lean=0.0, transverse=0.0):
        """Return pole increments for downstream and cross-stream m, and +theta rad.

        Values can be broadcastable arrays or callables of Greville (s, u).
        Transverse displacement points to the left in the (z, r) plane.
        """
        ds, dt, dh = map(self._field, (sweep, lean, transverse))
        z, r = np.moveaxis(self.direction, -1, 0)
        return np.stack((z * ds - r * dh, r * ds + z * dh, dt), axis=-1)

    def twist(self, angle, *, pivot=0.5):
        """Return a pole rotation in the local (meridional, r_ref theta) plane.

        This is a section design operation. Use Spindle for a rigid XYZ rotation.
        """
        if not 0 <= pivot <= 1:
            raise SettingsError("Place the pitch axis between the leading and trailing edges.")
        a, b = self.edges
        line = a + pivot * (b - a)
        v = self.poles - line
        x = np.sum(v[..., :2] * self.direction, axis=-1)
        y = v[..., 2] * self.reference_radius
        angle = self._field(angle)
        s, d = np.sin(angle), -2 * np.sin(angle / 2) ** 2
        return self.translate(sweep=d * x - s * y, lean=(s * x + d * y) / self.reference_radius)

    def thickness(self, fraction, *, side="both"):
        """Scale the angular half-thickness about the mean of corresponding side traces.

        A single-side edit vanishes at both ends. The finite cap maintains a
        continuous connection. This operation controls pitchwise thickness.
        """
        if side not in ("pressure", "suction", "both"):
            raise SettingsError("Use pressure, suction or both.")
        return self._thickness(self.poles, fraction, side)

    def _thickness(self, poles, fraction, side):
        """Apply the linear angular thickness field to poles or tangent fields."""
        y = self.skin.surface
        k = self.u[0]
        t = y.chord.matrix(np.r_[k, self.skin.end - k])
        w = y.weights
        angles = ((poles[..., 2] * w) @ t.T) / (w @ t.T)
        p, s = np.split(angles, 2, axis=-1)
        offset = (s - p) * 0.5 * self._field(fraction)
        orientation = np.where(
            self.t <= 1, -1.0, np.where(self.t >= self.skin.end - 1, 1.0, 2 * self.t - 3)
        )
        if side != "both":
            orientation = np.where(
                orientation == (-1 if side == "pressure" else 1), orientation, 0.0
            )
            offset = np.where(self.u == 1, 0.0, offset)
        change = np.zeros_like(poles)
        change[..., 2] = orientation * offset
        return change

    def lattice(self, displacement, *, domain="contour"):
        """Return a tensor Bernstein FFD sampled on the intrinsic pole cage.

        Parameters
        ----------
        displacement : array_like, shape (n_span, n_columns, 3)
            Lattice displacements in m, m and rad.
        domain : {"contour", "chord"}
            Contour traverses the complete pressure-cap-suction path and
            requires matching first and last columns. Chord uses the same
            leading-to-trailing law on both sides. Every finite trailing cap
            pole then uses the last column. A zero last column fixes the cap.

        Notes
        -----
        Distinct chord parameters and rational weights can still change
        thickness between the edges. Check the deformed section and end caps.
        """
        from scipy.special import comb

        d = _array(displacement, "control lattice")
        if domain not in ("contour", "chord"):
            raise SettingsError("Choose domain='contour' or 'chord'.")
        if d.ndim != 3 or d.shape[-1] != 3 or min(d.shape[:2]) < 2:
            raise SettingsError("Use a lattice shaped (ns >= 2, nu >= 2, 3).")
        if domain == "contour" and np.any(d[:, 0] != d[:, -1]):
            raise GeometryError("Tie the first and last FFD columns at the leading edge.")

        def matrix(x, n):
            j = np.arange(n)
            return comb(n - 1, j) * x[:, None] ** j * (1 - x[:, None]) ** (n - 1 - j)

        a = matrix(self.s[:, 0], d.shape[0])
        axis = self.u[0] if domain == "chord" else self.t[0] / self.skin.end
        b = matrix(axis, d.shape[1])
        return np.einsum("si,ijd,uj->sud", a, d, b, optimize=True)

    def scale_chord(self, factor, *, pivot: float = 0.5):
        """Scale meridional and pitchwise chord about ``pivot`` by ``factor``."""
        if not 0 <= pivot <= 1:
            raise SettingsError("Place the chord pivot between leading and trailing edges.")
        a, b = self.edges
        line = a + pivot * (b - a)
        v = self.poles - line
        x = np.sum(v[..., :2] * self.direction, axis=-1)
        f = self._field(factor)
        return self.translate(sweep=f * x, lean=f * v[..., 2])

    def metal_angle(self, angle, *, end: str = "leading", extent: float = 0.3):
        """Modify leading or trailing camber metal angle with compact Hermite support."""
        if end not in ("leading", "trailing") or not 0 < extent <= 1:
            raise SettingsError("Choose end='leading'|'trailing' and extent in (0, 1].")
        u = self.u
        if end == "leading":
            t = np.clip(u / extent, 0.0, 1.0)
            w = np.where(u < extent, u * (1.0 - t) ** 2, 0.0)
        else:
            d = 1.0 - u
            t = np.clip(d / extent, 0.0, 1.0)
            w = np.where(d < extent, -d * (1.0 - t) ** 2, 0.0)
        rate = self._field(angle)
        return self.translate(lean=rate * self.chord * w / self.reference_radius)

    def le_radius(self, fraction):
        """Apply Kulfan nose-radius thickness mode sqrt(u) * (1 - u)^3."""
        u = self.u
        mode = np.sqrt(np.clip(u, 0.0, 1.0)) * (1.0 - u) ** 3
        mode = mode / np.max(np.where(u < 1, mode, 0.0) + 1e-30)
        return self.thickness(self._field(fraction) * mode)

    def te_thickness(self, fraction):
        """Scale trailing-edge thickness smoothly with u^2 * (3 - 2u) on open TE."""
        if not self.skin.has_cap:
            raise GeometryError("Trailing-edge thickness requires an open/capped trailing edge.")
        u = self.u
        w = u * u * (3.0 - 2.0 * u)
        return self.thickness(self._field(fraction) * w)

    def shift_thickness_peak(self, shift):
        """Redistribute chordwise thickness via u(1-u)(1-2u) without moving LE/TE."""
        u = self.u
        mode = u * (1.0 - u) * (1.0 - 2.0 * u)
        mode = mode / max(float(np.max(np.abs(mode))), 1e-30)
        return self.thickness(self._field(shift) * mode)

    def wedge(self, angle, *, extent: float = 0.3):
        """Adjust trailing-edge wedge half-angle using localized cubic slope control."""
        if not 0 < extent <= 1:
            raise SettingsError("Use wedge extent in (0, 1].")
        u = self.u
        d = 1.0 - u
        t = np.clip(d / extent, 0.0, 1.0)
        w = np.where(d < extent, d * (1.0 - t) ** 2, 0.0)
        rate = self._field(angle)
        delta_theta = rate * self.chord * w / self.reference_radius
        orientation = np.where(
            self.t <= 1, -1.0, np.where(self.t >= self.skin.end - 1, 1.0, 2 * self.t - 3)
        )
        change = np.zeros_like(self.poles)
        change[..., 2] = orientation * delta_theta
        return change


def evaluate_basis(
    coeffs,
    x,
    *,
    basis: str = "bernstein",
    cst_exponents: tuple[float, float] = (0.5, 1.0),
    window: tuple[float, float] = (0.0, 1.0),
):
    """Evaluate a 1-D parametric distribution law with optional smooth C² windowing."""
    from scipy.interpolate import BSpline
    from scipy.special import comb

    a = _array(x, "parameter coordinates")
    if basis == "callable":
        if not callable(coeffs):
            raise SettingsError("Pass a callable law when basis='callable'.")
        raw = np.asarray(coeffs(a), dtype=float)
    else:
        c = np.asarray(coeffs, dtype=float)
        if c.ndim != 1 or not c.size or not np.isfinite(c).all():
            raise SettingsError("Supply a finite 1-D coefficient vector.")
        if basis == "bernstein":
            n = len(c) - 1
            raw = sum(
                val * float(comb(n, i)) * a**i * (1.0 - a) ** (n - i) for i, val in enumerate(c)
            )
        elif basis == "cst":
            n1, n2 = cst_exponents
            cls_fn = np.power(np.clip(a, 0.0, 1.0), n1) * np.power(np.clip(1.0 - a, 0.0, 1.0), n2)
            n = len(c) - 1
            shape = sum(
                val * float(comb(n, i)) * a**i * (1.0 - a) ** (n - i) for i, val in enumerate(c)
            )
            raw = cls_fn * shape
        elif basis == "bspline":
            k = min(3, len(c) - 1)
            n_int = max(0, len(c) - k - 1)
            interior = np.linspace(0.0, 1.0, n_int + 2)[1:-1] if n_int else np.array([])
            knots = np.r_[np.zeros(k + 1), interior, np.ones(k + 1)]
            raw = BSpline(knots, c, k)(np.clip(a, 0.0, 1.0))
        elif basis == "hicks_henne":
            raw = sum(
                val * hicks_henne(np.clip(a, 0.0, 1.0), (i + 1) / (len(c) + 1))
                for i, val in enumerate(c)
            )
        elif basis == "fourier":
            raw = sum(val * np.sin((i + 1) * np.pi * a) for i, val in enumerate(c))
        else:
            raise SettingsError(
                "Choose basis from 'bernstein', 'bspline', 'cst', 'hicks_henne', "
                "'fourier', or 'callable'."
            )
    lo, hi = window
    if not (0.0 <= lo < hi <= 1.0):
        raise SettingsError("Window bounds must satisfy 0 <= lo < hi <= 1.")
    if lo == 0.0 and hi == 1.0:
        return raw
    mask = np.ones_like(a, dtype=float)
    edge = min(0.15 * (hi - lo), 0.1)
    if lo > 0.0:
        t = np.clip((a - lo) / edge, 0.0, 1.0)
        mask *= t**3 * (10.0 - 15.0 * t + 6.0 * t**2)
    if hi < 1.0:
        t = np.clip((hi - a) / edge, 0.0, 1.0)
        mask *= t**3 * (10.0 - 15.0 * t + 6.0 * t**2)
    return raw * mask


def hicks_henne(x, peak: float, power: float = 3.0):
    """Evaluate a Hicks–Henne bump, exactly zero at both ends.

    Parameters
    ----------
    x : array_like
        Chord or span fractions in [0, 1].
    peak : float
        Location of the unit maximum in the open interval.
    power : float
        Positive exponent controlling localization.

    Examples
    --------
    >>> hicks_henne([0., .3, 1.], .3).round(12).tolist()
    [0.0, 1.0, 0.0]
    """
    a = _array(x, "fractions")
    if not 0 < peak < 1 or not 0 < power < np.inf or np.any((a < 0) | (a > 1)):
        raise SettingsError("Place a positive-power bump strictly inside the unit interval.")
    return np.where(
        (a == 0) | (a == 1), 0.0, np.sin(np.pi * a ** (np.log(0.5) / np.log(peak))) ** power
    )


@dataclass(frozen=True, slots=True, eq=False)
class Modes:
    """Linear maps from design amplitudes to compatible intrinsic pole nets.

    Parameters
    ----------
    skin, fields
        Baseline and a real array (mode, span pole, contour pole, 3).

    Examples
    --------
    >>> # family = Modes(skin, [net.translate(lean=.01*net.s**2)])
    >>> # xyz = family.grid([[-1.], [0.], [1.]], "pressure", s, u)
    """

    skin: Skin
    fields: NDArray

    def __post_init__(self):
        """Freeze the modes and verify exact seam preservation."""
        f = _array(self.fields, "mode fields")
        if f.ndim != 4 or f.shape[1:] != self.skin.surface.control.shape:
            raise SettingsError("Supply a leading mode axis followed by the control net shape.")
        if np.any(f[:, :, 0] != f[:, :, -1]):
            raise GeometryError("Tie both leading edge columns for every mode.")
        object.__setattr__(self, "fields", _frozen(f))

    def delta(self, amplitudes):
        """Apply one amplitude vector or an arbitrary leading batch of vectors."""
        x = _array(amplitudes, "amplitudes")
        if x.shape[-1:] != (len(self.fields),):
            raise SettingsError("Supply one amplitude per mode on the final axis.")
        delta = np.tensordot(x, self.fields, axes=([-1], [0]))
        # BLAS can round identical columns differently at a block boundary.
        # The constructor verifies that both columns represent the same pole.
        delta[..., -1, :] = delta[..., 0, :]
        return delta

    def pullback(self, load):
        """Apply the transpose to one or several arrays of pole loads."""
        a = _array(load, "control loads")
        if a.shape[-3:] != self.fields.shape[1:]:
            raise SettingsError("Match the last three load axes to the control net.")
        return np.tensordot(a, self.fields, axes=([-3, -2, -1], [1, 2, 3]))

    def at(self, amplitudes):
        """Construct one physical skin, preserving a zero increment bit for bit."""
        return self.skin.with_delta(self.delta(amplitudes))

    def grid(self, amplitudes, side, span, chord):
        """Evaluate a batch in XYZ. The fixed basis is contracted only once per mode."""
        t = self.skin.parameter(side, chord)
        surf = self.skin.surface
        x = _array(amplitudes, "amplitudes")
        if x.shape[-1:] != (len(self.fields),):
            raise SettingsError("Supply one amplitude per mode on the final axis.")
        values = surf.grid(span, t, control=self.fields)
        out = surf.grid(span, t) + np.tensordot(x, values, axes=([-1], [0]))
        return cartesian(out)

    def linearize(self, amplitudes, side, span, chord):
        """Share one rational basis and cylindrical frame for both derivatives."""
        surface = self.at(amplitudes).surface
        return _ModeMap(self, *surface._sample(span, self.skin.parameter(side, chord)))

    def jvp(self, amplitudes, direction, side, span, chord):
        """Return the Cartesian velocity for a direction in coefficient space."""
        return self.linearize(amplitudes, side, span, chord).jvp(direction)

    def vjp(self, amplitudes, load, side, span, chord):
        """Transpose the Cartesian sampling map to the mode amplitudes."""
        return self.linearize(amplitudes, side, span, chord).vjp(load)


@dataclass(frozen=True, slots=True)
class _ModeMap:
    modes: Modes
    points: NDArray
    weights: csr_matrix

    @property
    def xyz(self):
        return cartesian(self.points)

    def jvp(self, direction):
        delta = self.modes.delta(direction)
        velocity = self.weights @ delta.reshape(-1, 3)
        return _embed_jvp(self.points, velocity.reshape(self.points.shape))

    def vjp(self, load):
        y = self.points
        force = _embed_vjp(y, _array(load, "Cartesian load", y.shape))
        load = self.weights.T @ force.reshape(-1, 3)
        return self.modes.pullback(load.reshape(self.modes.fields.shape[1:]))


@dataclass(frozen=True, slots=True)
class Aggregate:
    """Conservative smooth extremum, gradient weights and a value error bound.

    Parameters
    ----------
    value, gradient, bound
        KS estimate, weights in the original shape and maximum smoothing bias.

    Examples
    --------
    >>> # direction = np.sum(aggregate.gradient * direction_field)
    """

    value: float
    gradient: NDArray
    bound: float


def ks(values, width: float, *, minimum: bool = False) -> Aggregate:
    """Conservatively smooth a finite minimum or maximum in physical units.

    Parameters
    ----------
    values : array_like
        Constraint samples sharing one physical unit.
    width : float
        Positive scale in the same unit. The bias is at most width * log(n).
    minimum : bool
        If True provide a lower bound on the sample minimum.

    Examples
    --------
    >>> g = ks([1., 2.], .01)
    >>> g.value >= 2 and g.bound < .007
    True
    """
    a = _array(values, "constraint samples")
    tau = float(_array(width, "smoothing width", ()))
    if tau <= 0:
        raise SettingsError("Use a positive smoothing width in the same unit as the samples.")
    sign = -1 if minimum else 1
    pivot = (sign * a).max()
    ex = np.exp((sign * a - pivot) / tau)
    total = ex.sum()
    return Aggregate(
        float(sign * (pivot + tau * np.log(total))),
        _frozen(ex / total),
        float(tau * np.log(a.size)),
    )
