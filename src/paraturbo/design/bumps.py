# SPDX-License-Identifier: MIT
"""Analytic chord-by-span displacements of the fitted material surface."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import BSpline, CubicSpline, make_interp_spline
from scipy.sparse.linalg import spsolve

from paraturbo.design.modify import _SampleModifier, _samples
from paraturbo.errors import GeometryError, SettingsError
from paraturbo.geometry._cuts import SIDES
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import Machine


def _finite(x: object) -> bool:
    return isinstance(x, Real) and bool(np.isfinite(x))


def _support(center: float, width: float) -> None:
    if not (_finite(center) and 0 <= center <= 1 and _finite(width) and width > 0):
        raise SettingsError("Use a center in [0, 1] and a positive finite support half-width.")


def _cubic(x: ArrayLike, center: float, width: float) -> NDArray:
    # Centered cardinal cubic B-spline, divided by its peak value of 2/3.
    t = 2 * np.abs((np.asarray(x) - center) / width)
    inner = np.minimum(t, 1)
    return np.where(t < 1, 1 - 1.5 * inner**2 + 0.75 * inner**3, 0.25 * np.maximum(2 - t, 0) ** 3)


@dataclass(frozen=True)
class HicksHenneBump:
    """Peak-normalized Hicks–Henne chord function with a cubic span envelope.

    Parameters
    ----------
    chord_peak : float
        Material chord fraction of the peak, strictly between 0 and 1.
    gamma : float
        Positive exponent of the chordwise sine.
    span_center, span_width : float
        Center and support half-width of the unit-height cubic span envelope
        in fractions of material span.

    Examples
    --------
    >>> float(HicksHenneBump(chord_peak=.3)(.5, .3))
    1.0
    """

    chord_peak: float = 0.5
    gamma: float = 3.0
    span_center: float = 0.5
    span_width: float = 0.5

    def __post_init__(self) -> None:
        """Validate the dimensionless shape parameters."""
        if not (_finite(self.chord_peak) and 0 < self.chord_peak < 1):
            raise SettingsError("Choose a Hicks–Henne peak strictly inside the chord.")
        if not (_finite(self.gamma) and self.gamma > 0):
            raise SettingsError("Use a finite positive Hicks–Henne exponent.")
        _support(self.span_center, self.span_width)

    def __call__(self, span: ArrayLike, chord: ArrayLike) -> NDArray:
        """Evaluate the unit-amplitude basis at broadcastable material fractions."""
        x = np.clip(chord, 0, 1)
        exponent = np.log(0.5) / np.log(self.chord_peak)
        value = np.sin(np.pi * x**exponent) ** self.gamma
        value = np.where((x == 0) | (x == 1), 0.0, value)
        return value * _cubic(span, self.span_center, self.span_width)


@dataclass(frozen=True)
class BSplineBump:
    """Tensor product of two unit-height, compact, centered cubic B-splines.

    Parameters
    ----------
    chord_center, span_center : float
        Material chord and span fractions at the peak.
    chord_width, span_width : float
        Support half-widths, in material chord and span fractions. The basis
        and its first two derivatives vanish at both limits of each support.

    Examples
    --------
    >>> BSplineBump(chord_width=.2)(.5, [.2, .5, .8]).tolist()
    [0.0, 1.0, 0.0]
    """

    chord_center: float = 0.5
    span_center: float = 0.5
    chord_width: float = 0.25
    span_width: float = 0.5

    def __post_init__(self) -> None:
        """Validate the support rectangle."""
        _support(self.chord_center, self.chord_width)
        _support(self.span_center, self.span_width)

    def __call__(self, span: ArrayLike, chord: ArrayLike) -> NDArray:
        """Evaluate the unit-amplitude basis at broadcastable material fractions."""
        return _cubic(chord, self.chord_center, self.chord_width) * _cubic(
            span, self.span_center, self.span_width
        )


_Bump = HicksHenneBump | BSplineBump
_Target = Literal["suction", "pressure", "camber", "thickness"]
_BASIS_TYPES = {"hicks_henne": HicksHenneBump, "bspline": BSplineBump}


def _partials(surface: BladeSurface, side: str, xyz: NDArray) -> tuple[NDArray, NDArray]:
    s, u = surface.span, surface.chord
    ds = surface.evaluate(side, s[:, None], u, ds=1)
    du = surface.evaluate(side, s[:, None], u, du=1)
    if xyz is not surface.samples[side]:
        # Composite steps can already have moved these points. Differentiate
        # their accumulated displacement with the same knots as the final update.
        delta = xyz - surface.samples[side]
        ds += CubicSpline(s, delta, axis=0)(s, 1)
        du += CubicSpline(u, delta, axis=1)(u, 1)
    return ds, du


def _normal(ds, du, outward, partials_p=None):
    n = np.cross(ds, du)
    if partials_p is not None:
        ds_p, du_p = (p.swapaxes(-1, -2) for p in partials_p)
        dn = np.cross(ds_p, du[..., None, :]) + np.cross(ds[..., None, :], du_p)
        dn = dn.swapaxes(-1, -2)
    length = np.linalg.norm(n, axis=-1)
    # An averaged rounded nose can have a stationary endpoint parameterization.
    for end, neighbor in ((0, 1), (-1, -2)):
        singular = length[:, end] <= np.finfo(float).eps * length[:, neighbor]
        n[singular, end] = n[singular, neighbor]
        length[singular, end] = length[singular, neighbor]
        if partials_p is not None:
            dn[singular, end] = dn[singular, neighbor]
    if np.any(length == 0):
        raise GeometryError("Degenerate surface normal. Check the blade material grid.")
    n /= length[..., None]
    orientation = np.sign(np.sum(n * outward))
    if orientation == 0:
        raise GeometryError("Cannot orient the normal. Supply distinct blade sides.")
    if partials_p is not None:
        parallel = np.einsum("...c,...cp->...p", n, dn)
        dp = (dn - n[..., None] * parallel[..., None, :]) / length[..., None, None]
        return orientation * n, orientation * dp
    return orientation * n


def _end_stencils(chord: NDArray, ends: list[int]) -> NDArray:
    """Map nodal values to endpoint derivatives of the fitted not-a-knot cubic."""
    n = len(chord)
    knots = make_interp_spline(chord, np.zeros(n)).t
    # Only three end control coefficients contribute to each endpoint jet.
    active = np.unique([0, 1, 2, n - 3, n - 2, n - 1])
    unit = np.zeros((n, len(active)))
    unit[active, np.arange(len(active))] = 1
    local = BSpline(knots, unit, 3)
    rhs = np.zeros((n, 2 * len(ends)))
    rhs[active] = np.concatenate([local(chord[ends], nu=order) for order in (1, 2)]).T
    collocation = BSpline.design_matrix(chord, knots, 3)
    return spsolve(collocation.T.tocsc(), rhs).T


def _pin_normals(basis, normal, chord, ends, normal_p=None, weights=None):
    """Constrain the interpolated Cartesian endpoint jets using scalar amplitudes."""
    stencil = _end_stencils(chord, ends)
    stencil /= np.max(abs(stencil), axis=1, keepdims=True)
    mandatory = 3 * len(ends)
    eps = 64 * np.finfo(float).eps
    if normal_p is not None:
        amplitude_p = np.zeros(normal_p.shape[:2] + normal_p.shape[-1:])
    for i, directions in enumerate(normal):
        equations = (stencil[:, None, :] * directions.T).reshape(-1, len(chord))
        if normal_p is not None:
            equations_p = (
                stencil[:, None, :, None] * normal_p[i].transpose(1, 0, 2)
            ).reshape(len(equations), len(chord), -1)
        for j in range(basis.shape[-1]):
            a = basis[i, :, j]
            peak = np.max(abs(a))
            residual = equations @ a
            if np.max(abs(residual)) <= eps * peak:
                continue
            # Keep both endpoint values, the compact support, and a purely normal
            # displacement. Among solutions use the least change of nodal amplitudes.
            free = np.flatnonzero(a[1:-1]) + 1
            # Preserve the LE radius (then TE curvature) on sufficiently resolved
            # grids, leaving at least one degree of freedom for the bump itself.
            # LE radius requires its second derivative as well as its tangent.
            # At a TE the two first derivatives already determine the wedge.
            required_curvatures = int(0 in ends)
            for curvature_count in range(len(ends), required_curvatures - 1, -1):
                constraints = mandatory + 3 * curvature_count
                # Preserve the interior basis exactly. Only the nearest three
                # normal amplitudes per vector derivative may be adjusted.
                adjacent = []
                for edge, end in enumerate(ends):
                    count = 6 if edge < curvature_count else 3
                    adjacent.extend(free[:count] if end == 0 else free[-count:])
                adjustable = np.unique(adjacent).astype(int)
                block = equations[:constraints, adjustable]
                rhs = -residual[:constraints]
                correction, _, rank, _ = np.linalg.lstsq(block, rhs, rcond=None)
                if rank == len(free) and not np.any(a[[0, -1]]):
                    continue
                if np.max(abs(block @ correction - rhs)) <= eps * peak:
                    a[adjustable] += correction
                    if normal_p is not None and weights[j] and rank:
                        dp = _pin_tangent(
                            block, equations_p[:constraints], adjustable, a, correction, rank
                        )
                        amplitude_p[i, adjustable] += weights[j] * dp
                    break
            else:
                raise SettingsError(
                    "Too few chord samples for this pinned normal bump. "
                    "Refine its support, broaden the basis or release an edge pin."
                )
    return None if normal_p is None else amplitude_p


def _pin_tangent(block, equations_p, adjustable, amplitude, correction, rank):
    u, sigma, vh = np.linalg.svd(block, full_matrices=False)
    row_space = vh[:rank]
    inverse = (row_space.T / sigma[:rank]) @ u[:, :rank].T
    multiplier = inverse.T @ correction
    # Differentiate both the constraint and the minimum-norm stationarity
    # equation. The changing row space produces a null-space contribution.
    force = np.einsum("ikp,k->ip", equations_p, amplitude)
    gradient = np.einsum("ikp,i->kp", equations_p[:, adjustable], multiplier)
    return gradient - row_space.T @ (row_space @ gradient) - inverse @ force


@dataclass(frozen=True)
class BumpModifier(_SampleModifier):
    """Apply weighted analytic bumps along reference normals on a single row.

    Parameters
    ----------
    bumps : sequence of HicksHenneBump or BSplineBump
        Basis functions in material (span, chord) coordinates.
    weights : sequence of float
        One amplitude in metres per basis function.
    target : {"suction", "pressure", "camber", "thickness"}
        One-sided positive weights move the selected skin outward. Camber moves
        both skins in the same direction along the camber-surface normal
        pointing towards suction. Thickness moves each side by the weighted
        amplitude in opposite directions along that normal.
    pin_le, pin_te : bool
        Taper to zero value, slope and curvature at the indicated material end.
        With pinning disabled, shared seam points still have a single motion.
        The fitted spline preserves pinned first derivatives and the pinned
        LE second derivative. It also preserves TE curvature when the grid
        resolves it. The adjacent normal amplitudes can change sign on a coarse
        grid. A support with too few independent nodes raises SettingsError.
    pin_width : float
        Taper width as a fraction of material chord in (0, 0.5].

    Examples
    --------
    >>> mod = BumpModifier([HicksHenneBump(.35)], [.0002], target="camber")
    >>> mod.weights
    (0.0002,)
    """

    bumps: Sequence[_Bump]
    weights: Sequence[float]
    target: _Target = "suction"
    pin_le: bool = True
    pin_te: bool = True
    pin_width: float = 0.05

    def __post_init__(self) -> None:
        """Own and validate the immutable basis and weight sequences."""
        try:
            bumps, weights = tuple(self.bumps), tuple(self.weights)
        except TypeError as exc:
            raise SettingsError(
                "Supply a sequence of bumps and one weight in metres per bump."
            ) from exc
        if not all(isinstance(b, (HicksHenneBump, BSplineBump)) for b in bumps):
            raise SettingsError("Use HicksHenneBump or BSplineBump basis functions.")
        if len(weights) != len(bumps) or not all(_finite(w) for w in weights):
            raise SettingsError("Supply one finite weight in metres for each bump.")
        if self.target not in ("pressure", "suction", "camber", "thickness"):
            raise SettingsError("Choose 'pressure', 'suction', 'camber' or 'thickness'.")
        if not all(isinstance(pin, (bool, np.bool_)) for pin in (self.pin_le, self.pin_te)):
            raise SettingsError("Choose True or False for each edge pin.")
        if not (_finite(self.pin_width) and 0 < self.pin_width <= 0.5):
            raise SettingsError("Choose a pin width in (0, 0.5] of material chord.")
        object.__setattr__(self, "bumps", bumps)
        object.__setattr__(self, "weights", tuple(map(float, weights)))

    def _basis(self, span: NDArray, chord: NDArray, cut: bool) -> NDArray:
        result = np.empty((len(span), len(chord), len(self.bumps)))
        fraction = (span - span[0]) / (span[-1] - span[0])
        for i, bump in enumerate(self.bumps):
            value = bump(fraction[:, None], chord)
            for edge, d, pin, shared in (
                (0, chord, self.pin_le, True),
                (-1, 1 - chord, self.pin_te, not cut),
            ):
                t = np.clip(d / self.pin_width, 0, 1)
                if pin:
                    # Flat to every order at each end: resolving the LE radius
                    # and TE wedge on the fitted material spline also requires
                    # small displacements at the neighboring cosine-spaced knots.
                    tiny = np.finfo(float).tiny
                    left = np.exp(-1 / np.maximum(t, tiny))
                    right = np.exp(-1 / np.maximum(1 - t, tiny))
                    value *= left / (left + right)
                elif shared and self.target != "camber" and np.any(value[:, edge]):
                    # An unpinned seam can change slope. Independent/opposite
                    # offsets must still agree there for a closed metal surface.
                    value *= t * (3 - 3 * t + t**2)
            result[..., i] = value
        return result

    def _directions(self, surface, samples, tangent=None):
        p, s = (samples[k] for k in SIDES)
        outward = s - p
        sides = (self.target,) if self.target in SIDES else SIDES
        ds, du = map(sum, zip(*(_partials(surface, k, samples[k]) for k in sides), strict=True))
        partials_p = None
        if tangent is not None:
            dxyz = sum(tangent[SIDES.index(k)] for k in sides)
            span, chord = surface.span, surface.chord
            partials_p = (CubicSpline(span, dxyz, axis=0)(span, 1) / len(sides),
                          CubicSpline(chord, dxyz, axis=1)(chord, 1) / len(sides))
        normal = _normal(ds / len(sides), du / len(sides), outward, partials_p)
        signs = {"pressure": 1 if self.target == "camber" else -1, "suction": 1}
        if self.target in SIDES:
            opposite = "pressure" if self.target == "suction" else "suction"
            signs[opposite] = 0
        if tangent is None:
            return {k: signs[k] * normal for k in SIDES}
        return tuple({k: signs[k] * a for k in SIDES} for a in normal)

    def _delta(
        self, machine: Machine, row: int, samples: Mapping[str, NDArray]
    ) -> dict[str, NDArray]:
        if not any(self.weights):
            return {k: np.zeros_like(samples[k]) for k in SIDES}
        surface = machine.rows[row].surface
        basis, directions = self._columns(surface, samples)
        amplitudes = basis @ self.weights
        return {k: amplitudes[..., None] * directions[k] for k in SIDES}

    def _columns(
        self, surface: BladeSurface, samples: Mapping[str, NDArray]
    ) -> tuple[NDArray, dict]:
        basis = self._basis(surface.span, surface.chord, surface.te_type == "cut")
        directions = self._directions(surface, samples)
        ends = [k for k, pin in ((0, self.pin_le), (-1, self.pin_te)) if pin]
        if ends:
            side = "pressure" if self.target == "pressure" else "suction"
            _pin_normals(basis, directions[side], surface.chord, ends)
        return basis, directions

    def _step_jacobian(self, machine, row, samples, incoming, response):
        if not self.bumps:
            return self._delta(machine, row, samples), incoming
        surface = machine.rows[row].surface
        moving = any(self.weights) and np.any(incoming)
        if moving:
            basis = self._basis(surface.span, surface.chord, surface.te_type == "cut")
            shape = (2, *samples["pressure"].shape, incoming.shape[1])
            directions, directions_p = self._directions(surface, samples, incoming.reshape(shape))
            ends = [k for k, pin in ((0, self.pin_le), (-1, self.pin_te)) if pin]
            amplitude_p = 0
            if ends:
                side = "pressure" if self.target == "pressure" else "suction"
                amplitude_p = _pin_normals(
                    basis, directions[side], surface.chord, ends, directions_p[side], self.weights
                )[..., None, :]
        else:
            basis, directions = self._columns(surface, samples)
        amplitude = (basis @ self.weights)[..., None]
        own = (basis @ response)[..., None, :]
        terms = []
        for side in SIDES:
            tangent = directions[side][..., None] * own
            if moving:
                tangent += amplitude[..., None] * directions_p[side]
                tangent += directions[side][..., None] * amplitude_p
            terms.append(tangent)
        delta = {k: amplitude * directions[k] for k in SIDES}
        return delta, incoming + np.stack(terms).reshape(incoming.shape)

    def surface_jacobian(self, machine: Machine, *, row: int = 0) -> NDArray:
        """Differentiate Cartesian coordinates (m) with respect to weights (m).

        Rows flatten pressure followed by suction in (span, chord, XYZ) C
        order. Each column is the pinned scalar basis times its unit normal.
        The matrix is independent of the current weights.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> mod = BumpModifier([BSplineBump()], [0.0])
        >>> mod.surface_jacobian(load("rotor37")).shape[1]
        1
        """
        samples = _samples(machine, row)
        surface = machine.rows[row].surface
        if not self.bumps:
            return np.empty((sum(samples[k].size for k in SIDES), 0))
        basis, directions = self._columns(surface, samples)
        return np.concatenate(
            [
                (directions[k][..., None] * basis[..., None, :]).reshape(
                    samples[k].size, len(self.bumps)
                )
                for k in SIDES
            ]
        )

    def to_dict(self) -> dict:
        """Return the dimensionless basis settings and metre weights for JSON/YAML.

        Examples
        --------
        >>> BumpModifier([BSplineBump()], [.0001]).to_dict()["weights"]
        [0.0001]
        """
        return {
            "type": "bumps",
            "bumps": [
                {
                    "type": "hicks_henne" if isinstance(b, HicksHenneBump) else "bspline",
                    **{k: float(v) for k, v in asdict(b).items()},
                }
                for b in self.bumps
            ],
            "weights": list(self.weights),
            "target": self.target,
            "pin_le": bool(self.pin_le),
            "pin_te": bool(self.pin_te),
            "pin_width": float(self.pin_width),
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> Self:
        """Restore a bump modifier from the mapping produced by `to_dict`.

        Examples
        --------
        >>> mod = BumpModifier([BSplineBump()], [.0001])
        >>> BumpModifier.from_dict(mod.to_dict()) == mod
        True
        """
        try:
            settings = dict(data)
            if settings.pop("type") != "bumps":
                raise SettingsError("Supply a recipe with type='bumps'.")
            bumps = []
            for entry in settings.pop("bumps"):
                parameters = dict(entry)
                basis_class = _BASIS_TYPES[parameters.pop("type")]
                bumps.append(basis_class(**parameters))
            return cls(bumps=bumps, **settings)
        except (KeyError, TypeError, ValueError) as exc:
            raise SettingsError("Supply a valid bump recipe from BumpModifier.to_dict().") from exc
