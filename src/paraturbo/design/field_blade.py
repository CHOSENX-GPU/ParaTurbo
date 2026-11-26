# SPDX-License-Identifier: MIT
"""Design a blade from geometric body-force fields on physical meridional stations."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import KW_ONLY, dataclass, fields
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline, PchipInterpolator

from paraturbo.errors import ExportError, GeometryError, ReadError
from paraturbo.fields.chart import blade_fields
from paraturbo.fields.inverse import element_geometry, project, side_xyz
from paraturbo.fields.inverse import reconstruct as angular_surfaces
from paraturbo.geometry.fit import BladeSurface, TrailingEdge
from paraturbo.geometry.model import BladeRow, Machine
from paraturbo.geometry.stream import StreamSurface, _readonly, meridional_distance

from .blade import ChannelProtocol, _machine, _passage

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _array(value: ArrayLike, name: str) -> NDArray:
    try:
        a = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise GeometryError(f"Supply an ordered numeric array for {name}.") from exc
    if a.dtype.kind not in "fiu":
        raise GeometryError(f"Supply real numeric values for {name}.")
    return _readonly(np.asarray(a, dtype=float))


def _stations(value: ArrayLike, name: str, *, full: bool = True) -> NDArray:
    a = _array(value, name)
    if (
        a.ndim != 1
        or len(a) < (4 if full else 1)
        or not np.isfinite(a).all()
        or np.any(np.diff(a) <= 0)
        or a[0] < 0
        or a[-1] > 1
        or (full and (a[0] != 0 or a[-1] != 1))
    ):
        raise GeometryError(
            f"Supply increasing {name} fractions in [0, 1]; "
            "input charts require at least four stations including both ends."
        )
    return a


def _angles(z: NDArray, r: NDArray, normal: NDArray, chord: NDArray) -> NDArray:
    # tan(kappa) = r grad(theta) . e_m. Either orientation of the normal is equivalent.
    dz, dr = (CubicSpline(chord, a, axis=1)(chord, 1) for a in (z, r))
    return np.arctan(
        -(normal[..., 0] * dz + normal[..., 2] * dr) / (normal[..., 1] * np.hypot(dz, dr))
    )


def _integer(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


@dataclass(frozen=True, eq=False)
class FieldBlade:
    """Reconstruct a row from geometric blockage and a camber-direction field.

    Parameters
    ----------
    z, r : array_like, shape (span, chord)
        Physical axial and radial coordinates in metres on trimmed streamlines.
    b : array_like, shape (span, chord)
        Open pitch fraction, positive and at most one. The LE must be merged.
    lower_side : {"pressure", "suction"}
        Name assigned to the smaller continuous camber-relative azimuth.
    blade_count : int
        Number of equally spaced blades in this row.
    span, chord : array_like, optional
        Increasing chart axes from zero to one. Defaults are uniformly spaced indices.
    normal : array_like, optional
        Unit (n_z, n_theta, n_r) per node. Supply one anchor_index and
        anchor_theta_rad (rad). Merged edges may use all-NaN normals.
    kappa : array_like or callable, optional
        Metal angle in radians from the positive meridional direction, per node or
        callable kappa(z, r). A scalar specifies a uniform angle.
        Each streamline integrates dtheta/dm' = tan(kappa).
        Supply stacking_theta in radians (one value per span station or a callable
        of span, or an explicit constant), prescribed at stacking_index (default LE).
    te_type : {"sharp", "round", "cut"}, optional
        Defaults to cut for an open final column and sharp for a merged column.
        A common axial station with finite angular width represents a flat cut.
    te_endpoints : array_like, optional
        Physical pressure and suction TE points in metres, shape (span, 2, 3), as
        returned by blade_fields, in the same azimuthal frame as the anchor.
        Alternatively provide their axial positions
        alone as (span, 2). An oblique cut requires these independent stations:
        the last common axial slice is the downstream corner of its closing cap.
    rpm, row_id, role, suction_side_override : optional
        Signed revolutions per minute, row identifier, rotor/stator role and signed
        suction-side orientation, as on BladeRow.

    Examples
    --------
    >>> eta, x = np.linspace(0, 1, 5), np.linspace(0, 1, 11)
    >>> z, r = np.meshgrid(.04 * x, .2 + .1 * eta)
    >>> blade = FieldBlade(z, r, 1 - .05 * np.sin(np.pi * x)[None, :] + 0*r,
    ...     blade_count=24, lower_side="pressure", kappa=.3 + 0*z,
    ...     stacking_theta=lambda eta: .02 * eta)
    >>> blade.camber_theta.shape
    (5, 11)
    """

    z: ArrayLike
    r: ArrayLike
    b: ArrayLike
    _: KW_ONLY
    blade_count: int
    lower_side: Literal["pressure", "suction"]
    span: ArrayLike | None = None
    chord: ArrayLike | None = None
    normal: ArrayLike | None = None
    anchor_index: tuple[int, int] | None = None
    anchor_theta_rad: float | None = None
    kappa: ArrayLike | Callable[[NDArray, NDArray], ArrayLike] | None = None
    stacking_theta: ArrayLike | Callable[[NDArray], ArrayLike] | None = None
    stacking_index: int = 0
    te_type: TrailingEdge | None = None
    te_endpoints: ArrayLike | None = None
    rpm: float = 0.0
    row_id: str = "blade"
    role: Literal["rotor", "stator"] | None = None
    suction_side_override: Literal[-1, 1] | None = None

    def __post_init__(self) -> None:
        """Validate the chart, gauge and edge conditions and freeze sampled inputs."""
        z, r, b = (_array(getattr(self, key), key) for key in ("z", "r", "b"))
        if (
            z.ndim != 2
            or min(z.shape) < 4
            or r.shape != z.shape
            or b.shape != z.shape
            or not np.isfinite(z).all()
            or np.any(np.diff(z, axis=1) <= 0)
            or not np.all(np.isfinite(r) & (r > 0))
        ):
            raise GeometryError(
                "Supply matching 4 x 4 or larger (span, chord) arrays with "
                "finite downstream z and positive radius in metres."
            )
        if not np.all(np.isfinite(b) & (b > 0) & (b <= 1)) or np.any(b[:, 0] != 1):
            raise GeometryError("Use open fractions 0 < b <= 1 and b=1 at the merged LE.")
        if not _integer(self.blade_count) or self.blade_count < 1:
            raise GeometryError("Supply a positive integer blade_count.")
        if self.lower_side not in ("pressure", "suction"):
            raise GeometryError("Assign the lower angular side explicitly to pressure or suction.")
        topology = self.te_type
        if topology is None:
            topology = "cut" if self.te_endpoints is not None or np.any(b[:, -1] < 1) else "sharp"
        if topology not in ("cut", "round", "sharp") or (
            topology != "cut" and np.any(b[:, -1] != 1)
        ):
            raise GeometryError(
                "Use te_type='cut' for finite TE width or supply b=1 at a closed TE."
            )
        data = dict(z=z, r=r, b=b, te_type=topology)
        if self.te_endpoints is not None:
            if topology != "cut":
                raise GeometryError("Use te_type='cut' with independent TE endpoints.")
            ends = _array(self.te_endpoints, "te_endpoints")
            if ends.shape not in ((len(z), 2), (len(z), 2, 3)) or not np.isfinite(ends).all():
                raise GeometryError(
                    "Supply pressure/suction TE stations as (span, 2) axial "
                    "coordinates or (span, 2, 3) XYZ in metres."
                )
            ez = ends if ends.ndim == 2 else ends[..., 2]
            tol = 32 * np.finfo(float).eps * np.maximum(np.abs(z).max(axis=1), np.ptp(z, axis=1))
            oblique = np.abs(ez[:, 0] - ez[:, 1]) > tol
            if (
                np.any(ez <= z[:, :1])
                or np.any(np.abs(ez.max(axis=1) - z[:, -1]) > tol)
                or np.any(oblique & (b[:, -1] != 1))
            ):
                raise GeometryError(
                    "Match the downstream TE station to the last chart slice; "
                    "an oblique cap closes to b=1 at its downstream corner."
                )
            if not oblique.any() and np.all(b[:, -1] == 1):
                raise GeometryError("A cut needs separated TE endpoints. Select a merged edge.")
            if ends.ndim == 3:
                if np.any(np.hypot(ends[..., 0], ends[..., 1]) <= 0):
                    raise GeometryError("Supply positive radii at both physical TE endpoints.")
                angle = np.arctan2(ends[..., 1], ends[..., 0])
                width = np.diff(angle, axis=1)[:, 0] * (1 if self.lower_side == "pressure" else -1)
                error = width - 2 * np.pi * (1 - b[:, -1]) / self.blade_count
                if np.any(~oblique & (np.abs(np.angle(np.exp(1j * error))) > 1e-8)):
                    raise GeometryError("Match flat TE endpoint angles to lower_side and b.")
            data["te_endpoints"] = ends
        elif topology == "cut" and np.any(b[:, -1] == 1):
            raise GeometryError(
                "A collapsed last slice cannot locate both cut endpoints. "
                "Supply te_endpoints in pressure, suction order."
            )
        for size, name in zip(z.shape, ("span", "chord"), strict=True):
            supplied = getattr(self, name)
            axis = _stations(np.linspace(0, 1, size) if supplied is None else supplied, name)
            if axis.size != size:
                raise GeometryError(f"Supply one {name} coordinate per chart station.")
            data[name] = axis
        if (self.normal is None) == (self.kappa is None):
            raise GeometryError("Supply exactly one camber direction field: normal or kappa.")
        if self.normal is not None:
            if self.stacking_theta is not None or self.stacking_index != 0:
                raise GeometryError("Use one scalar anchor for the normal-field projection.")
            anchor = np.asarray(self.anchor_index)
            angle = np.asarray(self.anchor_theta_rad)
            if (
                anchor.shape != (2,)
                or anchor.dtype.kind not in "iu"
                or np.any(anchor < 0)
                or np.any(anchor >= z.shape)
                or angle.ndim != 0
                or angle.dtype.kind not in "fiu"
                or not np.isfinite(angle)
            ):
                raise GeometryError(
                    "Supply a valid (span, chord) anchor_index and finite "
                    "scalar anchor_theta_rad in radians."
                )
            n = _array(self.normal, "normal")
            if n.shape != (*z.shape, 3) or np.any(np.isnan(n).all(axis=-1) & (b != 1)):
                raise GeometryError(
                    "Supply (n_z, n_theta, n_r) at each node. Only merged edges "
                    "with b=1 may have undefined normals."
                )
            data.update(
                normal=n, anchor_index=tuple(anchor.tolist()), anchor_theta_rad=angle.item()
            )
        else:
            if self.anchor_index is not None or self.anchor_theta_rad is not None:
                raise GeometryError("Supply the stacking curve at one chord index for kappa.")
            if not _integer(self.stacking_index) or not 0 <= self.stacking_index < z.shape[1]:
                raise GeometryError("Select a stacking_index within the chord axis.")
            angles = _array(self.kappa(z, r) if callable(self.kappa) else self.kappa, "kappa")
            stack = self.stacking_theta
            if stack is None:
                raise GeometryError("Supply stacking_theta in radians at every span station.")
            stack = _array(stack(data["span"]) if callable(stack) else stack, "stacking_theta")
            if angles.ndim == 0:
                angles = np.broadcast_to(angles, z.shape)
            if stack.ndim == 0:
                stack = np.broadcast_to(stack, (z.shape[0],))
            if (
                angles.shape != z.shape
                or not np.isfinite(angles).all()
                or np.any(np.abs(angles) >= np.pi / 2)
            ):
                raise GeometryError("Supply finite kappa in (-pi/2, pi/2) on the full chart.")
            if stack.shape != (z.shape[0],) or not np.isfinite(stack).all():
                raise GeometryError("Supply one finite stacking_theta (rad) per streamline.")
            data.update(kappa=angles, stacking_theta=stack)
        for key, value in data.items():
            object.__setattr__(self, key, value)
        # Validate the FEM triangles and/or normals before exposing a design.
        try:
            _ = self._solution
        except ValueError as exc:
            raise GeometryError(
                f"Cannot integrate field blade: {exc} Check the input chart."
            ) from exc

    @cached_property
    def _solution(self) -> tuple[NDArray, float | None, float | None]:
        if self.normal is not None:
            result = project(
                self.z,
                self.r,
                self.span,
                self.chord,
                self.normal,
                self.anchor_index,
                self.anchor_theta_rad,
            )
            return _readonly(result.theta), result.curl_rms_rad_m2, result.residual_rms_rad_m
        element_geometry(self.z, self.r)
        q = meridional_distance(self.z, self.r, axis=1)
        theta = np.empty_like(q)
        for i, line in enumerate(q):
            slope = np.tan(self.kappa[i])
            integral = CubicSpline(line, slope).antiderivative()(line)
            if self.te_endpoints is not None:
                ends = self.te_endpoints[i]
                axial = ends if ends.ndim == 1 else ends[:, 2]
                tol = 32 * np.finfo(float).eps * np.max(np.abs(self.z[i]))
                if np.ptp(axial) > tol:
                    # Kappa changes discontinuously where one root changes from
                    # physical metal to the cap. Integrate each smooth branch
                    # up to that corner with its own one-sided derivative.
                    stop = np.min(axial)
                    stream = StreamSurface(np.column_stack((self.z[i], self.r[i])))
                    _, corner = stream.coordinates(stop)
                    fore = self.z[i] < stop - tol
                    for mask in (fore, ~fore):
                        x, g = line[mask], slope[mask]
                        if len(x) == 1:
                            integral[mask] = (x - corner) * g
                        else:
                            primitive = CubicSpline(x, g).antiderivative()
                            integral[mask] = primitive(x) - primitive(corner)
            theta[i] = self.stacking_theta[i] + (integral - integral[self.stacking_index])
        return _readonly(theta), None, None

    @property
    def camber_theta(self) -> NDArray:
        """Anchored camber azimuth in radians on the original physical grid."""
        return self._solution[0] if self.te_endpoints is None else self._cut_chart[0]

    @cached_property
    def _cut_chart(self) -> tuple[NDArray, NDArray]:
        """Resolve the two TE angles and restore the prescribed gauge across a cap."""
        ends = self.te_endpoints
        ez = ends if ends.ndim == 2 else ends[..., 2]
        half = np.pi * (1 - self.b) / self.blade_count
        theta = self._solution[0].copy()
        signs = np.array([-1, 1]) if self.lower_side == "pressure" else np.array([1, -1])
        end_angles = np.empty_like(ez)
        if self.normal is not None:
            anchor_row, j_ref = self.anchor_index
        else:
            j_ref = self.stacking_index
        for i, z in enumerate(self.z):
            tol = 32 * np.finfo(float).eps * max(np.max(np.abs(z)), np.ptp(z))
            angles = theta[i] + signs[:, None] * half[i]
            short_j = int(np.argmin(ez[i]))
            long_j = 1 - short_j
            short, long = ez[i, [short_j, long_j]]
            pair = np.array(
                [PchipInterpolator(z, a)(zz) for a, zz in zip(angles, ez[i], strict=True)]
            )
            if ends.ndim == 3:
                raw = np.arctan2(ends[i, :, 1], ends[i, :, 0])
                pair += np.angle(np.exp(1j * (raw - pair)))
            if long - short > tol:
                # The gradient may jump where the shorter side meets its cap.
                # Continue the metal from upstream and infer the cap slope from
                # its own downstream stations, without straddling that corner.
                fore, aft = z < short - tol, z > short + tol
                if fore.sum() >= 2:
                    estimate = PchipInterpolator(z[fore], angles[short_j, fore])(short)
                    if ends.ndim == 2:
                        pair[short_j] = estimate
                    else:
                        # A gauge on the aft branch is carried across the kink
                        # by the end angles. Align the upstream branch to the joint.
                        ref = anchor_row if self.normal is not None else i
                        if self.z[ref, j_ref] >= np.min(ez[ref]):
                            theta[i, fore] += pair[short_j] - estimate
                if ends.ndim == 2 and aft.sum() >= 2:
                    cap_z, cap_a = z[aft], angles[short_j, aft]
                    cap_slope = (cap_a[-1] - cap_a[0]) / (cap_z[-1] - cap_z[0])
                    pair[long_j] = pair[short_j] + cap_slope * (long - short)
                elif ends.ndim == 2 and fore.sum() >= 2:
                    pair[long_j] = PchipInterpolator(z[fore], angles[long_j, fore])(long)
                # The other root is the cap beyond the short TE. Its straight
                # angle and the local open fraction determine the remaining metal.
                dtheta = np.angle(np.exp(1j * (pair[long_j] - pair[short_j])))
                cap = pair[short_j] + (z - short) / (long - short) * dtheta
                theta[i, ~fore] = (cap - signs[short_j] * half[i])[~fore]
            end_angles[i] = pair
        phase = (
            self.anchor_theta_rad - theta[self.anchor_index]
            if self.normal is not None
            else (self.stacking_theta - theta[:, j_ref])[:, None]
        )
        if ends.ndim == 3 and np.any(np.abs(phase) > 1e-8):
            raise GeometryError(
                "The supplied XYZ cap and anchor have different azimuths. "
                "Align the Cartesian endpoints or pass only their axial stations."
            )
        return _readonly(theta + phase), _readonly(end_angles + phase)

    def _cut_samples(self, eta: NDArray, chi: NDArray) -> NDArray:
        # Beyond the shorter side's TE its angular graph follows the cap. Resample
        # only the metal portion of each graph, preserving two independent endpoints.
        ends = self.te_endpoints
        ez = ends if ends.ndim == 2 else ends[..., 2]
        theta, end_angles = self._cut_chart
        half = np.pi * (1 - self.b) / self.blade_count
        signs = np.array([-1, 1]) if self.lower_side == "pressure" else np.array([1, -1])
        data = np.empty((2, len(self.span), len(chi), 3))
        for i, (z, r) in enumerate(zip(self.z, self.r, strict=True)):
            full_z = PchipInterpolator(self.chord, z)(chi)
            fraction = (full_z - z[0]) / (z[-1] - z[0])
            tol = 32 * np.finfo(float).eps * max(np.max(np.abs(z)), np.ptp(z))
            angles = theta[i] + signs[:, None] * half[i]
            for j, angle in enumerate(angles):
                end = ez[i, j]
                before = z < end - tol
                end_r = np.interp(end, z, r)
                if ends.ndim == 3:
                    end_r = np.hypot(*ends[i, j, :2])
                end_angle = end_angles[i, j]
                knots = np.r_[z[before], end]
                samples = np.column_stack(
                    (np.r_[r[before], end_r], np.r_[angle[before], end_angle])
                )
                q = z[0] + fraction * (end - z[0])
                q[0], q[-1] = z[0], end
                data[j, i, :, 0] = q
                data[j, i, :, 1:] = PchipInterpolator(knots, samples, axis=0)(q)
                data[j, i, -1, 1:] = (end_r, end_angle)
        if not np.array_equal(eta, self.span):
            data = PchipInterpolator(self.span, data, axis=1)(eta)
        return side_xyz(*np.moveaxis(data, -1, 0))

    def sample_surface(
        self,
        channel: ChannelProtocol,
        *,
        span: ArrayLike | None = None,
        n_span: int | None = None,
        n_chord: int | None = None,
        row: int | None = None,
    ) -> NDArray:
        """Return pressure/suction XYZ (m), shape (2, n_span, n_chord, 3).

        The input field supplies absolute (z, r). With no sampling options, the chart
        nodes are returned exactly. Resampling interpolates the cylindrical fields
        before mapping back to Cartesian coordinates.

        Examples
        --------
        >>> xyz = blade.sample_surface(channel)  # doctest: +SKIP
        """
        return self._samples(*self._axes(span=span, n_span=n_span, n_chord=n_chord))

    def _axes(self, *, span=None, n_span=None, n_chord=None) -> tuple[NDArray, NDArray]:
        if any(n is not None and (not _integer(n) or n < 2) for n in (n_span, n_chord)):
            raise GeometryError("Supply at least two stations per requested sampling direction.")
        if span is not None and n_span is not None:
            raise GeometryError("Choose explicit span stations or an n_span count.")
        eta = self.span if n_span is None else np.linspace(0.0, 1.0, n_span)
        eta = eta if span is None else _stations(span, "span", full=False)
        chi = self.chord if n_chord is None else (1 - np.cos(np.linspace(0.0, np.pi, n_chord))) / 2
        return eta, chi

    def _samples(self, eta: NDArray, chi: NDArray) -> NDArray:
        if self.te_endpoints is not None:
            return self._cut_samples(eta, chi)

        def sample(a: NDArray) -> NDArray:
            if not np.array_equal(chi, self.chord):
                a = PchipInterpolator(self.chord, a, axis=1)(chi)
            if not np.array_equal(eta, self.span):
                a = PchipInterpolator(self.span, a, axis=0)(eta)
            return a

        z, r, theta, b = map(sample, (self.z, self.r, self.camber_theta, self.b))
        # PCHIP evaluates at its right knot via a cubic; use exact edge records.
        if b is not self.b:
            b = np.minimum(b, 1.0)
            b[:, 0] = 1
            if self.te_type != "cut":
                b[:, -1] = 1
        lower, upper = angular_surfaces(z, r, theta, b, self.blade_count)
        return np.stack((lower, upper) if self.lower_side == "pressure" else (upper, lower))

    def _build(self, channel: ChannelProtocol, sampling: dict) -> tuple[BladeRow, NDArray]:
        row_index = sampling.get("row")
        span, chord = self._axes(**{k: v for k, v in sampling.items() if k != "row"})
        if len(span) < 3 or span[0] != 0 or span[-1] != 1 or len(chord) < 4:
            raise GeometryError("Build with at least 3 full span stations and 4 chord stations.")
        # The field chart identifies corresponding material points. Retaining those
        # axes avoids an independent arc-length refit on each side and preserves
        # the recovered metal angle, especially the one-sided tangent at a flat TE.
        sides = self._samples(span, chord)
        samples = dict(zip(("pressure", "suction"), sides, strict=True))
        surface = BladeSurface.from_samples(span, chord, samples, self.te_type)
        walls, _, gaps = _passage(channel, self.row_id, row_index)
        u = np.sort(np.r_[chord, (chord[:-1] + chord[1:]) / 2])
        limits = []
        for i, (wall, direction) in enumerate(zip(walls, (-1, 1), strict=True)):
            # Use the linear span extension up to the same limit as prepare_row.
            for extension in (0.01, 0.03, 0.09, 0.18, 0.3):
                limit = i + direction * extension
                xyz = np.stack([surface.evaluate(side, limit, u) for side in samples])
                residual = np.hypot(xyz[..., 0], xyz[..., 1]) - wall(xyz[..., 2])
                if np.all(direction * residual >= 0):
                    limits.append(limit)
                    break
            else:
                raise GeometryError("Field metal misses a trimmed wall. Check the physical chart.")
        row = BladeRow(
            name=self.row_id,
            row_id=self.row_id,
            blade_count=self.blade_count,
            surface=surface,
            walls=dict(zip(("hub", "shroud"), walls, strict=True)),
            span_limits=tuple(limits),
            rpm=self.rpm,
            role=self.role,
            hub_gap_m=gaps[0],
            tip_gap_m=gaps[1],
            suction_side_override=self.suction_side_override,
        )
        return row, sides

    def build_row(self, channel: ChannelProtocol, **sampling) -> BladeRow:
        """Fit the reconstructed XYZ arrays (m) and trim to the row's endwalls.

        Examples
        --------
        >>> row = blade.build_row(channel)  # doctest: +SKIP
        """
        return self._build(channel, sampling)[0]

    def build(self, channel: ChannelProtocol, **sampling) -> Machine:
        """Build a single-row machine with source sections retained in metres.

        Examples
        --------
        >>> machine = blade.build(channel)  # doctest: +SKIP
        """
        return _machine(channel, *self._build(channel, sampling))

    def diagnostics(self, channel: ChannelProtocol, *, row: int | None = None) -> dict:
        """Re-cut the built metal with blade_fields and compare directions and blockage.

        input_curl_rms (rad/m²) and projection_residual_rms (rad/m) are defined for
        the normal projection. The streamline-only contract returns None for both.
        Blockage is compared on the full axial-fraction/span chart. Metal-angle
        errors (rad) use nodes at which both fields define a regular direction.

        Examples
        --------
        >>> report = blade.diagnostics(channel)  # doctest: +SKIP
        """
        measured = blade_fields(
            self.build(channel, row=row), span_nodes=len(self.span), chord_nodes=len(self.chord)
        )
        fraction = (self.z - self.z[:, :1]) / (self.z[:, -1:] - self.z[:, :1])

        def reference(values: NDArray) -> NDArray:
            # Compare at the same axial fraction of each physical span cut. The
            # supplied chord coordinate need not be the axial chord fraction.
            along = np.empty((len(self.span), len(measured.chord)))
            for i, (x, v) in enumerate(zip(fraction, values, strict=True)):
                if np.allclose(x, measured.chord, atol=8 * np.finfo(float).eps, rtol=0):
                    along[i] = v
                    continue
                valid = np.isfinite(v)
                along[i] = CubicSpline(x[valid], v[valid], extrapolate=False)(measured.chord)
            result = np.full_like(along, np.nan)
            for j, v in enumerate(along.T):
                valid = np.isfinite(v)
                if valid.all() and np.array_equal(measured.span, self.span):
                    result[:, j] = v
                elif np.count_nonzero(valid) >= 2:
                    result[:, j] = CubicSpline(self.span[valid], v[valid], extrapolate=False)(
                        measured.span
                    )
            return result

        target = (
            self.kappa if self.normal is None else _angles(self.z, self.r, self.normal, self.chord)
        )
        actual = _angles(measured.z, measured.r, measured.normal, measured.chord)
        delta = actual - reference(target)
        regular = np.isfinite(delta)
        if not regular.any():
            raise GeometryError("Refine the field chart to compare regular blade metal angles.")
        delta = delta[regular]
        db = measured.blockage_factor - reference(self.b)
        return {
            "input_curl_rms": self._solution[1],
            "projection_residual_rms": self._solution[2],
            "blockage_max_abs": float(np.max(np.abs(db))),
            "blockage_rms": float(np.sqrt(np.mean(db**2))),
            "metal_angle_max_abs_rad": float(np.max(np.abs(delta))),
            "metal_angle_rms_rad": float(np.sqrt(np.mean(delta**2))),
            "metal_angle_nodes": int(regular.sum()),
            "meridional_position_max_m": float(
                np.max(np.hypot(measured.z - reference(self.z), measured.r - reference(self.r)))
            ),
        }

    def summary(self) -> str:
        """Describe the input chart, integration mode and edge topology.

        Examples
        --------
        >>> 'kappa' in blade.summary()  # doctest: +SKIP
        True
        """
        mode = "normal + scalar anchor" if self.normal is not None else "kappa + stacking curve"
        return (
            f"{self.row_id}: {self.blade_count} blades, {self.z.shape} chart, "
            f"{mode}, {self.te_type} TE"
        )

    def plot(self, channel: ChannelProtocol) -> Figure:
        """Plot the fitted machine in the meridional plane (m).

        Examples
        --------
        >>> fig = blade.plot(channel)  # doctest: +SKIP
        """
        return self.build(channel).plot()

    def to_dict(self) -> dict:
        """Serialize the design in SI units, storing callables at their input stations.

        Examples
        --------
        >>> data = blade.to_dict()  # doctest: +SKIP
        """
        data = {"model": type(self).__name__}
        for f in fields(self):
            value = getattr(self, f.name)
            if value is not None:
                if isinstance(value, (np.ndarray, np.generic, tuple)):
                    value = np.asarray(value).tolist()
                data[f.name] = value
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> Self:
        """Restore a sampled field design from an SI-unit mapping.

        Examples
        --------
        >>> model = FieldBlade.from_dict(blade.to_dict())  # doctest: +SKIP
        """
        if not isinstance(data, Mapping) or data.get("model") != cls.__name__:
            raise GeometryError("Supply a FieldBlade design mapping.")
        args = {key: value for key, value in data.items() if key != "model"}
        try:
            return cls(**args)
        except TypeError as exc:
            raise GeometryError(f"Check the fields in this FieldBlade mapping: {exc}") from exc

    def to_yaml(self, path: str | Path) -> None:
        """Write the sampled field design in metres and radians to UTF-8 YAML.

        Examples
        --------
        >>> blade.to_yaml("blade.yaml")  # doctest: +SKIP
        """
        try:
            Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        except (OSError, yaml.YAMLError) as exc:
            raise ExportError(
                f"Cannot write field blade to {path}. Check the destination."
            ) from exc

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Read field-blade design inputs from a UTF-8 YAML document.

        Examples
        --------
        >>> blade = FieldBlade.from_yaml("blade.yaml")  # doctest: +SKIP
        """
        try:
            data = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
            if not isinstance(data, Mapping):
                raise ReadError("Supply a mapping of field-blade design inputs.")
            return cls.from_dict(data)
        except (OSError, yaml.YAMLError) as exc:
            raise ReadError(f"Cannot read field blade from {path}. Check the YAML input.") from exc
