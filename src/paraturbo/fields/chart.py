# SPDX-License-Identifier: MIT
"""Map a blade row to body-force geometry fields and recover the blade from the fields."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from paraturbo.errors import GeometryError, ParaTurboError, SettingsError
from paraturbo.fields.forward import Field, forward
from paraturbo.fields.inverse import project, side_xyz
from paraturbo.fields.inverse import reconstruct as angular_surfaces
from paraturbo.fields.sections import section_measures
from paraturbo.fields.unsflow import open_fraction_from_unsflow
from paraturbo.geometry._cuts import SIDES, span_cut
from paraturbo.geometry.fit import TrailingEdge
from paraturbo.geometry.model import AxialMachine, BladeRow

#: Default chart resolution used for every validated case.
SPAN_NODES = 33
CHORD_NODES = 129


def _edge_signature(row):
    """Sample both trimmed material edges in XYZ metres, independently of chart resolution."""
    eta = np.linspace(0, 1, 9)[:, None]
    xyz = np.stack([span_cut(row, side, [0.0, 1.0], eta)[0] for side in SIDES])
    return tuple(map(float, xyz.ravel()))


@dataclass(frozen=True, eq=False)
class BladeSkins:
    """Two reconstructed blade surfaces in Cartesian coordinates.

    Attributes
    ----------
    lower_xyz, upper_xyz : numpy.ndarray, shape (span, chord, 3)
        Surfaces at the lower and higher azimuth of each (span, chord) node, in metres.
        They coincide at merged edges and retain the local axial width on cut metal.
    theta_rad : numpy.ndarray, shape (span, chord)
        Recovered camber-surface azimuth in radians.
    gradient_residual_rad_m : float
        RMS residual of the least-squares fit of the camber angle gradient, rad/m.
    curl_rms_rad_m2 : float
        RMS curl of the supplied normal field, rad/m^2; zero for an exact surface.
    blade_count : int
        Number of blades in the row.
    """

    lower_xyz: np.ndarray
    upper_xyz: np.ndarray
    theta_rad: np.ndarray
    gradient_residual_rad_m: float
    curl_rms_rad_m2: float
    blade_count: int

    def save(self, path: str | os.PathLike) -> None:
        """Write both surfaces to ``.obj`` (metres, quad faces) or lossless ``.npz``."""
        from paraturbo.export.blade import save_blade

        save_blade(self, Path(path))


@dataclass(frozen=True, eq=False)
class BladeFields:
    """Geometric body-force fields of one blade row on a (span, chord) chart.

    Attributes
    ----------
    z, r : numpy.ndarray, shape (span, chord)
        Axial and radial position of each node in metres.
    span : numpy.ndarray, shape (n_span,)
        Blade span of each chart row: 0 on the trimmed root, 1 on the running tip.
    chord : numpy.ndarray, shape (n_chord,)
        Chord fraction of each chart column, 0 at the leading and 1 at the trailing edge.
    theta_lower, theta_upper : numpy.ndarray, shape (span, chord)
        Azimuth in radians of the main family's two metal sides at each node.
    blockage_factor : numpy.ndarray, shape (span, chord)
        Open circumference fraction after summing each family's blade count times
        its angular metal width divided by ``2 pi``.
    normal : numpy.ndarray, shape (span, chord, 3)
        Unit normal of the camber surface as (n_z, n_theta, n_r), with positive
        circumferential component; NaN on merged edge nodes.
    blade_count : int
        Number of blades.
    anchor_index : tuple of int
        Chart node whose camber azimuth is known.
    anchor_theta_rad : float
        Camber azimuth at ``anchor_index`` in radians; fixes the rotation of the inverse.
    te_type : {"round", "sharp", "cut"}
        Topology of the fitted metal.
    te_endpoints : ndarray, shape (span, 2, 3), optional
        Actual pressure and suction TE points in Cartesian metres for cut metal.
        Chart bounds follow the axial envelope, including the oblique closing cap.
    row_id, row_name : str, optional
        Identity of the source blade row.
    edge_signature : tuple of float, optional
        Sampled physical LE and TE coordinates of the source row, in metres.
    family_counts : tuple of int, optional
        Blade counts in main-family and then splitter order.
    family_widths_rad : tuple of numpy.ndarray, optional
        Angular metal widths in radians, in the same order as ``family_counts``.
    """

    z: np.ndarray
    r: np.ndarray
    span: np.ndarray
    chord: np.ndarray
    theta_lower: np.ndarray
    theta_upper: np.ndarray
    blockage_factor: np.ndarray
    normal: np.ndarray
    blade_count: int
    anchor_index: tuple[int, int]
    anchor_theta_rad: float
    te_type: TrailingEdge = "round"
    te_endpoints: np.ndarray | None = None
    row_id: str | None = None
    row_name: str | None = None
    edge_signature: tuple[float, ...] | None = None
    family_counts: tuple[int, ...] | None = None
    family_widths_rad: tuple[np.ndarray, ...] | None = None

    @property
    def camber_theta(self) -> np.ndarray:
        """Return the camber azimuth, the mean of the two metal sides, in radians."""
        return self._field.theta

    @property
    def _field(self) -> Field:
        return Field(
            self.z,
            self.r,
            self.span,
            self.chord,
            self.theta_lower,
            self.theta_upper,
            self.blockage_factor,
            self.normal,
            self.te_type,
            self.te_endpoints,
            self.family_counts,
            self.family_widths_rad,
        )

    def reference_xyz(self) -> dict[str, np.ndarray]:
        """Return the fitted metal sides at the chart nodes as XYZ arrays in metres.

        Returns
        -------
        dict
            ``{"lower": (span, chord, 3), "upper": (span, chord, 3)}``; the reference
            against which :meth:`reconstruct` is measured.
        """
        return {
            "lower": side_xyz(self.z, self.r, self.theta_lower),
            "upper": side_xyz(self.z, self.r, self.theta_upper),
        }

    def sections(self) -> dict[str, np.ndarray]:
        """Return blade-section measures at every chart span.

        Returns
        -------
        dict of str to numpy.ndarray
            Per-span arrays: ``span_fraction``, ``pitch_radius_m``, ``axial_chord_m``,
            ``meridional_chord_m``, ``true_chord_m``, ``pitch_m``, ``solidity``,
            ``inlet_metal_angle_rad``, ``outlet_metal_angle_rad``, ``turning_rad``,
            ``stagger_rad``, ``max_thickness_m``, ``max_thickness_ratio`` and
            ``max_thickness_fraction``. Cut metal also returns ``te_endpoint_distance_m``
            (Cartesian) and signed suction-minus-pressure ``te_axial_offset_m``.

        Examples
        --------
        >>> import paraturbo as pt
        >>> fields = pt.blade_fields(pt.load(pt.data_path("rotor67/rotor67.geomTurbo")))
        >>> round(float(fields.sections()["true_chord_m"][16]), 6)
        0.09215
        """
        return section_measures(self._field, self.blade_count)

    def reconstruct(self, *, unsflow_blade=None) -> BladeSkins:
        """Recover both blade surfaces from the blockage factor, normal and anchor.

        Parameters
        ----------
        unsflow_blade : unsflow.grid.Blade, optional
            A prepared unsflow blade of the same row. Its angular surfaces replace the
            interior blockage factor. Edge columns retain their measured metal widths.

        Returns
        -------
        BladeSkins

        Raises
        ------
        SettingsError
            The chart combines blockage from multiple blade families.
        """
        if self.family_counts is not None and len(self.family_counts) > 1:
            raise SettingsError(
                "Cannot reconstruct a single blade skin from a multi-family BladeFields chart."
            )
        opening = self.blockage_factor
        if unsflow_blade is not None:
            count = unsflow_blade.config.get_blades_number()[unsflow_blade.iblade]
            if count != self.blade_count:
                raise SettingsError(f"Expected {self.blade_count} blades; unsflow row has {count}.")
            opening = opening.copy()
            opening[:, 1:-1] = open_fraction_from_unsflow(
                unsflow_blade, self.z[:, 1:-1], self.r[:, 1:-1]
            )
        return reconstruct(
            self.z,
            self.r,
            opening,
            self.normal,
            blade_count=self.blade_count,
            span=self.span,
            chord=self.chord,
            anchor_index=self.anchor_index,
            anchor_theta_rad=self.anchor_theta_rad,
        )


def blade_fields(
    machine: AxialMachine,
    *,
    row: int = 0,
    span_nodes: int = SPAN_NODES,
    chord_nodes: int = CHORD_NODES,
) -> BladeFields:
    """Cut one blade row on a (span, chord) chart and compute its geometric fields.

    Span stations are uniform in blade span; chord stations are cosine-clustered towards
    both edges. The camber azimuth at the central node is stored as the anchor.
    The chart's ``.reconstruct()`` requires ``span_nodes >= 4``.

    Parameters
    ----------
    machine : Machine
        Machine read with :func:`paraturbo.load`.
    row : int, optional
        Zero-based row index.
    span_nodes, chord_nodes : int, optional
        Chart resolution; the defaults (33, 129) are the validated settings.

    Returns
    -------
    BladeFields

    Examples
    --------
    >>> import paraturbo as pt
    >>> fields = pt.blade_fields(pt.load(pt.data_path("rotor67/rotor67.geomTurbo")))
    >>> fields.blockage_factor.shape
    (33, 129)
    """
    blade = _chart_row(machine, row)
    if any(type(n) is not int or n < 4 for n in (span_nodes, chord_nodes)):
        raise SettingsError("span_nodes and chord_nodes must be integers of at least 4.")
    return _build_chart(blade, span_nodes, chord_nodes)


def family_blade_fields(
    machine: AxialMachine,
    row: int = 0,
    *,
    span_nodes: int = SPAN_NODES,
    chord_nodes: int = CHORD_NODES,
) -> tuple[BladeFields, ...]:
    """Compute one geometric BFM chart per blade family on its own metal domain.

    Each chart's ``.reconstruct()`` requires ``span_nodes >= 4``.

    Parameters
    ----------
    machine : Machine
        Machine geometry in metres.
    row : int, optional
        Zero-based row index.
    span_nodes, chord_nodes : int, optional
        Number of chart stations. Use at least three span and four chord nodes.

    Returns
    -------
    tuple of BladeFields
        Main family followed by secondary families, in ``row.blade_families`` order.
        Chart positions are in metres and azimuths are in radians.

    Examples
    --------
    >>> from paraturbo.cases import load
    >>> chart, = family_blade_fields(load("rotor67"), span_nodes=5, chord_nodes=9)
    >>> chart.blockage_factor.shape, chart.family_counts
    ((5, 9), (22,))
    """
    blade = _chart_row(machine, row)
    if type(span_nodes) is not int or span_nodes < 3:
        raise SettingsError("Supply at least three integer span_nodes.")
    if type(chord_nodes) is not int or chord_nodes < 4:
        raise SettingsError("Supply at least four integer chord_nodes.")
    if not blade.splitters:
        if span_nodes == 3:
            return (_build_chart(blade, span_nodes, chord_nodes),)
        return (blade_fields(machine, row=row, span_nodes=span_nodes, chord_nodes=chord_nodes),)

    return tuple(
        _build_chart(
            replace(blade, splitters=(), surface=family.surface, blade_count=family.blade_count,
                    span_limits=family.span_limits, walls=family.walls, phase_rad=family.phase_rad,
                    blade_family=family.name),
            span_nodes, chord_nodes,
        )
        for family in blade.blade_families
    )


def _chart_row(machine: AxialMachine, row: int) -> BladeRow:
    if type(row) is not int or not 0 <= row < len(machine.rows):
        raise SettingsError(
            f"Case {machine.name} has {len(machine.rows)} blade rows; got row={row!r}."
        )
    return machine.rows[row]


def _build_chart(blade: BladeRow, span_nodes: int, chord_nodes: int) -> BladeFields:
    eta = np.linspace(0, 1, span_nodes)
    chi = 0.5 * (1 - np.cos(np.linspace(0, np.pi, chord_nodes)))
    field, _ = forward(blade, eta, chi)
    anchor = (len(eta) // 2, len(chi) // 2)
    return BladeFields(
        field.z,
        field.r,
        field.eta,
        field.chi,
        field.low,
        field.high,
        field.b,
        field.n,
        blade.blade_count,
        anchor,
        float(field.theta[anchor]),
        field.te_type,
        field.te_endpoints,
        row_id=blade.row_id,
        row_name=blade.name,
        edge_signature=_edge_signature(blade),
        family_counts=field.family_counts,
        family_widths_rad=field.family_widths,
    )


def reconstruct(
    z, r, blockage_factor, normal, *, blade_count, span, chord, anchor_index, anchor_theta_rad
) -> BladeSkins:
    """Recover both blade surfaces from independently supplied fields.

    The camber surface is integrated from the normal field in a least-squares sense and
    fixed by one known azimuth; the two sides are placed half the angular metal width
    ``2 pi (1 - b) / N`` on either side of it.

    Parameters
    ----------
    z, r : array_like, shape (span, chord)
        Axial and radial node positions in metres.
    blockage_factor : array_like, shape (span, chord)
        Open pitch fraction, ``0 < b <= 1``; 1 on merged edges.
    normal : array_like, shape (span, chord, 3)
        Unit camber normal (n_z, n_theta, n_r); NaN is allowed where ``b == 1``.
    blade_count : int
        Number of blades.
    span, chord : array_like
        Increasing chart coordinates of the rows and columns, at least four each.
    anchor_index : tuple of int
        Node with a known camber azimuth.
    anchor_theta_rad : float
        Camber azimuth at ``anchor_index`` in radians.

    Returns
    -------
    BladeSkins

    Raises
    ------
    ParaTurboError
        Shapes disagree, values are not finite, ``b`` leaves (0, 1], or the anchor is
        outside the chart.

    Examples
    --------
    >>> import paraturbo as pt
    >>> f = pt.blade_fields(pt.load(pt.data_path("rotor67/rotor67.geomTurbo")))
    >>> skins = pt.reconstruct(f.z, f.r, f.blockage_factor, f.normal,
    ...     blade_count=f.blade_count, span=f.span, chord=f.chord,
    ...     anchor_index=f.anchor_index, anchor_theta_rad=f.anchor_theta_rad)
    >>> skins.lower_xyz.shape
    (33, 129, 3)
    """
    z, r, b, n, span, chord = [
        np.asarray(a, dtype=float) for a in (z, r, blockage_factor, normal, span, chord)
    ]
    if span.ndim != 1 or chord.ndim != 1 or min(span.size, chord.size) < 4:
        raise SettingsError(
            "Supply at least four ordered span and chord coordinates in each direction."
        )
    if not np.isfinite(span).all() or not np.isfinite(chord).all():
        raise SettingsError("Span and chord coordinates must be finite.")
    if z.shape != (len(span), len(chord)) or r.shape != z.shape or b.shape != z.shape:
        raise SettingsError("z, r and b must all have shape (len(span), len(chord)).")
    if n.shape != (*z.shape, 3) or not np.isfinite(z).all():
        raise SettingsError("Supply finite axial coordinates and three normal components per node.")
    # An open cut strip has a regular camber normal; collapsed nodes permit NaN.
    if np.any(np.isnan(n).all(axis=-1) & (b != 1)):
        raise SettingsError("An undefined normal requires a merged metal edge with b=1.")
    if (
        isinstance(blade_count, (bool, np.bool_))
        or not isinstance(blade_count, (int, np.integer))
        or blade_count < 1
        or not np.all(np.isfinite(b) & (b > 0) & (b <= 1))
    ):
        raise SettingsError(
            "Supply a positive integer blade_count and finite open fractions 0 < b <= 1."
        )
    index = np.asarray(anchor_index)
    if (
        index.shape != (2,)
        or not np.issubdtype(index.dtype, np.integer)
        or np.any(index < 0)
        or np.any(index >= z.shape)
    ):
        raise SettingsError(f"Anchor {anchor_index!r} must index a node in {z.shape}.")
    try:
        projection = project(z, r, span, chord, n, tuple(index), anchor_theta_rad)
    except ParaTurboError:
        raise
    except ValueError as exc:
        raise GeometryError(
            f"Cannot integrate this chart: {exc} Check its normals and grid."
        ) from exc
    lower, upper = angular_surfaces(z, r, projection.theta, b, blade_count)
    return BladeSkins(
        lower,
        upper,
        projection.theta,
        projection.residual_rms_rad_m,
        projection.curl_rms_rad_m2,
        blade_count,
    )
