# SPDX-License-Identifier: MIT
"""Modify a fitted row by perturbing its trimmed stream-surface sections."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import cached_property, lru_cache
from types import MappingProxyType
from typing import Literal, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BSpline, RectBivariateSpline

from paraturbo.design.spanlaw import SpanLaw
from paraturbo.errors import SettingsError
from paraturbo.geometry._cuts import SIDES
from paraturbo.geometry.fit import BladeSurface
from paraturbo.geometry.model import AxialMachine, BladeRow
from paraturbo.geometry.stream import _readonly

from . import _engineering_spec
from ._clearances import _cartesian_tangent as _cartesian_tangent
from ._clearances import _cells as _cells
from ._clearances import _clearances as _clearances
from ._clearances import _conformal_span_partial as _conformal_span_partial
from ._clearances import _cylindrical_tangent as _cylindrical_tangent
from ._clearances import _EdgeCurve as _EdgeCurve
from ._clearances import (
    _engineering_law_columns,
    _evaluate_engineering,
    _run_composite,
    _step_engineering_jacobian,
)
from ._clearances import _feet as _feet
from ._clearances import _FixedTrimMachine as _FixedTrimMachine
from ._clearances import _material_map as _material_map
from ._clearances import _MaterialMap as _MaterialMap
from ._clearances import _MeridianFamily as _MeridianFamily
from ._clearances import _normal_at as _normal_at
from ._clearances import _offset_anchors as _offset_anchors
from ._clearances import _reference_map as _reference_map
from ._clearances import _retrim as _retrim
from ._clearances import _samples as _samples
from ._clearances import _section_stream as _section_stream
from ._clearances import _Taper as _Taper
from ._clearances import _TaperedWall as _TaperedWall
from ._clearances import _tapers as _tapers
from ._clearances import _transport_clearances as _transport_clearances
from ._clearances import _vertex_normals as _vertex_normals
from ._clearances import _wall_slope as _wall_slope
from ._clearances import _with_row as _with_row
from ._clearances import _zero as _zero
from ._engineering_spec import KERNEL_LAWS as _LAWS
from ._section_ops import _EXTENTS as _EXTENTS
from ._section_ops import Section as Section
from ._section_ops import Stacking as Stacking
from ._section_ops import _angles as _angles
from ._section_ops import _CamberSplit as _CamberSplit
from ._section_ops import _check_local_law as _check_local_law
from ._section_ops import _chord_window as _chord_window
from ._section_ops import _cross as _cross
from ._section_ops import _edge_shear as _edge_shear
from ._section_ops import _local_shape as _local_shape
from ._section_ops import _ray_bounds as _ray_bounds
from ._section_ops import _ring as _ring
from ._section_ops import _seam_window as _seam_window
from ._section_ops import _self_intersects as _self_intersects
from ._section_ops import _shape_increment as _shape_increment
from ._section_ops import _shape_increment_with_jacobian as _shape_increment_with_jacobian
from ._section_ops import _smootherstep as _smootherstep
from ._section_ops import _stacking_point as _stacking_point
from ._section_ops import _stacking_tangent as _stacking_tangent
from ._section_ops import _validate_engineering_settings, _validate_row
from ._section_ops import _validate_section as _validate_section

_ZERO = SpanLaw.constant()
_CAMBER_SPLIT_LAWS = _engineering_spec.CAMBER_SPLIT_LAWS


@lru_cache(maxsize=32)
def _law_basis_spline(n, knots):
    controls = np.eye(n)
    while len(controls) < 4:
        w = np.arange(1, len(controls))[:, None] / len(controls)
        controls = np.vstack((controls[0], w * controls[:-1] + (1 - w) * controls[1:],
                              controls[-1]))
    return BSpline(knots, controls, 3, extrapolate=False)


def law_basis(law: SpanLaw, eta: NDArray) -> NDArray:
    """Evaluate the linear control basis of a SpanLaw on its clamped interval.

    Examples
    --------
    >>> law_basis(SpanLaw.linear(0, 1), np.array([0.25])).round(14).tolist()
    [[0.75, 0.25]]
    """
    if type(law) is not SpanLaw:
        raise SettingsError("Use a SpanLaw with explicit values to evaluate a control basis.")
    # The basis depends only on the knot configuration.
    return _law_basis_spline(len(law.values), tuple(law._spline.t))(np.clip(eta, *law.interval))


@runtime_checkable
class BladeModifier(Protocol):
    """Material-grid modification of one fitted blade row.

    Displacement and surface dictionaries contain pressure and suction Cartesian
    grids in metres, shaped (span, chord, 3). Jacobian rows flatten pressure,
    then suction, in C order. Columns follow the modifier's parameter order.

    Examples
    --------
    >>> isinstance(Modification(), BladeModifier)
    True
    """

    def apply(self, machine: AxialMachine, *, row: int = 0) -> AxialMachine:
        """Build a machine with the modified metal and its trimmed walls."""
        ...

    def displacement(self, machine: AxialMachine, *, row: int = 0) -> Section:
        """Return Cartesian increments (m) on the original material grid."""
        ...

    def sample_surface(self, machine: AxialMachine, *, row: int = 0) -> Section:
        """Return modified Cartesian material samples (m)."""
        ...

    def surface_jacobian(self, machine: AxialMachine, *, row: int = 0) -> NDArray | None:
        """Return d(XYZ)/d(parameters), or None for the finite-difference route."""
        ...

    def to_dict(self) -> dict:
        """Return a JSON-compatible recipe."""
        ...

    @classmethod
    def from_dict(cls, data: Mapping) -> Self:
        """Reconstruct this modifier from a recipe."""
        ...


def _empty_tangent(samples, n=0):
    return np.zeros((sum(samples[s].size for s in SIDES), n))


class _SampleModifier:
    """Common material-grid entry points for intrinsic and Cartesian perturbations."""

    def _delta(self, machine: AxialMachine, row: int, samples: Section) -> Section:
        raise NotImplementedError

    def displacement(self, machine: AxialMachine, *, row: int = 0) -> Section:
        """Evaluate increments in Cartesian metres on the input blade's material grid."""
        return self._delta(machine, row, _samples(machine, row))

    def sample_surface(self, machine: AxialMachine, *, row: int = 0) -> Section:
        """Return pressure and suction XYZ in metres at fixed material parameters."""
        base = _samples(machine, row)
        delta = self._delta(machine, row, base)
        return {s: base[s] + delta[s] for s in SIDES}

    def surface_jacobian(self, machine: AxialMachine, *, row: int = 0) -> NDArray | None:
        """Return None when the route requires finite differences on material samples."""
        _samples(machine, row)
        return None

    def apply(self, machine: AxialMachine, *, row: int = 0) -> AxialMachine:
        """Add one material displacement spline and rebuild the selected row's clearances.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> m = load("rotor37")
        >>> Modification().apply(m).rows[0].surface is m.rows[0].surface
        True
        """
        delta = self.displacement(machine, row=row)
        blade = machine.rows[row]
        if any(np.any(v) for v in delta.values()):
            surface = blade.surface.with_displacement(delta)
            blade = _retrim(machine, row, replace(blade, surface=surface), delta)
        self._validate(machine, blade)
        return _with_row(machine, row, blade)

    def _validate(self, machine: AxialMachine, blade: BladeRow) -> None:
        pass


@dataclass(frozen=True)
class Modification(_SampleModifier):
    """Section-by-section design increments for one row of a machine.

    Each original material section takes its span-law values at the physical
    span of its stacking point, clamped at the trimmed root and tip. The
    centroid pivot integrates span with the same signed triangle areas as its
    conformal coordinates. Each material vertex moves along its own meridian.

    Parameters
    ----------
    sweep : SpanLaw
        Downstream offset in dimensionless m' = integral(dm/r).
    lean : SpanLaw
        Azimuthal offset in radians, oriented by lean_positive.
    lean_positive : {"default", "rotation", "+theta"}
        By default, follow signed rotation for a rotor and +theta for a stator.
        Use "+theta" for a fixed machine direction independent of speed.
    nose_mode, nose_extent : {"normal", "similarity", "fixed"}, float
        For symmetric thickness and peak shifts only. "normal" keeps the
        original camber projection. "similarity" scales the leading portion
        about its seam. "fixed" suppresses the local increment there. Both
        alternatives join the normal displacement over the outer half of
        nose_extent, a fraction of each side's conformal arc length.
    stagger : SpanLaw
        Rigid rotation about the stacking point in the (m', theta) plane, in radians.
        Positive rotation moves a downstream point towards higher machine theta.
    recamber_le, recamber_te : SpanLaw
        Changes to the LE and TE metal angles in radians, measured from +m' to +theta.
    thickness_scale : SpanLaw
        Fractional change in normal thickness. Zero keeps the original thickness and
        0.1 adds 10 percent.
    stacking : {"centroid", "le", "te"} or float
        Pivot of the rigid rotation. A numeric value in [0, 1] locates the point
        on the straight chord between the extreme m' leading and trailing points.
    le_extent, te_extent : float
        Recamber support as a fraction of the section's m' chord, in (0, 0.5].
    min_thickness_m : float
        Minimum normal thickness in metres, evaluated on 21 conformal chord stations
        from 5 to 95 percent. The default requires positive interior thickness.
    le_thickness, te_thickness : SpanLaw
        Fractional increments of normal thickness near the leading and trailing edges.
    te_wedge : SpanLaw
        Trailing-edge wedge angle increment in radians, strictly between -pi/2 and pi/2.
    le_thickness_extent, te_thickness_extent, te_wedge_extent : float
        Support of each edge control as a fraction of conformal chord, in (0, 0.5].
    camber_bump : SpanLaw
        Chord-normal camber displacement in conformal chord fractions.
    thickness_shift : SpanLaw
        Chordwise thickness redistribution in [-0.20, 0.20]. Positive values shift
        peak thickness toward the trailing edge and negative values toward the leading edge.
    suction_thickness, pressure_thickness : SpanLaw
        Normal thickness increments on each named side.
    suction_thickness_mode, pressure_thickness_mode : {"fraction", "conformal"}
        Fractional scaling or an absolute outward increment in conformal coordinates.
    camber_center, camber_width, suction_center, suction_width : float
        Compact window centres and widths as fractions of the conformal chord.
    pressure_center, pressure_width : float
        Centre and width of the pressure-side window as fractions of conformal chord.
    le_shift, te_shift : SpanLaw
        Leading and trailing edge shifts in dimensionless m', blended linearly in chord.
    edge_preserve_stagger : bool
        Move the edge shifts parallel to the chord in (m', theta) to preserve its angle.

    Notes
    -----
    Local camber and signed normal increments fade at the actual surface
    seams when they differ from the axial extrema. A cut TE evaluates the
    wedge from each cap endpoint to the common merge station.

    Examples
    --------
    >>> mod = Modification(lean=SpanLaw.linear(0, 0.02), stacking="le")
    >>> float(mod.lean(1))
    0.02
    """

    sweep: SpanLaw = _ZERO
    lean: SpanLaw = _ZERO
    stagger: SpanLaw = _ZERO
    recamber_le: SpanLaw = _ZERO
    recamber_te: SpanLaw = _ZERO
    thickness_scale: SpanLaw = _ZERO
    stacking: Stacking = "centroid"
    le_extent: float = 0.25
    te_extent: float = 0.25
    min_thickness_m: float = 0.0
    le_thickness: SpanLaw = _ZERO
    te_thickness: SpanLaw = _ZERO
    te_wedge: SpanLaw = _ZERO
    camber_bump: SpanLaw = _ZERO
    thickness_shift: SpanLaw = _ZERO
    suction_thickness: SpanLaw = _ZERO
    pressure_thickness: SpanLaw = _ZERO
    le_shift: SpanLaw = _ZERO
    te_shift: SpanLaw = _ZERO
    le_thickness_extent: float = 0.15
    te_thickness_extent: float = 0.20
    te_wedge_extent: float = 0.20
    camber_center: float = 0.5
    camber_width: float = 0.4
    suction_thickness_mode: Literal["fraction", "conformal"] = "fraction"
    pressure_thickness_mode: Literal["fraction", "conformal"] = "fraction"
    suction_center: float = 0.5
    suction_width: float = 1.0
    pressure_center: float = 0.5
    pressure_width: float = 1.0
    edge_preserve_stagger: bool = False
    lean_positive: Literal["default", "rotation", "+theta"] = "default"
    nose_mode: Literal["normal", "similarity", "fixed"] = "normal"
    nose_extent: float = 0.06

    def __post_init__(self) -> None:
        """Check settings that are independent of a baseline row."""
        _validate_engineering_settings(self)

    def _delta(self, machine: AxialMachine, row: int, samples: Section) -> Section:
        if not self._active_laws():
            return _zero(samples)
        return self._evaluate(machine, row, samples)

    def _active_laws(self):
        return tuple(name for name in _LAWS if any(getattr(self, name).values))

    def _law_columns(self, laws=None):
        return _engineering_law_columns(self, laws)

    def surface_jacobian(
        self, machine: AxialMachine, *, row: int = 0, laws: Sequence[str] | None = None,
    ) -> NDArray:
        """Differentiate material XYZ (m) with respect to engineering law values.

        Rows flatten pressure then suction in (span, chord, XYZ) C order.
        Columns follow the engineering kernel order and then the control order
        of each law. By default, include laws with at least one nonzero value.
        Pass `laws` to select explicit controls, including zero-valued laws.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> Modification().surface_jacobian(load("rotor37"), laws=("lean",)).shape[1]
        1
        """
        samples = _samples(machine, row)
        controls, n = self._law_columns(laws)
        tangent = _empty_tangent(samples, n)
        return self._step_jacobian(machine, row, samples, tangent, controls)[1]

    def _step_jacobian(self, machine, row, samples, incoming, controls, convert=None):
        return _step_engineering_jacobian(self, machine, row, samples, incoming, controls, convert)

    def _evaluate(self, machine, row, samples, incoming=None, controls=None, convert=None):
        return _evaluate_engineering(
            self, machine, row, samples, incoming, controls, convert, law_basis
        )

    def _validate(self, machine: AxialMachine, blade: BladeRow) -> None:
        if self.min_thickness_m or any(any(getattr(self, k).values) for k in _LAWS):
            span = np.clip(blade.surface.span, 0, 1)
            _validate_row(
                machine,
                blade,
                np.sort(np.r_[span, (span[1:] + span[:-1]) / 2]),
                blade.surface.chord,
                self.min_thickness_m,
            )

    def to_dict(self) -> dict:
        """Return the settings and all span laws as a JSON-compatible mapping.

        Examples
        --------
        >>> Modification().to_dict()["stacking"]
        'centroid'
        """
        return {
            f.name: getattr(self, f.name).to_dict() if f.name in _LAWS else getattr(self, f.name)
            for f in fields(self)
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> Modification:
        """Rebuild a modification from the mapping produced by to_dict.

        Examples
        --------
        >>> mod = Modification(stagger=SpanLaw.constant(0.05))
        >>> Modification.from_dict(mod.to_dict()) == mod
        True
        """
        try:
            return cls(
                **{
                    key: SpanLaw.from_dict(value) if key in _LAWS else value
                    for key, value in data.items()
                }
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise SettingsError(
                "Use the engineering settings and span laws from to_dict()."
            ) from exc


EngineeringModifier = Modification


class _MaterialView(BladeSurface):
    """Expose intermediate material samples to structural modifiers and derivative queries."""

    def __init__(self, base, samples, delta):
        for name in ("span", "chord", "te_type"):
            object.__setattr__(self, name, getattr(base, name))
        object.__setattr__(self, "_axes", (base.span, base.chord))
        object.__setattr__(self, "_base", base)
        object.__setattr__(
            self, "_delta", MappingProxyType({s: _readonly(delta[s]) for s in SIDES})
        )
        object.__setattr__(
            self, "samples", MappingProxyType({s: _readonly(samples[s]) for s in SIDES})
        )

    @cached_property
    def _splines(self):
        # Only a modifier querying off-grid positions or partials needs splines
        # here. Interpolate the accumulated increment on the original axes.
        return {
            s: tuple(
                RectBivariateSpline(self.span, self.chord, a, kx=min(3, len(self.span) - 1))
                for a in np.moveaxis(self._delta[s], -1, 0)
            )
            for s in SIDES
        }


@dataclass(frozen=True)
class CompositeModifier(_SampleModifier):
    """Apply an ordered sequence to the same material grid of one blade row.

    Parameters
    ----------
    steps : sequence of BladeModifier
        Each modifier sees the preceding steps' material points in the original
        channel chart. The final transport locates the moved clearance breakpoints
        and the output surface receives one Cartesian displacement layer.

    Examples
    --------
    >>> mod = CompositeModifier([Modification(sweep=SpanLaw.constant(.01)), Modification()])
    >>> len(CompositeModifier.from_dict(mod.to_dict()).steps)
    2
    """

    steps: Sequence[BladeModifier] = ()

    def __post_init__(self) -> None:
        """Own the sequence and check the structural modifier interface."""
        try:
            steps = tuple(self.steps)
        except TypeError as exc:
            raise SettingsError("Supply an ordered sequence of blade modifiers.") from exc
        resolved = []
        for step in steps:
            if not isinstance(step, BladeModifier):
                serialize = getattr(step, "to_dict", None)
                recipe = serialize() if callable(serialize) else None
                if not isinstance(recipe, Mapping) or recipe.get("kind") != "composite":
                    raise SettingsError("Supply steps implementing the BladeModifier protocol.")
                step = self.from_dict(recipe)
            resolved.append(step)
        object.__setattr__(self, "steps", tuple(resolved))

    def _ordered(self):
        for step in self.steps:
            if isinstance(step, CompositeModifier):
                yield from step._ordered()
            else:
                yield step

    def _delta(self, machine: AxialMachine, row: int, samples: Section) -> Section:
        return self._run(machine, row, samples)[0]

    def surface_jacobian(self, machine: AxialMachine, *, row: int = 0) -> NDArray | None:
        """Differentiate material XYZ (m) in the concatenated order of step controls.

        Each step uses the column convention of its own surface Jacobian.
        Return None when the complete chain cannot be differentiated.

        Examples
        --------
        >>> from paraturbo.cases import load
        >>> composite = CompositeModifier([Modification(lean=SpanLaw.constant(0.001))])
        >>> composite.surface_jacobian(load("rotor37")).shape[1]
        1
        """
        _, matrix = self._delta_and_jacobian(machine, row, _samples(machine, row))
        return matrix if matrix is not None and np.isfinite(matrix).all() else None

    def _delta_and_jacobian(self, machine, row, samples, step_jac_fn=None, tangent=None):
        if step_jac_fn is None:
            from ._modifier_binding import _native_composite_jacobian

            return _native_composite_jacobian(self, machine, row, samples)

        return self._run(machine, row, samples, step_jac_fn, tangent)

    def _run(self, machine, row, samples, step_jac_fn=None, tangent=None):
        return _run_composite(
            tuple(self._ordered()), machine, row, samples, step_jac_fn, tangent, _MaterialView
        )

    def _validate(self, machine: AxialMachine, blade: BladeRow) -> None:
        # Combine the inherited engineering thickness checks on the finished row.
        engineering = [s for s in self._ordered() if isinstance(s, Modification)]
        if engineering:
            validator = max(engineering, key=lambda s: s.min_thickness_m)
            if any(any(any(getattr(s, law).values) for law in _LAWS) for s in engineering):
                stations = np.clip(blade.surface.span, 0, 1)
                _validate_row(
                    machine, blade, stations, blade.surface.chord, validator.min_thickness_m
                )
            else:
                validator._validate(machine, blade)

    def to_dict(self) -> dict:
        """Return an ordered JSON-compatible recipe with tagged steps."""
        recipes = []
        for step in self.steps:
            settings = step.to_dict()
            if isinstance(step, CompositeModifier):
                recipes.append(settings)
            else:
                default = "engineering" if isinstance(step, Modification) else type(step).__name__
                tag = settings.get("type", default)
                recipes.append({"kind": tag, "settings": settings})
        return {"kind": "composite", "operations": recipes}

    @classmethod
    def from_dict(cls, data: Mapping, *, decoders: Mapping | None = None) -> Self:
        """Restore built-in steps and optional caller-provided custom modifier types.

        Parameters
        ----------
        data : mapping
            Recipe produced by to_dict.
        decoders : mapping, optional
            Custom recipe tag to a BladeModifier class with from_dict.
        """
        from paraturbo.design.bumps import BumpModifier
        from paraturbo.design.ffd import FFDModifier

        types = {
            "engineering": Modification,
            "bumps": BumpModifier,
            "ffd": FFDModifier,
            **(decoders or {}),
        }
        if not isinstance(data, Mapping) or data.get("kind", "composite") != "composite":
            raise SettingsError("Supply a composite modifier record.")
        operations = data.get("operations")
        if not isinstance(operations, (tuple, list)):
            raise SettingsError("Supply a composite recipe containing an ordered operations list.")
        result = []
        for operation in operations:
            if not isinstance(operation, Mapping) or not isinstance(operation.get("kind"), str):
                raise SettingsError("Give each composite step a modifier kind.")
            tag = operation["kind"]
            if tag == "composite":
                result.append(cls.from_dict(operation, decoders=decoders))
            elif tag not in types:
                raise SettingsError(f"Unknown modifier kind {tag!r}. Supply its decoder.")
            elif "settings" in operation:
                result.append(types[tag].from_dict(operation["settings"]))
            else:
                try:
                    result.append(
                        types[tag](*operation.get("args", ()), **operation.get("kwargs", {}))
                    )
                except (ValueError, TypeError) as exc:
                    raise SettingsError(f"Supply valid constructor arguments for {tag!r}.") from exc
        return cls(result)
