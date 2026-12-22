# SPDX-License-Identifier: MIT
"""Flat-plate wall spacing and one-dimensional ideal-gas inlet estimates."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from numbers import Real
from typing import Literal, Self

from scipy.optimize import brentq

from paraturbo.errors import ConstraintConflictError, MeshingError, SettingsError

Discretization = Literal["vertex_centred", "cell_centred"]


Auto = Literal["auto"]


def _choice(name: str, value: object, *allowed: object) -> None:
    if value not in allowed:
        raise SettingsError(f"Set {name} to one of {', '.join(map(repr, allowed))}; got {value!r}.")


@dataclass(frozen=True, init=False)
class WallSpacing:
    """Wall-to-first-node spacing in metres, dimensionless y+, or relative fraction.

    Growth and minimum layer count can be automatic. Absolute height is the
    full wall-normal thickness for either discretization. Relative height is a
    fraction of the local passage height. Only a y+ target at the cell centre
    doubles the estimated wall distance to obtain the first cell thickness.

    Examples
    --------
    >>> WallSpacing(mode="absolute", first_cell_m=1e-6).value
    1e-06
    """

    mode: Literal["absolute", "yplus", "relative"] = "yplus"
    value: float | Auto = "auto"
    growth: float | Auto = "auto"
    min_layers: int | Auto = "auto"
    discretization: Literal["vertex_centred", "cell_centred"] = "vertex_centred"

    def __init__(
        self, mode: Literal["absolute", "yplus", "y+", "relative"] = "yplus",
        value: float | Auto = "auto", growth: float | Auto = "auto",
        min_layers: int | Auto = "auto",
        discretization: Literal["vertex_centred", "cell_centred"] = "vertex_centred", *,
        first_cell_m: float | None = None, y_plus: float | None = None,
        fraction: float | None = None, cell_centred: bool | None = None,
    ) -> None:
        if mode == "y+":
            mode = "yplus"
        if cell_centred is not None:
            if type(cell_centred) is not bool or (not cell_centred and
                                                  discretization == "cell_centred"):
                raise SettingsError("Choose one consistent cell_centred or discretization setting.")
            discretization = "cell_centred" if cell_centred else "vertex_centred"
        names = {"absolute": "first_cell_m", "yplus": "y_plus", "relative": "fraction"}
        _choice("mode", mode, *names)
        for name, alias in (("first_cell_m", first_cell_m), ("y_plus", y_plus),
                            ("fraction", fraction)):
            if alias is not None:
                if name != names[mode] or value != "auto":
                    raise SettingsError(f"For mode={mode!r}, supply only value or {names[mode]}.")
                value = alias
        if value == "auto" and mode == "yplus":
            value = 1.0
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise SettingsError(f"Set {names[mode]} to a finite positive value.")
        if mode == "relative" and value > 1:
            raise SettingsError("Set fraction to at most 1.")
        if growth != "auto" and (
            type(growth) not in (int, float) or not math.isfinite(growth) or growth < 1
        ):
            raise SettingsError("Set growth to a finite value of at least 1 or 'auto'.")
        if min_layers != "auto" and (type(min_layers) is not int or min_layers < 1):
            raise SettingsError("Set min_layers to a positive integer or 'auto'.")
        _choice("discretization", discretization, "vertex_centred", "cell_centred")
        for name, setting in (
            ("mode", mode), ("value", value), ("growth", growth), ("min_layers", min_layers),
            ("discretization", discretization),
        ):
            object.__setattr__(self, name, setting)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Self:
        """Read a wall control, accepting either value or the mode-specific field.

        Examples
        --------
        >>> WallSpacing.from_dict({"mode": "yplus", "y_plus": 1.5}).value
        1.5
        """
        if not isinstance(data, Mapping):
            raise SettingsError("Supply WallSpacing as a mapping.")
        values = dict(data)
        aliases = {key: values.pop(key) for key in ("first_cell_m", "y_plus", "fraction")
                   if key in values}
        unknown = values.keys() - {f.name for f in fields(cls)}
        if unknown:
            raise SettingsError(
                f"Unknown WallSpacing fields {sorted(unknown)}; use mode and value."
            )
        if aliases and ("value" in values or any(v is None for v in aliases.values())):
            raise SettingsError("Set either value or a non-null first_cell_m, y_plus or fraction.")
        return cls(**values, **aliases)

    def to_dict(self) -> dict[str, object]:
        """Return the wall settings with their original units.

        Examples
        --------
        >>> WallSpacing().to_dict()["value"]
        1.0
        """
        return asdict(self)

    def normal_height(self, passage_height_m: float, flow: FlowConditions | None = None) -> float:
        """Return the target wall-normal cell thickness in metres.

        Examples
        --------
        >>> WallSpacing(mode="relative", fraction=0.01).normal_height(0.2)
        0.002
        """
        if self.mode == "absolute":
            return self.value
        if self.mode == "relative":
            return self.value * passage_height_m
        if not isinstance(flow, FlowConditions):
            raise SettingsError("Supply FlowConditions for y+ sizing or choose absolute spacing.")
        return first_cell_height(
            self.value, flow.rho_kg_m3, flow.velocity_m_s, flow.length_m, flow.mu_pa_s,
            discretization=self.discretization,
        )


@dataclass(frozen=True)
class FlowConditions:
    """Static flow reference for a flat-plate wall-spacing estimate.

    Parameters
    ----------
    rho_kg_m3, mu_pa_s : float
        Static density (kg/m³) and dynamic viscosity (Pa s).
    velocity_m_s, length_m : float
        Wall-relative reference speed (m/s) and development length (m).

    Examples
    --------
    >>> flow = FlowConditions(rho_kg_m3=1.2, mu_pa_s=1.8e-5, velocity_m_s=100, length_m=0.1)
    >>> WallSpacing(mode="y+").normal_height(0.2, flow) > 0
    True
    """

    rho_kg_m3: float
    mu_pa_s: float
    velocity_m_s: float
    length_m: float

    def __post_init__(self) -> None:
        """Require positive finite SI reference values."""
        _positive(**asdict(self))

    @classmethod
    def from_inlet_state(cls, state: InletState, length_m: float, *,
                         velocity_m_s: float | None = None) -> Self:
        """Use the static state from the one-dimensional total-state inlet solve.

        Examples
        --------
        >>> state = InletState(0.2, 68, 99000, 285, 1.2, 1.8e-5)
        >>> FlowConditions.from_inlet_state(state, length_m=0.1).velocity_m_s
        68
        """
        return cls(state.rho_kg_m3, state.mu_pa_s,
                   state.vm_m_s if velocity_m_s is None else velocity_m_s, length_m)


@dataclass(frozen=True)
class GapSpacing:
    """Specify the number and distribution of cells across physical clearances.

    Parameters
    ----------
    cells : int, optional
        Count on a named side, or on each open side when applied to a whole row.
    hub_cells, tip_cells : int
        Independent counts when configuring a row. Zero leaves that gap unresolved.
    clustering : {'uniform', 'wall', 'two_sided'}
        Equal widths, growth from the endwall, or growth from both surfaces.
    first_cell_m, metal_first_cell_m : float, optional
        Normal thickness (m) at the endwall and at the blade end, respectively.
        The metal target applies to two-sided or uniform spacing.
    max_growth : float, optional
        Maximum ratio of adjacent cell widths inside the gap.

    Examples
    --------
    >>> GapSpacing(hub_cells=3, tip_cells=5).tip_cells
    5
    >>> GapSpacing(cells=9, clustering="two_sided", metal_first_cell_m=6e-6).cells
    9
    """

    cells: int | None = None
    hub_cells: int = 0
    tip_cells: int = 0
    clustering: Literal["uniform", "wall", "two_sided"] = "wall"
    first_cell_m: float | None = None
    metal_first_cell_m: float | None = None
    max_growth: float | None = None

    def __post_init__(self) -> None:
        """Check the strip topology and its physical targets."""
        counts = [self.hub_cells, self.tip_cells]
        if self.cells is not None:
            if any(counts):
                raise SettingsError("Set either cells or the row's hub_cells and tip_cells.")
            counts.append(self.cells)
        if any(type(n) is not int or n < 0 for n in counts):
            raise SettingsError("Set clearance cell counts to nonnegative integers.")
        _choice("clustering", self.clustering, "uniform", "wall", "two_sided")
        for key in ("first_cell_m", "metal_first_cell_m", "max_growth"):
            value = getattr(self, key)
            if value is not None:
                _positive(**{key: value})
        if self.max_growth is not None and self.max_growth < 1:
            raise SettingsError("Set gap max_growth to at least 1.")
        if self.metal_first_cell_m is not None and self.clustering == "wall":
            raise SettingsError("Choose two_sided or uniform clustering for metal_first_cell_m.")


def _positive(**values: float) -> None:
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, Real) or (
            not math.isfinite(value) or value <= 0
        ):
            raise SettingsError(f"Set {name} to a finite positive value.")


def relative_wall_speed(
    vm_m_s: float, radius_m: float, omega_rad_s: float, inlet_swirl_m_s: float = 0.0,
) -> float:
    """Return wall-relative speed (m/s) from meridional speed and signed swirl.

    Radius uses metres and signed angular speed uses rad/s about +z.

    Examples
    --------
    >>> relative_wall_speed(3, 2, 2)
    5.0
    """
    _positive(vm_m_s=vm_m_s)
    if (
        not all(math.isfinite(x) for x in (radius_m, omega_rad_s, inlet_swirl_m_s))
        or radius_m < 0
    ):
        raise SettingsError("Supply a nonnegative radius_m and finite angular speed and swirl.")
    return math.hypot(vm_m_s, omega_rad_s * radius_m - inlet_swirl_m_s)


def wall_reference_length(inlet_z_m: float, leading_edge_z_m: float, axial_chord_m: float) -> float:
    """Return the endwall development length in metres, bounded below by one chord.

    Examples
    --------
    >>> wall_reference_length(0.0, 0.01, 0.02)
    0.02
    """
    _positive(axial_chord_m=axial_chord_m)
    if not math.isfinite(inlet_z_m) or not math.isfinite(leading_edge_z_m):
        raise SettingsError("Supply finite inlet and leading-edge axial positions in metres.")
    return max(leading_edge_z_m - inlet_z_m, axial_chord_m)


def _wall_scale(
    rho_kg_m3: float, velocity_m_s: float, length_m: float, mu_pa_s: float,
    discretization: Discretization,
) -> float:
    _positive(rho_kg_m3=rho_kg_m3, velocity_m_s=velocity_m_s, length_m=length_m, mu_pa_s=mu_pa_s)
    if discretization not in ("vertex_centred", "cell_centred"):
        raise SettingsError("Set discretization to 'vertex_centred' or 'cell_centred'.")
    reynolds = rho_kg_m3 * velocity_m_s * length_m / mu_pa_s
    # Schlichting correlation and upper Reynolds limit, mesh-redesign.md §4.
    denominator = 2 * math.log10(reynolds) - 0.65 if reynolds > 0 else 0
    if denominator <= 0 or reynolds >= 1e9:
        raise SettingsError(
            f"Re_x={reynolds:.6g} is outside the Schlichting formula domain; "
            "check flow inputs and reference length or prescribe an absolute first cell."
        )
    cf = denominator ** -2.3
    friction_speed = velocity_m_s * math.sqrt(cf / 2)
    # For a cell-centred mesh, y+ is evaluated halfway across the first cell.
    factor = 2 if discretization == "cell_centred" else 1
    return factor * mu_pa_s / (rho_kg_m3 * friction_speed)


def first_cell_height(
    y_plus: float, rho_kg_m3: float, velocity_m_s: float, length_m: float, mu_pa_s: float,
    *, discretization: Discretization = "vertex_centred",
) -> float:
    """Estimate the first wall-to-node height (m) for a dimensionless target y+.

    Use static density (kg/m^3), dynamic viscosity (Pa s), and speed (m/s) and
    development length (m) appropriate to the wall. Uses Schlichting's turbulent
    flat-plate relation. For cell-centred discretization, y+ is at the cell centre.

    Examples
    --------
    >>> first_cell_height(1, 1.2, 100, 0.1, 1.8e-5) > 0
    True
    """
    _positive(y_plus=y_plus)
    return y_plus * _wall_scale(rho_kg_m3, velocity_m_s, length_m, mu_pa_s, discretization)


def estimate_y_plus(
    first_cell_m: float, rho_kg_m3: float, velocity_m_s: float, length_m: float, mu_pa_s: float,
    *, discretization: Discretization = "vertex_centred",
) -> float:
    """Return flat-plate y+ for a realised wall-to-node height in metres.

    Inputs are static density (kg/m^3), speed (m/s), development length (m),
    and dynamic viscosity (Pa s). The result is dimensionless.

    Examples
    --------
    >>> h = first_cell_height(1, 1.2, 100, 0.1, 1.8e-5)
    >>> estimate_y_plus(h, 1.2, 100, 0.1, 1.8e-5)
    1.0
    """
    _positive(first_cell_m=first_cell_m)
    return first_cell_m / _wall_scale(rho_kg_m3, velocity_m_s, length_m, mu_pa_s, discretization)


@dataclass(frozen=True)
class InletState:
    """One-dimensional static inlet state on the given annulus.

    Mach is dimensionless. Velocity is in m/s, pressure in Pa, temperature in K,
    density in kg/m^3 and dynamic viscosity in Pa s.

    Examples
    --------
    >>> InletState(0.2, 68, 99000, 285, 1.2, 1.8e-5).mach
    0.2
    """

    mach: float
    vm_m_s: float
    pressure_pa: float
    temperature_k: float
    rho_kg_m3: float
    mu_pa_s: float


def subsonic_inlet_state(
    mass_flow_kg_s: float, area_m2: float, p0_pa: float, t0_k: float, *,
    gas_constant_j_kg_k: float, gamma: float, sutherland_mu_ref_pa_s: float,
    sutherland_t_ref_k: float, sutherland_s_k: float,
) -> InletState:
    """Solve the isentropic ideal-gas mass-flow equation on the low-Mach branch.

    The one-dimensional area (m^2) is normal to the velocity at the row LE.
    Total pressure (Pa) and temperature (K) specify the reservoir state. Gas
    inputs are R (J/kg/K), gamma, and the Sutherland reference viscosity (Pa s),
    reference temperature (K) and temperature constant (K).

    Examples
    --------
    >>> state = subsonic_inlet_state(
    ...     1, 0.1, 101325, 288.15, gas_constant_j_kg_k=287.05, gamma=1.4,
    ...     sutherland_mu_ref_pa_s=1.716e-5, sutherland_t_ref_k=273.15,
    ...     sutherland_s_k=110.4)
    >>> 0 < state.mach < 1
    True
    """
    _positive(
        mass_flow_kg_s=mass_flow_kg_s, area_m2=area_m2, p0_pa=p0_pa, t0_k=t0_k,
        gas_constant_j_kg_k=gas_constant_j_kg_k, sutherland_mu_ref_pa_s=sutherland_mu_ref_pa_s,
        sutherland_t_ref_k=sutherland_t_ref_k, sutherland_s_k=sutherland_s_k,
    )
    if not math.isfinite(gamma) or gamma <= 1:
        raise SettingsError("Set gamma to a finite value greater than 1.")
    factor = (gamma - 1) / 2
    exponent = -(gamma + 1) / (2 * (gamma - 1))
    scale = area_m2 * p0_pa * math.sqrt(gamma / (gas_constant_j_kg_k * t0_k))

    def mass_fraction(mach: float) -> float:
        return mach * (1 + factor * mach**2) ** exponent

    sonic = scale * mass_fraction(1.0)
    if mass_flow_kg_s >= sonic:
        raise MeshingError(
            f"Inlet is choked at {sonic:.6g} kg/s. Reduce mass_flow_kg_s, increase the "
            "annulus area, or supply a measured meridional velocity."
        )
    target = mass_flow_kg_s / scale
    mach = brentq(lambda m: mass_fraction(m) - target, target, 1.0, xtol=math.ulp(0.0))
    t = t0_k / (1 + factor * mach**2)
    p = p0_pa * (t / t0_k) ** (gamma / (gamma - 1))
    rho = p / (gas_constant_j_kg_k * t)
    mu = sutherland_mu_ref_pa_s * (t / sutherland_t_ref_k) ** 1.5 * (
        (sutherland_t_ref_k + sutherland_s_k) / (t + sutherland_s_k)
    )
    return InletState(mach, mach * math.sqrt(gamma * gas_constant_j_kg_k * t), p, t, rho, mu)


@dataclass(frozen=True)
class LayerStack:
    """Geometric layer count, total thickness and final cell height (m).

    Examples
    --------
    >>> layer_stack(1e-6, 1.2, 1e-3).cells
    39
    """

    cells: int
    thickness_m: float
    last_cell_m: float


def layer_stack(first_cell_m: float, growth: float, core_cell_m: float) -> LayerStack:
    """Count geometric cells through the first cell reaching the core height.

    Both cell heights are in metres and growth is dimensionless. The first cell
    counts as one layer. A uniform stack is feasible only if it already meets
    the specified height.

    Examples
    --------
    >>> stack = layer_stack(1e-6, 1.2, 1e-3)
    >>> stack.cells, round(stack.thickness_m * 1000, 2)
    (39, 6.12)
    """
    _positive(first_cell_m=first_cell_m, core_cell_m=core_cell_m, growth=growth)
    if growth < 1:
        raise SettingsError("Set growth to at least 1.")
    if first_cell_m >= core_cell_m:
        return LayerStack(1, first_cell_m, first_cell_m)
    if growth == 1:
        raise ConstraintConflictError(
            "Uniform wall layers cannot reach core_cell_m; increase growth."
        )
    exponent = (math.log(core_cell_m) - math.log(first_cell_m)) / math.log(growth)
    # Suppress roundoff at integer powers while retaining the ceiling elsewhere.
    last = math.ceil(exponent - math.ulp(exponent) * 4)
    last = max(last, 1)
    log_growth = math.log(growth)
    try:
        last_cell = math.exp(math.log(first_cell_m) + last * log_growth)
        thickness = last_cell * (-math.expm1(-(last + 1) * log_growth)) / (-math.expm1(-log_growth))
        if not math.isfinite(thickness):
            raise OverflowError
    except OverflowError:
        raise ConstraintConflictError(
            "Wall stack thickness exceeds numeric range; reduce cell sizes."
        ) from None
    return LayerStack(last + 1, thickness, last_cell)
