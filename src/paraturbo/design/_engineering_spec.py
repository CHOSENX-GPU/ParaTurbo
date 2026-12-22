# SPDX-License-Identifier: MIT
"""Shared metadata for the engineering kernel, builder and design controls."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineeringLawSpec:
    """Describe one law in kernel order, with its builder and DV units."""

    kernel_name: str
    control_name: str
    default_unit: str
    allowed_units: tuple[str, ...]
    dv_allowed_units: tuple[str, ...]
    default_width: float
    relative_chord_ratio: float | None = None
    is_default_six: bool = False
    uses_camber_split: bool = False
    uses_local_shape: bool = False
    scalar_controls: tuple[str, ...] = ()


SWEEP_UNITS = ("m", "mm", "chord", "mprime")
SIDE_UNITS = ("fraction", "chord", "mprime", "m", "mm")
EDGE_CURVES = ("le_curve", "te_curve")
_SWEEP_DV_UNITS = ("m", "mprime", "chord")
_SIDE_DV_UNITS = SIDE_UNITS[:-1]
_ANGLE_UNITS = ("rad", "deg")
_ANGLE_DV_UNITS = ("rad",)
_FRACTION_UNITS = ("fraction",)

ENGINEERING_LAW_SPECS: tuple[EngineeringLawSpec, ...] = (
    EngineeringLawSpec(
        "sweep", "sweep", "m", SWEEP_UNITS, _SWEEP_DV_UNITS, 0.001,
        relative_chord_ratio=0.02, is_default_six=True,
    ),
    EngineeringLawSpec(
        "lean", "lean", "rad", ("rad", "deg", "m", "mm", "pitch"), ("rad", "m", "pitch"), 0.025,
        relative_chord_ratio=0.02, is_default_six=True,
    ),
    EngineeringLawSpec(
        "stagger", "restagger", "rad", _ANGLE_UNITS, _ANGLE_DV_UNITS, 0.025,
        is_default_six=True,
    ),
    EngineeringLawSpec(
        "recamber_le", "recamber_le", "rad", _ANGLE_UNITS, _ANGLE_DV_UNITS, 0.025,
        is_default_six=True, uses_camber_split=True, scalar_controls=("le_extent",),
    ),
    EngineeringLawSpec(
        "recamber_te", "recamber_te", "rad", _ANGLE_UNITS, _ANGLE_DV_UNITS, 0.025,
        is_default_six=True, uses_camber_split=True, scalar_controls=("te_extent",),
    ),
    EngineeringLawSpec(
        "thickness_scale", "thickness_scale", "fraction", _FRACTION_UNITS, _FRACTION_UNITS, 0.05,
        is_default_six=True, uses_camber_split=True, uses_local_shape=True,
    ),
    EngineeringLawSpec(
        "le_thickness", "le_thickness", "fraction", _FRACTION_UNITS, _FRACTION_UNITS, 0.10,
        uses_camber_split=True, uses_local_shape=True, scalar_controls=("le_thickness_extent",),
    ),
    EngineeringLawSpec(
        "te_thickness", "te_thickness", "fraction", _FRACTION_UNITS, _FRACTION_UNITS, 0.10,
        uses_camber_split=True, uses_local_shape=True, scalar_controls=("te_thickness_extent",),
    ),
    EngineeringLawSpec(
        "te_wedge", "te_wedge", "rad", _ANGLE_UNITS, _ANGLE_DV_UNITS, 0.05,
        uses_camber_split=True, uses_local_shape=True, scalar_controls=("te_wedge_extent",),
    ),
    EngineeringLawSpec(
        "camber_bump", "camber_bump", "chord", ("chord", "mprime", "m", "mm"),
        ("chord", "mprime", "m"), 0.02, relative_chord_ratio=0.005,
        uses_camber_split=True, uses_local_shape=True,
        scalar_controls=("camber_center", "camber_width"),
    ),
    EngineeringLawSpec(
        "thickness_shift", "thickness_shift", "fraction", _FRACTION_UNITS, _FRACTION_UNITS, 0.08,
        uses_camber_split=True, uses_local_shape=True,
    ),
    EngineeringLawSpec(
        "suction_thickness", "suction_thickness", "fraction", SIDE_UNITS, _SIDE_DV_UNITS, 0.05,
        relative_chord_ratio=0.005, uses_camber_split=True, uses_local_shape=True,
        scalar_controls=("suction_center", "suction_width", "suction_thickness_mode"),
    ),
    EngineeringLawSpec(
        "pressure_thickness", "pressure_thickness", "fraction", SIDE_UNITS, _SIDE_DV_UNITS, 0.05,
        relative_chord_ratio=0.005, uses_camber_split=True, uses_local_shape=True,
        scalar_controls=("pressure_center", "pressure_width", "pressure_thickness_mode"),
    ),
    EngineeringLawSpec(
        "le_shift", "le_sweep", "m", SWEEP_UNITS, _SWEEP_DV_UNITS, 0.001,
        relative_chord_ratio=0.02, scalar_controls=("edge_preserve_stagger",),
    ),
    EngineeringLawSpec(
        "te_shift", "te_sweep", "m", SWEEP_UNITS, _SWEEP_DV_UNITS, 0.001,
        relative_chord_ratio=0.02, scalar_controls=("edge_preserve_stagger",),
    ),
)

KERNEL_LAWS = tuple(spec.kernel_name for spec in ENGINEERING_LAW_SPECS)
CAMBER_SPLIT_LAWS = frozenset(
    spec.kernel_name for spec in ENGINEERING_LAW_SPECS if spec.uses_camber_split
)
LOCAL_SHAPE_LAWS = tuple(
    spec.kernel_name for spec in ENGINEERING_LAW_SPECS if spec.uses_local_shape
)

BUILDER_UNITS = {
    **{
        spec.kernel_name: spec.allowed_units
        for spec in ENGINEERING_LAW_SPECS if spec.is_default_six
    },
    "forward_sweep_hub": ("m", "mm"),
    "forward_sweep_casing": ("m", "mm"),
    "dihedral_hub": _ANGLE_UNITS,
    "dihedral_casing": _ANGLE_UNITS,
    **{
        spec.kernel_name: spec.allowed_units
        for spec in ENGINEERING_LAW_SPECS if not spec.is_default_six
    },
}
SCALAR_CONTROLS: dict[str, tuple[str, ...]] = {}
for _spec in ENGINEERING_LAW_SPECS:
    for _key in _spec.scalar_controls:
        SCALAR_CONTROLS[_key] = (*SCALAR_CONTROLS.get(_key, ()), _spec.kernel_name)
SCALAR_CONTROLS["edge_preserve_stagger"] += EDGE_CURVES
SCALAR_CONTROLS["lean_positive"] = ("lean",)
# The nose policy applies to the entire current stage regardless of call order.
# Calling nose() must not split a previously specified thickness operation.
SCALAR_CONTROLS["nose_mode"] = ()
SCALAR_CONTROLS["nose_extent"] = ()

DEFAULT_ENGINEERING_LAWS = tuple(
    spec.control_name for spec in ENGINEERING_LAW_SPECS if spec.is_default_six
)
ENGINEERING_CONTROLS = {
    spec.control_name: (spec.default_unit, spec.dv_allowed_units, spec.default_width)
    for spec in ENGINEERING_LAW_SPECS
}
KERNEL_NAMES = {
    spec.control_name: spec.kernel_name for spec in ENGINEERING_LAW_SPECS
    if spec.control_name != spec.kernel_name
}
CONTROL_NAMES = {kernel: control for control, kernel in KERNEL_NAMES.items()}
RELATIVE_LENGTH_RATIOS = {
    spec.control_name: spec.relative_chord_ratio
    for spec in ENGINEERING_LAW_SPECS if spec.relative_chord_ratio is not None
} | {"weights": 0.002, "target": 0.002}
